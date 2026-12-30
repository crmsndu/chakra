"""
Tile a single-step Chakra execution trace into a multi-step one.

A Chakra execution trace (.et) is a per-rank dependency graph. This tool replicates that graph ``--num-steps``
times and chains the copies so that copy ``k + 1`` cannot start before every node of copy ``k`` has finished:

    copy 0  ->  barrier 0  ->  copy 1  ->  barrier 1  ->  ...  ->  copy K-1

Run it with identical arguments on every rank's trace of a job; collectives only line up across ranks if all
ranks are tiled the same way.

Design notes (they follow from how ASTRA-sim's workload layer consumes a trace):

* The barrier is a CPU ``COMP_NODE`` with a 1 us duration, not an ``INVALID_NODE`` or ``METADATA_NODE``. Those two
  are completed synchronously inside the simulator's issue loop, which does not re-scan for newly freed nodes; a
  rank whose only ready node is such a node, with nothing else in flight, never issues anything again. A replayed
  compute node completes through an event and re-triggers issuing.
* ``METADATA_NODE``s (process-group definitions) are emitted once, in copy 0. Later copies drop the node and any
  dependency on it, since it is already satisfied.
* Point-to-point nodes are matched by (src, dst, tag). If a ``comm_tag`` attribute is present it is shifted per
  copy so that steps cannot cross-match.
* Durations can optionally be jittered per copy (``--jitter``) so the copies are not bit-identical.
"""

import argparse
import logging
import random
from typing import Dict, List, Optional, Set, Tuple

from ...schema.protobuf.et_def_pb2 import (
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    GlobalMetadata,
)
from ...schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from ...schema.protobuf.et_def_pb2 import Node as ChakraNode
from ..third_party.utils.protolib import decodeMessage as decode_message
from ..third_party.utils.protolib import encodeMessage as encode_message
from ..third_party.utils.protolib import openFileRd as open_file_rd

BARRIER_NAME_PREFIX = "chakra_stitch_barrier_"
TAG_ATTR = "comm_tag"
TAG_VALUE_FIELDS = ("uint32_val", "int32_val", "uint64_val", "int64_val")


def read_trace(filename: str) -> Tuple[GlobalMetadata, List[ChakraNode]]:
    """Read a Chakra execution trace into its global metadata and node list."""
    trace = open_file_rd(filename)
    try:
        metadata = GlobalMetadata()
        if not decode_message(trace, metadata):
            raise ValueError(f"{filename}: missing global metadata")
        nodes = []
        while True:
            node = ChakraNode()
            if not decode_message(trace, node):
                break
            nodes.append(node)
    finally:
        trace.close()
    return metadata, nodes


def write_trace(filename: str, metadata: GlobalMetadata, nodes: List[ChakraNode]) -> None:
    """Write global metadata and nodes as a Chakra execution trace."""
    with open(filename, "wb") as trace:
        encode_message(trace, metadata)
        for node in nodes:
            encode_message(trace, node)


class StepLayout:
    """Structure of the single step that is being tiled."""

    def __init__(self, nodes: List[ChakraNode]) -> None:
        if not nodes:
            raise ValueError("trace has no nodes")
        ids = [node.id for node in nodes]
        self.ids: Set[int] = set(ids)
        if len(self.ids) != len(ids):
            raise ValueError("trace has duplicate node IDs")

        self.once_ids: Set[int] = {node.id for node in nodes if node.type == METADATA_NODE}
        body = [node for node in nodes if node.id not in self.once_ids]
        if not body:
            raise ValueError("trace has only metadata nodes; nothing to tile")
        body_ids = {node.id for node in body}

        # ASTRA-sim's feeder resolves both data_deps and ctrl_deps as dependencies, so both decide which nodes
        # start a step (roots) and which end it (sinks).
        has_dependent: Set[int] = set()
        self.roots: List[int] = []
        for node in body:
            deps_in_body = [dep for dep in (*node.data_deps, *node.ctrl_deps) if dep in body_ids]
            has_dependent.update(deps_in_body)
            if not deps_in_body:
                self.roots.append(node.id)
        self.sinks: List[int] = [node.id for node in body if node.id not in has_dependent]

        # One ID block per copy: [k * stride, k * stride + max_id] for nodes, k * stride + max_id + 1 for the barrier.
        self.max_id = max(ids)
        self.stride = self.max_id + 2
        starts = [node.start_time_micros for node in body]
        ends = [node.start_time_micros + node.duration_micros for node in body]
        self.t0 = min(starts)
        self.span_micros = max(ends) - self.t0 + 1
        tags = [tag for node in nodes if (tag := get_tag(node)) is not None]
        self.tag_stride = max(tags) + 1 if tags else 0

    def barrier_id(self, copy: int) -> int:
        """ID of the barrier that closes ``copy``."""
        return copy * self.stride + self.max_id + 1


def get_tag(node: ChakraNode) -> Optional[int]:
    """Return the point-to-point tag of a node, if it has one."""
    if node.type not in (COMM_SEND_NODE, COMM_RECV_NODE):
        return None
    for attr in node.attr:
        if attr.name == TAG_ATTR:
            field = attr.WhichOneof("value")
            if field in TAG_VALUE_FIELDS:
                return getattr(attr, field)
    return None


def shift_tag(node: ChakraNode, offset: int) -> None:
    """Add ``offset`` to the point-to-point tag of a node, if it has one."""
    if offset == 0 or node.type not in (COMM_SEND_NODE, COMM_RECV_NODE):
        return
    for attr in node.attr:
        if attr.name == TAG_ATTR:
            field = attr.WhichOneof("value")
            if field in TAG_VALUE_FIELDS:
                setattr(attr, field, getattr(attr, field) + offset)


def make_barrier(layout: StepLayout, copy: int) -> ChakraNode:
    """Build the node that separates ``copy`` from ``copy + 1``."""
    barrier = ChakraNode(
        id=layout.barrier_id(copy),
        name=f"{BARRIER_NAME_PREFIX}{copy}",
        type=COMP_NODE,
        start_time_micros=layout.t0 + (copy + 1) * layout.span_micros - 1,
        duration_micros=1,
    )
    barrier.data_deps.extend(copy * layout.stride + sink for sink in layout.sinks)
    barrier.attr.append(ChakraAttr(name="is_cpu_op", bool_val=True))
    return barrier


def copy_node(
    node: ChakraNode,
    layout: StepLayout,
    copy: int,
    is_root: bool,
    jitter: float,
    rng: random.Random,
) -> ChakraNode:
    """Return the instance of ``node`` that belongs to ``copy``."""
    offset = copy * layout.stride
    out = ChakraNode()
    out.CopyFrom(node)
    out.id = node.id + offset
    out.start_time_micros = node.start_time_micros + copy * layout.span_micros

    for deps, out_deps in ((node.ctrl_deps, out.ctrl_deps), (node.data_deps, out.data_deps)):
        del out_deps[:]
        for dep in deps:
            if copy > 0 and dep in layout.once_ids:
                continue
            # A dependency on an ID that is not in the trace is kept as-is in copy 0 and dropped afterwards, so the
            # stitched trace is no more broken than the input.
            if dep in layout.ids:
                out_deps.append(dep + offset)
            elif copy == 0:
                out_deps.append(dep)
    if copy > 0 and is_root:
        out.data_deps.append(layout.barrier_id(copy - 1))

    shift_tag(out, copy * layout.tag_stride)

    if jitter > 0 and copy > 0 and out.duration_micros > 0:
        scale = max(0.0, rng.gauss(1.0, jitter))
        out.duration_micros = max(1, round(out.duration_micros * scale))
    return out


def stitch(
    nodes: List[ChakraNode],
    num_steps: int,
    jitter: float = 0.0,
    seed: int = 0,
) -> List[ChakraNode]:
    """
    Tile one step ``num_steps`` times.

    Args:
        nodes (List[ChakraNode]): Nodes of the single-step trace.
        num_steps (int): Number of copies in the output, including the original.
        jitter (float): Relative standard deviation applied to node durations in copies after the first.
        seed (int): Seed for the jitter. Use the same seed on every rank only if identical jitter is wanted.

    Returns:
        List[ChakraNode]: Nodes of the stitched trace, in ascending ID order.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    layout = StepLayout(nodes)
    rng = random.Random(seed)
    roots = set(layout.roots)
    ordered = sorted(nodes, key=lambda node: node.id)

    out: List[ChakraNode] = []
    for copy in range(num_steps):
        for node in ordered:
            if copy > 0 and node.id in layout.once_ids:
                continue
            out.append(copy_node(node, layout, copy, node.id in roots, jitter, rng))
        if copy < num_steps - 1:
            out.append(make_barrier(layout, copy))
    return out


def summarize(nodes: List[ChakraNode]) -> Dict[str, int]:
    """Count nodes by type name, for logging."""
    counts: Dict[str, int] = {}
    for node in nodes:
        counts[str(node.type)] = counts.get(str(node.type), 0) + 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile a single-step Chakra execution trace into multiple steps.")
    parser.add_argument("--input", type=str, required=True, help="Input Chakra execution trace (.et), one step.")
    parser.add_argument("--output", type=str, required=True, help="Output Chakra execution trace (.et).")
    parser.add_argument("--num-steps", type=int, required=True, help="Number of steps in the output trace.")
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.0,
        help="Relative standard deviation applied to node durations in every copy after the first (default: 0).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for --jitter.")
    parser.add_argument("--log-level", default="INFO", type=str, help="Log level")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level.upper())

    metadata, nodes = read_trace(args.input)
    layout = StepLayout(nodes)
    logging.info(
        f"{args.input}: {len(nodes)} nodes, {len(layout.once_ids)} metadata (kept once), "
        f"{len(layout.roots)} roots, {len(layout.sinks)} sinks, step span {layout.span_micros} us"
    )
    stitched = stitch(nodes, args.num_steps, args.jitter, args.seed)
    write_trace(args.output, metadata, stitched)
    logging.info(f"{args.output}: {len(stitched)} nodes across {args.num_steps} steps")


if __name__ == "__main__":
    main()
