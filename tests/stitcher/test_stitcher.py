from typing import Dict, List, Set

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    COMM_COLL_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    GlobalMetadata,
)
from chakra.schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.stitcher.stitcher import BARRIER_NAME_PREFIX, read_trace, stitch, write_trace


def make_step() -> List[ChakraNode]:
    """
    One step: metadata 1; comp 3 -> coll 5 -> comp 8; send 6 (root, depends only on metadata).
    """
    meta = ChakraNode(id=1, name="## process_group:init ##", type=METADATA_NODE)
    a = ChakraNode(id=3, name="a", type=COMP_NODE, start_time_micros=100, duration_micros=10, data_deps=[1])
    b = ChakraNode(id=5, name="nccl:all_reduce", type=COMM_COLL_NODE, start_time_micros=110, duration_micros=20)
    b.data_deps.append(3)
    b.ctrl_deps.append(2)  # pruned parent: not in the trace
    c = ChakraNode(id=8, name="c", type=COMP_NODE, start_time_micros=130, duration_micros=5, data_deps=[5])
    s = ChakraNode(id=6, name="nccl:send", type=COMM_SEND_NODE, start_time_micros=105, duration_micros=3)
    s.data_deps.append(1)
    s.attr.append(ChakraAttr(name="comm_tag", uint32_val=7))
    return [meta, a, b, c, s]


def run_order(nodes: List[ChakraNode]) -> List[int]:
    """Topologically execute a trace on data_deps; fail if anything can never run."""
    by_id: Dict[int, ChakraNode] = {node.id: node for node in nodes}
    done: Set[int] = set()
    order: List[int] = []
    while len(done) < len(nodes):
        ready = sorted(nid for nid, node in by_id.items() if nid not in done and all(d in done for d in node.data_deps))
        assert ready, "trace deadlocks"
        order.extend(ready)
        done.update(ready)
    return order


def test_single_step_is_unchanged() -> None:
    step = make_step()
    out = stitch(step, 1)
    assert [n.SerializeToString() for n in out] == [n.SerializeToString() for n in sorted(step, key=lambda n: n.id)]


def test_three_steps_structure() -> None:
    out = stitch(make_step(), 3)
    ids = [n.id for n in out]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)
    # 5 nodes in copy 0, 4 (no metadata) in copies 1 and 2, plus 2 barriers
    assert len(out) == 5 + 4 + 4 + 2
    assert sum(1 for n in out if n.type == METADATA_NODE) == 1
    barriers = [n for n in out if n.name.startswith(BARRIER_NAME_PREFIX)]
    assert [b.type for b in barriers] == [COMP_NODE, COMP_NODE]
    assert all(b.duration_micros == 1 for b in barriers)
    assert all(any(a.name == "is_cpu_op" and a.bool_val for a in b.attr) for b in barriers)


def test_copies_are_strictly_ordered() -> None:
    out = stitch(make_step(), 3)
    stride = 8 + 2
    order = run_order(out)
    position = {nid: i for i, nid in enumerate(order)}
    for copy in range(2):
        barrier = copy * stride + 9
        this_copy = [n.id for n in out if copy * stride <= n.id < barrier]
        next_copy = [n.id for n in out if (copy + 1) * stride <= n.id < (copy + 1) * stride + 9]
        assert max(position[i] for i in this_copy) < position[barrier] < min(position[i] for i in next_copy)


def test_dependencies_and_tags_are_shifted() -> None:
    out = {n.id: n for n in stitch(make_step(), 2)}
    stride = 10
    barrier = 9
    # roots of copy 1 depend on the barrier and no longer on the metadata node
    assert list(out[3 + stride].data_deps) == [barrier]
    assert list(out[6 + stride].data_deps) == [barrier]
    # inner dependencies move with the copy
    assert list(out[5 + stride].data_deps) == [3 + stride]
    assert list(out[8 + stride].data_deps) == [5 + stride]
    # barrier waits for every sink of copy 0
    assert sorted(out[barrier].data_deps) == [6, 8]
    # tags are disjoint between copies
    tag = {nid: next(a.uint32_val for a in out[nid].attr if a.name == "comm_tag") for nid in (6, 6 + stride)}
    assert tag[6] == 7
    assert tag[6 + stride] == 7 + 8
    # a ctrl_deps target missing from the input stays as it was in copy 0 and is not invented for copy 1
    assert list(out[5].ctrl_deps) == [2]
    assert list(out[5 + stride].ctrl_deps) == []
    # timestamps move forward by one step span
    assert out[3 + stride].start_time_micros > out[8].start_time_micros + out[8].duration_micros


def test_jitter_only_touches_later_copies() -> None:
    base = {n.id: n.duration_micros for n in make_step()}
    out = {n.id: n for n in stitch(make_step(), 4, jitter=0.5, seed=1)}
    assert all(out[nid].duration_micros == dur for nid, dur in base.items())
    later = [out[nid + k * 10].duration_micros for k in range(1, 4) for nid in (3, 5, 8)]
    assert later != [base[nid] for _ in range(1, 4) for nid in (3, 5, 8)]
    assert all(d >= 1 for d in later)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        stitch(make_step(), 0)
    with pytest.raises(ValueError):
        stitch([], 2)
    with pytest.raises(ValueError):
        stitch([ChakraNode(id=1, type=METADATA_NODE)], 2)


def test_file_round_trip(tmp_path) -> None:
    path = tmp_path / "step.et"
    metadata = GlobalMetadata(version="x")
    write_trace(str(path), metadata, stitch(make_step(), 2))
    read_metadata, nodes = read_trace(str(path))
    assert read_metadata.version == "x"
    assert len(nodes) == 10
