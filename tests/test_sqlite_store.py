"""Tests for SQLiteMemoryStore: CRUD, vector search, graph ops."""

from pathlib import Path

import pytest

from agent_memory.memory_node import MemoryNode, MemoryTier, MemoryType
from agent_memory.sqlite_store import SQLiteMemoryStore


@pytest.fixture
def store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(tmp_path / "test.db")


@pytest.fixture
def seeded_store(store: SQLiteMemoryStore) -> SQLiteMemoryStore:
    nodes = [
        MemoryNode(
            id="m1",
            content="User name is Alex",
            memory_type=MemoryType.SEMANTIC,
            is_core=True,
            tags=["identity"],
        ),
        MemoryNode(
            id="m2",
            content="Check sender first when triaging",
            memory_type=MemoryType.PROCEDURAL,
            tier=MemoryTier.LONG_TERM,
            tags=["inbox_triage"],
        ),
        MemoryNode(
            id="m3",
            content="Met Sam for coffee",
            memory_type=MemoryType.EPISODIC,
            tier=MemoryTier.SHORT_TERM,
            tags=["personal"],
        ),
        MemoryNode(
            id="m4", content="Working memory scratch", memory_type=MemoryType.SENSORY, tier=MemoryTier.WORKING
        ),
    ]
    for n in nodes:
        store.store(n)
    return store


class TestCRUD:
    def test_store_and_retrieve(self, store: SQLiteMemoryStore):
        node = MemoryNode(id="abc", content="hello world")
        store.store(node)
        got = store.get_by_id("abc")
        assert got is not None
        assert got.content == "hello world"

    def test_get_nonexistent(self, store: SQLiteMemoryStore):
        assert store.get_by_id("nope") is None

    def test_update(self, store: SQLiteMemoryStore):
        node = MemoryNode(id="upd", content="original")
        store.store(node)
        node.content = "updated"
        store.update(node)
        got = store.get_by_id("upd")
        assert got is not None
        assert got.content == "updated"

    def test_delete(self, store: SQLiteMemoryStore):
        node = MemoryNode(id="del", content="to delete")
        store.store(node)
        store.delete("del")
        assert store.get_by_id("del") is None

    def test_infinity_stability_round_trip(self, store: SQLiteMemoryStore):
        node = MemoryNode(id="inf", content="core", is_core=True)
        assert node.stability == float("inf")
        store.store(node)
        got = store.get_by_id("inf")
        assert got is not None
        assert got.stability == float("inf")
        assert got.is_core is True


class TestBatch:
    def test_get_by_tier(self, seeded_store: SQLiteMemoryStore):
        core = seeded_store.get_by_tier(MemoryTier.CORE)
        assert len(core) == 1
        assert core[0].id == "m1"

    def test_get_by_type_and_tags(self, seeded_store: SQLiteMemoryStore):
        procs = seeded_store.get_by_type_and_tags(MemoryType.PROCEDURAL, tags=["inbox_triage"])
        assert len(procs) == 1
        assert procs[0].id == "m2"

    def test_get_recent(self, seeded_store: SQLiteMemoryStore):
        recent = seeded_store.get_recent(2)
        assert len(recent) == 2

    def test_get_all(self, seeded_store: SQLiteMemoryStore):
        assert len(seeded_store.get_all()) == 4

    def test_count(self, seeded_store: SQLiteMemoryStore):
        assert seeded_store.count() == 4
        assert seeded_store.count(MemoryTier.CORE) == 1
        assert seeded_store.count(MemoryTier.LONG_TERM) == 1


class TestVectorSearch:
    def test_vector_search_returns_ordered(self, store: SQLiteMemoryStore):
        # Create nodes with known embeddings
        n1 = MemoryNode(id="v1", content="about dogs", embedding=[1.0, 0.0, 0.0])
        n2 = MemoryNode(id="v2", content="about cats", embedding=[0.9, 0.1, 0.0])
        n3 = MemoryNode(id="v3", content="about cars", embedding=[0.0, 0.0, 1.0])
        for n in [n1, n2, n3]:
            store.store(n)

        results = store.vector_search([1.0, 0.0, 0.0], limit=3)
        assert len(results) == 3
        assert results[0][0].id == "v1"  # exact match
        assert results[1][0].id == "v2"  # close match
        assert results[0][1] > results[1][1] > results[2][1]  # descending similarity

    def test_vector_search_with_type_filter(self, store: SQLiteMemoryStore):
        n1 = MemoryNode(id="vt1", content="semantic", memory_type=MemoryType.SEMANTIC, embedding=[1.0, 0.0])
        n2 = MemoryNode(id="vt2", content="episodic", memory_type=MemoryType.EPISODIC, embedding=[0.9, 0.1])
        store.store(n1)
        store.store(n2)

        results = store.vector_search([1.0, 0.0], type_filter=[MemoryType.SEMANTIC])
        assert len(results) == 1
        assert results[0][0].id == "vt1"

    def test_vector_search_min_similarity(self, store: SQLiteMemoryStore):
        n1 = MemoryNode(id="vs1", content="match", embedding=[1.0, 0.0])
        n2 = MemoryNode(id="vs2", content="no match", embedding=[-1.0, 0.0])
        store.store(n1)
        store.store(n2)

        results = store.vector_search([1.0, 0.0], min_similarity=0.5)
        assert len(results) == 1
        assert results[0][0].id == "vs1"


class TestGraph:
    def test_add_edge_and_get_connected(self, seeded_store: SQLiteMemoryStore):
        seeded_store.add_edge("m1", "m2")
        seeded_store.add_edge("m2", "m3")

        connected = seeded_store.get_connected("m1", max_depth=1)
        assert len(connected) == 1
        assert connected[0].id == "m2"

        connected_deep = seeded_store.get_connected("m1", max_depth=2)
        ids = {n.id for n in connected_deep}
        assert "m2" in ids
        assert "m3" in ids

    def test_edges_persist_on_store(self, store: SQLiteMemoryStore):
        n1 = MemoryNode(id="e1", content="one")
        n2 = MemoryNode(id="e2", content="two")
        store.store(n1)
        store.store(n2)
        store.add_edge("e1", "e2")

        got = store.get_by_id("e1")
        assert got is not None
        assert "e2" in got.edges
