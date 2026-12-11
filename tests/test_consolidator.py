"""Tests for memory consolidation: pruning, promotion, compression."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agent_memory.co_access import CoAccessTracker
from agent_memory.consolidator import (
    PROMOTE_SHORT_TO_LONG,
    PROMOTE_WORKING_TO_SHORT,
    consolidate,
)
from agent_memory.memory_node import MemoryNode, MemoryTier, MemoryType
from agent_memory.sqlite_store import SQLiteMemoryStore


@pytest.fixture
def store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(tmp_path / "test.db")


@pytest.fixture
def co_access(tmp_path: Path) -> CoAccessTracker:
    return CoAccessTracker(tmp_path / "co_access.json")


class TestPruning:
    def test_prunes_low_retrievability(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        # Working memory with 1h stability, 100h ago → R ≈ 0
        dead = MemoryNode(
            id="dead1",
            content="forgotten",
            tier=MemoryTier.WORKING,
            stability=1.0,
            last_accessed=now - timedelta(hours=100),
        )
        store.store(dead)
        assert store.count() == 1

        report = consolidate(store, now=now)
        assert report.pruned == 1
        assert store.count() == 0

    def test_never_prunes_core(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        core = MemoryNode(
            id="core1",
            content="immortal",
            is_core=True,
            last_accessed=now - timedelta(days=365),
        )
        store.store(core)

        report = consolidate(store, now=now)
        assert report.pruned == 0
        assert store.count() == 1

    def test_dry_run_doesnt_delete(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        dead = MemoryNode(
            id="dead2",
            content="forgotten",
            tier=MemoryTier.WORKING,
            stability=1.0,
            last_accessed=now - timedelta(hours=100),
        )
        store.store(dead)

        report = consolidate(store, dry_run=True, now=now)
        assert report.pruned == 1
        assert store.count() == 1  # Still there


class TestPromotion:
    def test_promotes_working_to_short(self, store: SQLiteMemoryStore):
        node = MemoryNode(
            id="promo1",
            content="accessed often",
            tier=MemoryTier.WORKING,
            stability=1.0,
            access_count=PROMOTE_WORKING_TO_SHORT,
        )
        store.store(node)

        report = consolidate(store)
        assert report.promoted == 1

        updated = store.get_by_id("promo1")
        assert updated is not None
        assert updated.tier == MemoryTier.SHORT_TERM

    def test_promotes_short_to_long(self, store: SQLiteMemoryStore):
        node = MemoryNode(
            id="promo2",
            content="very popular",
            tier=MemoryTier.SHORT_TERM,
            stability=24.0,
            access_count=PROMOTE_SHORT_TO_LONG,
        )
        store.store(node)

        report = consolidate(store)
        assert report.promoted == 1

        updated = store.get_by_id("promo2")
        assert updated is not None
        assert updated.tier == MemoryTier.LONG_TERM

    def test_no_promote_below_threshold(self, store: SQLiteMemoryStore):
        node = MemoryNode(
            id="nopromo",
            content="rarely accessed",
            tier=MemoryTier.WORKING,
            stability=1.0,
            access_count=1,
        )
        store.store(node)

        report = consolidate(store)
        assert report.promoted == 0


class TestCompression:
    def test_compresses_old_episodic(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        old_ep = MemoryNode(
            id="ep_old",
            content="Detailed episodic memory about an event that happened",
            memory_type=MemoryType.EPISODIC,
            tier=MemoryTier.LONG_TERM,
            created_at=now - timedelta(days=10),
        )
        store.store(old_ep)

        def mock_summarize(content: str, max_words: int) -> str:
            return "Summary of event"

        report = consolidate(store, summarizer_fn=mock_summarize, now=now)
        assert report.compressed == 1

        updated = store.get_by_id("ep_old")
        assert updated is not None
        assert updated.summary == "Summary of event"

    def test_skips_already_summarized(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        old_ep = MemoryNode(
            id="ep_sum",
            content="Old memory",
            summary="Already has a summary",
            memory_type=MemoryType.EPISODIC,
            tier=MemoryTier.LONG_TERM,
            created_at=now - timedelta(days=10),
        )
        store.store(old_ep)

        def mock_summarize(content: str, max_words: int) -> str:
            return "New summary"

        report = consolidate(store, summarizer_fn=mock_summarize, now=now)
        assert report.compressed == 0

    def test_skips_recent_episodic(self, store: SQLiteMemoryStore):
        now = datetime.now(UTC)
        recent_ep = MemoryNode(
            id="ep_new",
            content="Recent event",
            memory_type=MemoryType.EPISODIC,
            tier=MemoryTier.SHORT_TERM,
            created_at=now - timedelta(hours=1),
        )
        store.store(recent_ep)

        def mock_summarize(content: str, max_words: int) -> str:
            return "Summary"

        report = consolidate(store, summarizer_fn=mock_summarize, now=now)
        assert report.compressed == 0


class TestEdgeMaintenance:
    def test_strengthens_frequent_co_access(self, store: SQLiteMemoryStore, co_access: CoAccessTracker):
        n1 = MemoryNode(id="ea", content="memory a")
        n2 = MemoryNode(id="eb", content="memory b")
        store.store(n1)
        store.store(n2)

        # Record enough co-access to trigger edge creation
        for _ in range(6):
            co_access.record(["ea", "eb"])

        report = consolidate(store, co_access=co_access)
        assert report.edges_strengthened == 1

        connected = store.get_connected("ea", max_depth=1)
        assert any(n.id == "eb" for n in connected)
