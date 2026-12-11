"""Tests for MemoryNode: forgetting curve, recall, scoring."""

from datetime import UTC, datetime, timedelta

from agent_memory.memory_node import (
    MemoryNode,
    MemoryTier,
    MemoryType,
    ScoringWeights,
    score_memory,
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TestRetrievability:
    def test_fresh_memory_near_one(self):
        node = MemoryNode(content="test", tier=MemoryTier.SHORT_TERM)
        assert node.retrievability() > 0.99

    def test_decays_over_time(self):
        now = _utc_now()
        node = MemoryNode(
            content="test",
            tier=MemoryTier.SHORT_TERM,
            last_accessed=now - timedelta(hours=12),
        )
        r = node.retrievability(now)
        assert 0.3 < r < 0.7  # ~0.607 for 12h with 24h stability

    def test_heavily_decayed(self):
        now = _utc_now()
        node = MemoryNode(
            content="test",
            tier=MemoryTier.WORKING,  # 1h stability
            last_accessed=now - timedelta(hours=10),
        )
        r = node.retrievability(now)
        assert r < 0.001

    def test_core_always_one(self):
        now = _utc_now()
        node = MemoryNode(
            content="core fact",
            tier=MemoryTier.CORE,
            is_core=True,
            last_accessed=now - timedelta(days=365),
        )
        assert node.retrievability(now) == 1.0

    def test_long_term_decays_slowly(self):
        now = _utc_now()
        node = MemoryNode(
            content="long term",
            tier=MemoryTier.LONG_TERM,  # 720h stability
            last_accessed=now - timedelta(hours=72),
        )
        r = node.retrievability(now)
        assert r > 0.9  # should still be strong


class TestRecall:
    def test_recall_updates_timestamp(self):
        old_time = _utc_now() - timedelta(hours=5)
        node = MemoryNode(content="test", last_accessed=old_time)
        node.recall()
        assert node.last_accessed > old_time

    def test_recall_increments_access_count(self):
        node = MemoryNode(content="test")
        assert node.access_count == 0
        node.recall()
        assert node.access_count == 1
        node.recall()
        assert node.access_count == 2

    def test_recall_strengthens_stability(self):
        node = MemoryNode(content="test", tier=MemoryTier.SHORT_TERM)
        original_stability = node.stability
        node.recall()
        assert node.stability > original_stability

    def test_core_recall_keeps_inf_stability(self):
        node = MemoryNode(content="core", is_core=True)
        node.recall()
        assert node.stability == float("inf")


class TestPinning:
    def test_pin_as_core(self):
        node = MemoryNode(content="test", tier=MemoryTier.SHORT_TERM)
        node.pin_as_core()
        assert node.is_core is True
        assert node.tier == MemoryTier.CORE
        assert node.stability == float("inf")

    def test_unpin_core(self):
        node = MemoryNode(content="test", is_core=True)
        node.unpin_core()
        assert node.is_core is False
        assert node.tier == MemoryTier.LONG_TERM
        assert node.stability == 720.0


class TestScoring:
    def test_core_memory_floor(self):
        node = MemoryNode(content="core", is_core=True)
        score = score_memory(node, semantic_similarity=0.0)
        assert score >= 0.85

    def test_weights_affect_ranking(self):
        node = MemoryNode(content="test", tier=MemoryTier.SHORT_TERM)
        # High semantic similarity should boost score with right weights
        score_high_sem = score_memory(
            node,
            semantic_similarity=0.9,
            weights=ScoringWeights(
                semantic_similarity=0.8, retrievability=0.1, frequency=0.05, priority=0.05
            ),
        )
        score_low_sem = score_memory(
            node,
            semantic_similarity=0.1,
            weights=ScoringWeights(
                semantic_similarity=0.8, retrievability=0.1, frequency=0.05, priority=0.05
            ),
        )
        assert score_high_sem > score_low_sem

    def test_confidence_multiplier(self):
        node_high = MemoryNode(content="test", confidence=1.0)
        node_low = MemoryNode(content="test", confidence=0.5)
        assert score_memory(node_high) > score_memory(node_low)

    def test_explicit_priority_boosts_score(self):
        node_boost = MemoryNode(content="test", explicit_priority=1.0)
        node_normal = MemoryNode(content="test", explicit_priority=0.0)
        assert score_memory(node_boost) > score_memory(node_normal)


class TestSerialization:
    def test_round_trip(self):
        node = MemoryNode(
            content="test content",
            memory_type=MemoryType.PROCEDURAL,
            tier=MemoryTier.LONG_TERM,
            tags=["a", "b"],
            edges=["x", "y"],
        )
        d = node.to_dict()
        restored = MemoryNode.from_dict(d)
        assert restored.content == node.content
        assert restored.memory_type == node.memory_type
        assert restored.tier == node.tier
        assert restored.tags == node.tags

    def test_content_hash_deterministic(self):
        a = MemoryNode(content="same content")
        b = MemoryNode(content="same content")
        assert a.content_hash == b.content_hash

    def test_content_hash_differs(self):
        a = MemoryNode(content="content A")
        b = MemoryNode(content="content B")
        assert a.content_hash != b.content_hash
