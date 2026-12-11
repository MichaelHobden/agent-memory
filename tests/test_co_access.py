"""Tests for CoAccessTracker."""

from pathlib import Path

import pytest

from agent_memory.co_access import CoAccessTracker


@pytest.fixture
def tracker(tmp_path: Path) -> CoAccessTracker:
    return CoAccessTracker(tmp_path / "co_access.json")


class TestCoAccess:
    def test_record_and_count(self, tracker: CoAccessTracker):
        tracker.record(["a", "b", "c"])
        assert tracker.get_count("a", "b") == 1
        assert tracker.get_count("a", "c") == 1
        assert tracker.get_count("b", "c") == 1

    def test_order_independent(self, tracker: CoAccessTracker):
        tracker.record(["x", "y"])
        assert tracker.get_count("y", "x") == 1

    def test_accumulates(self, tracker: CoAccessTracker):
        tracker.record(["a", "b"])
        tracker.record(["a", "b"])
        tracker.record(["a", "b"])
        assert tracker.get_count("a", "b") == 3

    def test_reset(self, tracker: CoAccessTracker):
        tracker.record(["a", "b"])
        tracker.reset()
        assert tracker.get_count("a", "b") == 0
        assert tracker.get_counts() == {}

    def test_persistence(self, tmp_path: Path):
        path = tmp_path / "persist.json"
        t1 = CoAccessTracker(path)
        t1.record(["a", "b", "c"])

        t2 = CoAccessTracker(path)
        assert t2.get_count("a", "b") == 1
        assert t2.get_count("a", "c") == 1

    def test_top_pairs(self, tracker: CoAccessTracker):
        for _ in range(5):
            tracker.record(["a", "b"])
        for _ in range(3):
            tracker.record(["c", "d"])
        top = tracker.get_top_pairs(1)
        assert top[0][0] == ("a", "b")
        assert top[0][1] == 5
