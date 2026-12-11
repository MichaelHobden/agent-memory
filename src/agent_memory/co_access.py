"""Hebbian co-access tracking.

When memories appear together in a context window, their co-access
count increments — building associative links over time.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path


class CoAccessTracker:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._counts: Counter[tuple[str, str]] = Counter()
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            data = json.loads(self.path.read_text())
            for key, val in data.items():
                a, b = key.split("|")
                self._counts[(a, b)] = val

    def _save(self) -> None:
        data = {f"{a}|{b}": v for (a, b), v in self._counts.items()}
        self.path.write_text(json.dumps(data, indent=2))

    @staticmethod
    def _normalize_pair(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def record(self, memory_ids: list[str]) -> None:
        """Record that these memories appeared together in a context."""
        for a, b in combinations(sorted(set(memory_ids)), 2):
            self._counts[self._normalize_pair(a, b)] += 1
        self._save()

    def get_count(self, id_a: str, id_b: str) -> int:
        return self._counts.get(self._normalize_pair(id_a, id_b), 0)

    def get_counts(self) -> dict[tuple[str, str], int]:
        return dict(self._counts)

    def get_top_pairs(self, limit: int = 20) -> list[tuple[tuple[str, str], int]]:
        return self._counts.most_common(limit)

    def reset(self) -> None:
        self._counts.clear()
        self._save()
