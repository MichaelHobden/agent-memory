"""MemoryNode: the fundamental unit of agent-memory.

Models biological memory with Ebbinghaus forgetting curve decay,
long-term potentiation on recall, tiered storage, and graph edges.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class MemoryType(StrEnum):
    SEMANTIC = "SEMANTIC"
    EPISODIC = "EPISODIC"
    PROCEDURAL = "PROCEDURAL"
    SENSORY = "SENSORY"


class MemoryTier(StrEnum):
    CORE = "CORE"
    LONG_TERM = "LONG_TERM"
    SHORT_TERM = "SHORT_TERM"
    WORKING = "WORKING"


# Default stability values in hours
DEFAULT_STABILITY: dict[MemoryTier, float] = {
    MemoryTier.CORE: float("inf"),
    MemoryTier.LONG_TERM: 720.0,
    MemoryTier.SHORT_TERM: 24.0,
    MemoryTier.WORKING: 1.0,
}


@dataclass
class MemoryNode:
    content: str
    memory_type: MemoryType = MemoryType.SEMANTIC
    tier: MemoryTier = MemoryTier.SHORT_TERM

    # Identity
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    summary: str | None = None
    embedding: list[float] | None = None

    # Metadata
    tags: list[str] = field(default_factory=list)
    edges: list[str] = field(default_factory=list)  # IDs of connected memories
    source: str | None = None
    session_id: str | None = None

    # Forgetting curve parameters
    stability: float = 0.0  # hours; 0 means "use tier default"
    last_accessed: datetime = field(default_factory=lambda: datetime.now(UTC))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    access_count: int = 0

    # Scoring modifiers
    confidence: float = 1.0
    explicit_priority: float = 0.0  # 0-1 boost
    is_core: bool = False

    def __post_init__(self) -> None:
        if self.stability == 0.0:
            self.stability = DEFAULT_STABILITY[self.tier]
        if self.is_core or self.tier == MemoryTier.CORE:
            self.is_core = True
            self.tier = MemoryTier.CORE
            self.stability = float("inf")

    # --- Forgetting curve ---

    def retrievability(self, now: datetime | None = None) -> float:
        """R = e^(-t/S) where t = hours since last access, S = stability.

        Core memories always return 1.0.
        """
        if self.is_core or self.stability == float("inf"):
            return 1.0
        now = now or datetime.now(UTC)
        hours_elapsed = (now - self.last_accessed).total_seconds() / 3600.0
        if hours_elapsed < 0:
            hours_elapsed = 0.0
        return math.exp(-hours_elapsed / self.stability)

    def recall(self, now: datetime | None = None) -> None:
        """Simulate a memory being accessed: strengthen stability via LTP."""
        now = now or datetime.now(UTC)
        self.last_accessed = now
        self.access_count += 1
        if not self.is_core and self.stability != float("inf"):
            # Long-term potentiation: S_new = S_old * (1 + 1.5 * S_old^(-0.25))
            self.stability = self.stability * (1.0 + 1.5 * self.stability ** (-0.25))

    # --- Core pinning ---

    def pin_as_core(self) -> None:
        self.is_core = True
        self.tier = MemoryTier.CORE
        self.stability = float("inf")

    def unpin_core(self, new_tier: MemoryTier = MemoryTier.LONG_TERM) -> None:
        self.is_core = False
        self.tier = new_tier
        self.stability = DEFAULT_STABILITY[new_tier]

    # --- Dedup ---

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]

    # --- Serialization helpers ---

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "summary": self.summary,
            "memory_type": self.memory_type.value,
            "tier": self.tier.value,
            "tags": self.tags,
            "edges": self.edges,
            "source": self.source,
            "session_id": self.session_id,
            "stability": self.stability,
            "last_accessed": self.last_accessed.isoformat(),
            "created_at": self.created_at.isoformat(),
            "access_count": self.access_count,
            "confidence": self.confidence,
            "explicit_priority": self.explicit_priority,
            "is_core": self.is_core,
        }

    @classmethod
    def from_dict(cls, d: dict) -> MemoryNode:
        node = cls(
            id=d["id"],
            content=d["content"],
            summary=d.get("summary"),
            memory_type=MemoryType(d["memory_type"]),
            tier=MemoryTier(d["tier"]),
            tags=d.get("tags", []),
            edges=d.get("edges", []),
            source=d.get("source"),
            session_id=d.get("session_id"),
            stability=d.get("stability", 0.0),
            last_accessed=datetime.fromisoformat(d["last_accessed"]),
            created_at=datetime.fromisoformat(d["created_at"]),
            access_count=d.get("access_count", 0),
            confidence=d.get("confidence", 1.0),
            explicit_priority=d.get("explicit_priority", 0.0),
            is_core=d.get("is_core", False),
        )
        return node


# --- Scoring ---


@dataclass
class ScoringWeights:
    retrievability: float = 0.35
    semantic_similarity: float = 0.30
    frequency: float = 0.15
    priority: float = 0.20


SCORING_PROFILES: dict[str, ScoringWeights] = {
    "default": ScoringWeights(),
    "inbox_triage": ScoringWeights(
        retrievability=0.25,
        semantic_similarity=0.35,
        frequency=0.15,
        priority=0.25,
    ),
    "calendar": ScoringWeights(
        retrievability=0.40,
        semantic_similarity=0.25,
        frequency=0.10,
        priority=0.25,
    ),
    "research": ScoringWeights(
        retrievability=0.20,
        semantic_similarity=0.45,
        frequency=0.15,
        priority=0.20,
    ),
}


def score_memory(
    memory: MemoryNode,
    semantic_similarity: float = 0.0,
    weights: ScoringWeights | None = None,
    now: datetime | None = None,
) -> float:
    """Score a memory for context inclusion.

    score = (α*R + β*sem_sim + γ*freq + δ*priority) * confidence
    Core memories get a floor of 0.85.
    """
    weights = weights or SCORING_PROFILES["default"]

    r = memory.retrievability(now)
    freq = min(memory.access_count / 50.0, 1.0)  # normalize to [0, 1]
    priority = memory.explicit_priority

    score = (
        weights.retrievability * r
        + weights.semantic_similarity * semantic_similarity
        + weights.frequency * freq
        + weights.priority * priority
    ) * memory.confidence

    if memory.is_core:
        score = max(score, 0.85)

    return score
