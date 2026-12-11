"""Memory consolidation: pruning, promotion, compression, edge maintenance.

The "sleep cycle" — periodic maintenance that keeps the memory store healthy.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from agent_memory.co_access import CoAccessTracker
from agent_memory.memory_node import DEFAULT_STABILITY, MemoryTier
from agent_memory.memory_store import MemoryStore

log = logging.getLogger(__name__)

# Thresholds
PRUNE_THRESHOLD = 0.05  # retrievability below this → prune
PROMOTE_WORKING_TO_SHORT = 3  # access_count to promote WORKING → SHORT_TERM
PROMOTE_SHORT_TO_LONG = 10  # access_count to promote SHORT_TERM → LONG_TERM
COMPRESS_AGE_HOURS = 168  # 7 days — episodic memories older than this get summaries
CO_ACCESS_STRENGTHEN_THRESHOLD = 5  # pairs co-accessed this many times get edges


@dataclass
class ConsolidationReport:
    pruned: int = 0
    promoted: int = 0
    compressed: int = 0
    edges_strengthened: int = 0
    edges_decayed: int = 0

    def __str__(self) -> str:
        return (
            f"Consolidation: {self.pruned} pruned, {self.promoted} promoted, "
            f"{self.compressed} compressed, {self.edges_strengthened} edges strengthened, "
            f"{self.edges_decayed} edges decayed"
        )


def consolidate(
    store: MemoryStore,
    summarizer_fn: Callable[[str, int], str] | None = None,
    co_access: CoAccessTracker | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
) -> ConsolidationReport:
    """Run the full consolidation cycle.

    Args:
        store: The memory store to consolidate.
        summarizer_fn: Optional function(content, max_words) -> summary.
        co_access: Optional co-access tracker for edge maintenance.
        dry_run: If True, compute what would happen but don't modify anything.
        now: Override current time (for testing).
    """
    now = now or datetime.now(UTC)
    report = ConsolidationReport()
    all_memories = store.get_all()

    # Phase 1: Prune — delete memories with very low retrievability
    for mem in all_memories:
        if mem.is_core:
            continue
        r = mem.retrievability(now)
        if r < PRUNE_THRESHOLD:
            log.info(f"Pruning memory {mem.id} (R={r:.4f})")
            report.pruned += 1
            if not dry_run:
                store.delete(mem.id)

    # Refresh list after pruning
    if not dry_run and report.pruned > 0:
        all_memories = store.get_all()

    # Phase 2: Promote — upgrade tier for frequently accessed memories
    for mem in all_memories:
        if mem.is_core:
            continue
        promoted = False
        if mem.tier == MemoryTier.WORKING and mem.access_count >= PROMOTE_WORKING_TO_SHORT:
            mem.tier = MemoryTier.SHORT_TERM
            mem.stability = max(mem.stability, DEFAULT_STABILITY[MemoryTier.SHORT_TERM])
            promoted = True
        elif mem.tier == MemoryTier.SHORT_TERM and mem.access_count >= PROMOTE_SHORT_TO_LONG:
            mem.tier = MemoryTier.LONG_TERM
            mem.stability = max(mem.stability, DEFAULT_STABILITY[MemoryTier.LONG_TERM])
            promoted = True

        if promoted:
            log.info(f"Promoting memory {mem.id} to {mem.tier.value}")
            report.promoted += 1
            if not dry_run:
                store.update(mem)

    # Phase 3: Compress — generate summaries for old episodic memories
    if summarizer_fn:
        for mem in all_memories:
            if mem.memory_type.value != "EPISODIC":
                continue
            if mem.summary:
                continue
            age_hours = (now - mem.created_at).total_seconds() / 3600
            if age_hours < COMPRESS_AGE_HOURS:
                continue
            log.info(f"Compressing memory {mem.id} (age={age_hours:.0f}h)")
            report.compressed += 1
            if not dry_run:
                mem.summary = summarizer_fn(mem.content, 50)
                store.update(mem)

    # Phase 4: Edge maintenance
    if co_access:
        counts = co_access.get_counts()
        for (id_a, id_b), count in counts.items():
            if count >= CO_ACCESS_STRENGTHEN_THRESHOLD:
                # Check both memories still exist
                if store.get_by_id(id_a) and store.get_by_id(id_b):
                    log.info(f"Strengthening edge {id_a} <-> {id_b} (count={count})")
                    report.edges_strengthened += 1
                    if not dry_run:
                        store.add_edge(id_a, id_b)

    return report
