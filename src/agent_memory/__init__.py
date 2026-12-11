"""Biologically inspired memory for LLM agents.

Memories decay on a forgetting curve, strengthen when recalled, link to the
memories they are used alongside, and are pruned, promoted and summarised by
a periodic consolidation ("sleep") cycle.
"""

from .co_access import CoAccessTracker
from .consolidator import ConsolidationReport, consolidate
from .memory_node import (
    DEFAULT_STABILITY,
    SCORING_PROFILES,
    MemoryNode,
    MemoryTier,
    MemoryType,
    ScoringWeights,
    score_memory,
)
from .memory_store import MemoryStore
from .sqlite_store import SQLiteMemoryStore

__all__ = [
    "DEFAULT_STABILITY",
    "SCORING_PROFILES",
    "CoAccessTracker",
    "ConsolidationReport",
    "MemoryNode",
    "MemoryStore",
    "MemoryTier",
    "MemoryType",
    "SQLiteMemoryStore",
    "ScoringWeights",
    "consolidate",
    "score_memory",
]

__version__ = "0.1.0"
