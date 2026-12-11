"""Abstract MemoryStore interface.

Defines the contract for any memory storage backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from agent_memory.memory_node import MemoryNode, MemoryTier, MemoryType


class MemoryStore(ABC):
    """Abstract base for memory storage backends."""

    # --- CRUD ---

    @abstractmethod
    def store(self, node: MemoryNode) -> None:
        """Persist a memory node. Overwrites if ID already exists."""

    @abstractmethod
    def get_by_id(self, memory_id: str) -> MemoryNode | None:
        """Retrieve a single memory by ID."""

    @abstractmethod
    def update(self, node: MemoryNode) -> None:
        """Update an existing memory node."""

    @abstractmethod
    def delete(self, memory_id: str) -> None:
        """Delete a memory by ID."""

    # --- Batch ---

    @abstractmethod
    def get_by_tier(self, tier: MemoryTier) -> list[MemoryNode]:
        """Get all memories in a given tier."""

    @abstractmethod
    def get_by_type_and_tags(
        self,
        memory_type: MemoryType | None = None,
        tags: list[str] | None = None,
    ) -> list[MemoryNode]:
        """Filter memories by type and/or tags."""

    @abstractmethod
    def get_recent(self, limit: int = 20) -> list[MemoryNode]:
        """Get most recently accessed memories."""

    @abstractmethod
    def get_all(self) -> list[MemoryNode]:
        """Get every memory in the store."""

    # --- Vector search ---

    @property
    def supports_vector_search(self) -> bool:
        return False

    def vector_search(
        self,
        query_embedding: list[float],
        limit: int = 10,
        min_similarity: float = 0.0,
        type_filter: list[MemoryType] | None = None,
        tag_filter: list[str] | None = None,
    ) -> list[tuple[MemoryNode, float]]:
        """Search memories by embedding similarity. Returns (node, similarity) pairs."""
        raise NotImplementedError("This store does not support vector search")

    # --- Graph ---

    @abstractmethod
    def get_connected(self, memory_id: str, max_depth: int = 2) -> list[MemoryNode]:
        """BFS traversal of memory graph from a starting node."""

    @abstractmethod
    def add_edge(self, id_a: str, id_b: str) -> None:
        """Create a bidirectional edge between two memories."""

    # --- Stats ---

    @abstractmethod
    def count(self, tier: MemoryTier | None = None) -> int:
        """Count memories, optionally filtered by tier."""
