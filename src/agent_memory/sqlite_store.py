"""SQLite-backed MemoryStore with brute-force vector search."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from agent_memory.memory_node import MemoryNode, MemoryTier, MemoryType
from agent_memory.memory_store import MemoryStore

_INF_SENTINEL = -1.0  # serialized form of infinity stability


class SQLiteMemoryStore(MemoryStore):
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    # --- Schema ---

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                summary TEXT,
                memory_type TEXT NOT NULL,
                tier TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                source TEXT,
                session_id TEXT,
                stability REAL NOT NULL,
                last_accessed TEXT NOT NULL,
                created_at TEXT NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 1.0,
                explicit_priority REAL NOT NULL DEFAULT 0.0,
                is_core INTEGER NOT NULL DEFAULT 0,
                content_hash TEXT
            );

            CREATE TABLE IF NOT EXISTS edges (
                id_a TEXT NOT NULL,
                id_b TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL,
                PRIMARY KEY (id_a, id_b),
                FOREIGN KEY (id_a) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (id_b) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                memory_id TEXT PRIMARY KEY,
                embedding TEXT NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
            CREATE INDEX IF NOT EXISTS idx_memories_tier ON memories(tier);
            CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed);
            CREATE INDEX IF NOT EXISTS idx_memories_is_core ON memories(is_core);
        """)
        self._conn.commit()

    # --- Serialization ---

    def _serialize_stability(self, val: float) -> float:
        return _INF_SENTINEL if math.isinf(val) else val

    def _deserialize_stability(self, val: float) -> float:
        return float("inf") if val == _INF_SENTINEL else val

    def _row_to_node(self, row: sqlite3.Row) -> MemoryNode:
        d = dict(row)
        stability = self._deserialize_stability(d["stability"])
        # Build node without triggering __post_init__ tier/stability overrides
        node = MemoryNode.__new__(MemoryNode)
        node.id = d["id"]
        node.content = d["content"]
        node.summary = d["summary"]
        node.memory_type = MemoryType(d["memory_type"])
        node.tier = MemoryTier(d["tier"])
        node.tags = json.loads(d["tags"])
        node.edges = []
        node.source = d["source"]
        node.session_id = d["session_id"]
        node.stability = stability
        node.last_accessed = datetime.fromisoformat(d["last_accessed"])
        node.created_at = datetime.fromisoformat(d["created_at"])
        node.access_count = d["access_count"]
        node.confidence = d["confidence"]
        node.explicit_priority = d["explicit_priority"]
        node.is_core = bool(d["is_core"])
        node.embedding = None
        # Load edges
        cursor = self._conn.execute(
            "SELECT id_b FROM edges WHERE id_a = ? UNION SELECT id_a FROM edges WHERE id_b = ?",
            (node.id, node.id),
        )
        node.edges = [r["id_b"] if isinstance(r, sqlite3.Row) else r[0] for r in cursor.fetchall()]
        # Load embedding
        emb_row = self._conn.execute(
            "SELECT embedding FROM embeddings WHERE memory_id = ?", (node.id,)
        ).fetchone()
        if emb_row:
            node.embedding = json.loads(emb_row["embedding"])
        return node

    # --- CRUD ---

    def store(self, node: MemoryNode) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO memories
            (id, content, summary, memory_type, tier, tags, source, session_id,
             stability, last_accessed, created_at, access_count, confidence,
             explicit_priority, is_core, content_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.id,
                node.content,
                node.summary,
                node.memory_type.value,
                node.tier.value,
                json.dumps(node.tags),
                node.source,
                node.session_id,
                self._serialize_stability(node.stability),
                node.last_accessed.isoformat(),
                node.created_at.isoformat(),
                node.access_count,
                node.confidence,
                node.explicit_priority,
                int(node.is_core),
                node.content_hash,
            ),
        )
        if node.embedding:
            self._conn.execute(
                "INSERT OR REPLACE INTO embeddings (memory_id, embedding) VALUES (?, ?)",
                (node.id, json.dumps(node.embedding)),
            )
        # Store edges
        for edge_id in node.edges:
            self._ensure_edge(node.id, edge_id)
        self._conn.commit()

    def get_by_id(self, memory_id: str) -> MemoryNode | None:
        row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_node(row) if row else None

    def update(self, node: MemoryNode) -> None:
        self.store(node)

    def delete(self, memory_id: str) -> None:
        self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.execute("DELETE FROM edges WHERE id_a = ? OR id_b = ?", (memory_id, memory_id))
        self._conn.execute("DELETE FROM embeddings WHERE memory_id = ?", (memory_id,))
        self._conn.commit()

    # --- Batch ---

    def get_by_tier(self, tier: MemoryTier) -> list[MemoryNode]:
        rows = self._conn.execute("SELECT * FROM memories WHERE tier = ?", (tier.value,)).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_by_type_and_tags(
        self,
        memory_type: MemoryType | None = None,
        tags: list[str] | None = None,
    ) -> list[MemoryNode]:
        query = "SELECT * FROM memories WHERE 1=1"
        params: list = []
        if memory_type is not None:
            query += " AND memory_type = ?"
            params.append(memory_type.value)
        rows = self._conn.execute(query, params).fetchall()
        nodes = [self._row_to_node(r) for r in rows]
        if tags:
            nodes = [n for n in nodes if any(t in n.tags for t in tags)]
        return nodes

    def get_recent(self, limit: int = 20) -> list[MemoryNode]:
        rows = self._conn.execute(
            "SELECT * FROM memories ORDER BY last_accessed DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_all(self) -> list[MemoryNode]:
        rows = self._conn.execute("SELECT * FROM memories").fetchall()
        return [self._row_to_node(r) for r in rows]

    # --- Vector search ---

    @property
    def supports_vector_search(self) -> bool:
        return True

    def vector_search(
        self,
        query_embedding: list[float],
        limit: int = 10,
        min_similarity: float = 0.0,
        type_filter: list[MemoryType] | None = None,
        tag_filter: list[str] | None = None,
    ) -> list[tuple[MemoryNode, float]]:
        """Brute-force cosine similarity over all stored embeddings."""
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return []

        rows = self._conn.execute(
            "SELECT e.memory_id, e.embedding, m.* FROM embeddings e JOIN memories m ON e.memory_id = m.id"
        ).fetchall()

        results: list[tuple[MemoryNode, float]] = []
        for row in rows:
            d = dict(row)
            emb = np.array(json.loads(d["embedding"]), dtype=np.float32)
            emb_norm = np.linalg.norm(emb)
            if emb_norm == 0:
                continue
            sim = float(np.dot(query_vec, emb) / (query_norm * emb_norm))
            if sim < min_similarity:
                continue
            node = self._row_to_node(row)
            if type_filter and node.memory_type not in type_filter:
                continue
            if tag_filter and not any(t in node.tags for t in tag_filter):
                continue
            results.append((node, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    # --- Graph ---

    def _ensure_edge(self, id_a: str, id_b: str) -> None:
        a, b = sorted([id_a, id_b])
        self._conn.execute(
            "INSERT OR IGNORE INTO edges (id_a, id_b, weight, created_at) VALUES (?, ?, 1.0, ?)",
            (a, b, datetime.now(UTC).isoformat()),
        )

    def add_edge(self, id_a: str, id_b: str) -> None:
        self._ensure_edge(id_a, id_b)
        self._conn.commit()

    def get_connected(self, memory_id: str, max_depth: int = 2) -> list[MemoryNode]:
        """BFS traversal from a starting node."""
        visited: set[str] = {memory_id}
        queue: deque[tuple[str, int]] = deque([(memory_id, 0)])
        result: list[MemoryNode] = []

        while queue:
            current_id, depth = queue.popleft()
            if depth > 0:
                node = self.get_by_id(current_id)
                if node:
                    result.append(node)
            if depth >= max_depth:
                continue
            neighbors = self._conn.execute(
                "SELECT id_b FROM edges WHERE id_a = ? UNION SELECT id_a FROM edges WHERE id_b = ?",
                (current_id, current_id),
            ).fetchall()
            for row in neighbors:
                nid = row[0]
                if nid not in visited:
                    visited.add(nid)
                    queue.append((nid, depth + 1))

        return result

    # --- Stats ---

    def count(self, tier: MemoryTier | None = None) -> int:
        if tier:
            row = self._conn.execute("SELECT COUNT(*) FROM memories WHERE tier = ?", (tier.value,)).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0]

    # --- Cleanup ---

    def close(self) -> None:
        self._conn.close()
