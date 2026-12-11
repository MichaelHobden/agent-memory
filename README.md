# agent-memory

Memory for LLM agents that behaves more like memory than a database. Memories fade unless they are used, get stronger each time they are recalled, link up with the memories they are used alongside, and are tidied by a periodic "sleep" cycle.

Everything runs on SQLite, and numpy is the only dependency.

## The model

**Forgetting curve.** Each memory has a stability `S` (in hours), and its retrievability decays as

```
R = e^(−t / S)        t = hours since last access
```

Core memories (identity, standing instructions) have `S = ∞` and never fade.

**Recall strengthens.** Every recall updates stability with a long-term-potentiation rule:

```
S ← S · (1 + 1.5 · S^(−0.25))
```

Weak memories gain a lot from one recall and strong ones gain less. With a short-term memory (`S = 24h`), one day without use leaves `R = 0.37`. Recall it three times and `S` rises to about 98h, so the same day leaves `R = 0.78`.

**Hebbian links.** `CoAccessTracker` counts how often pairs of memories appear in the same context window. Pairs that keep turning up together get a permanent edge ("neurons that fire together wire together"), and `get_connected` follows those edges at retrieval time.

**Tiers.** `WORKING → SHORT_TERM → LONG_TERM`, plus pinned `CORE`. Each tier has its own default stability.

**Consolidation ("sleep").** `consolidate()` runs four phases:

1. **Prune** memories whose retrievability has dropped below 0.05.
2. **Promote** memories that are used often to the next tier.
3. **Compress** episodic memories older than a week into summaries, using whatever summariser you pass in (for example, an LLM call).
4. **Strengthen** edges between pairs that are used together often.

**Scoring for retrieval.** `score_memory` mixes retrievability, semantic similarity, frequency and explicit priority with tunable weights, scaled by confidence. Core memories have a floor of 0.85.

## Usage

```python
from agent_memory import CoAccessTracker, MemoryNode, MemoryTier, MemoryType, SQLiteMemoryStore, consolidate

store = SQLiteMemoryStore("memory.db")
co_access = CoAccessTracker("co_access.json")

store.store(MemoryNode("Prefers British English", memory_type=MemoryType.SEMANTIC, is_core=True))
store.store(MemoryNode("Asked about OU registration dates", memory_type=MemoryType.EPISODIC, tier=MemoryTier.WORKING))

# when memories are used together in a prompt
co_access.record([m.id for m in store.get_recent(5)])

# periodically, e.g. nightly
report = consolidate(store, summarizer_fn=my_llm_summarise, co_access=co_access)
print(report)
```

`MemoryStore` is an abstract interface, so another backend (a vector database, say) only needs to implement it. `SQLiteMemoryStore` does vector search by brute-force cosine similarity over stored embeddings, which is fine up to tens of thousands of memories.

## Origin

Extracted from Nexus, a private personal-agent project. The idea is mine (memory modelled on forgetting curves, potentiation and consolidation). The implementation was written with [Claude Code](https://claude.com/claude-code). The tests cover decay, recall, tiering, the SQLite store, co-access tracking and every consolidation phase.

A companion library, [context-budget](https://github.com/MichaelHobden/context-budget), packs these memories into a model's context window.

MIT licence.
