"""Store memories for two users and search them. No API key, no Neo4j, no network.

    python -m examples.store "what does the user like to eat?"

Uses the real `ChromaMemoryStore` in a throwaway directory, with the toy word-hash
embedding from `examples/toy_embedding.py` instead of an embedding model. The point is the
store's behaviour: scoped search (one user never sees another's memories) and ranking.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse
import tempfile

from ai.clients.chroma_client import ChromaMemoryStore
from ai.config.settings import Settings
from ai.models.memory import Memory, MemoryScope
from examples.toy_embedding import embed

# ── Sample data ───────────────────────────────────────────────────────────────

ALEX = MemoryScope(user_id="alex")
SAM = MemoryScope(user_id="sam")

FACTS: list[tuple[MemoryScope, str]] = [
    (ALEX, "The user is a senior ML engineer at a fintech startup in London."),
    (ALEX, "The user loves hiking on weekends with their dog Pixel."),
    (ALEX, "The user likes to eat spicy ramen and dislikes olives."),
    (SAM, "The user is a chef who likes to eat very simple food."),
]

# ── Helpers ───────────────────────────────────────────────────────────────────


def build_store(path: str) -> ChromaMemoryStore:
    """Create a store under `path` and load the sample facts."""
    store = ChromaMemoryStore(Settings(chroma_persist_path=path, chroma_collection="demo"))
    store.initialize()
    memories = []
    for scope, text in FACTS:
        memory = Memory.new(text, scope)
        memory.embedding = embed(text)
        memories.append(memory)
    store.upsert(memories)
    return store


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        store = build_store(tmp)
        print(f"{store.count()} memories stored ({store.count(ALEX)} for alex)")
        for scope in (ALEX, SAM):
            print(f"\nsearch as {scope.user_id!r}: {args.query!r}")
            hits = store.search(embed(args.query), scope, top_k=args.top_k)
            for hit in hits:
                print(f"  {hit.score:.2f}  {hit.memory.content}")


if __name__ == "__main__":
    main()
