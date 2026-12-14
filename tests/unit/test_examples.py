"""The offline example (real Chroma, toy embeddings) keeps working."""
from __future__ import annotations

from ai.models.memory import Memory, MemoryScope
from examples.store import ALEX, SAM, build_store
from examples.toy_embedding import embed


def test_toy_embedding_is_deterministic_and_unit_length():
    a = embed("likes spicy ramen")
    assert a == embed("likes spicy ramen")
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_search_is_scoped_and_ranked(tmp_path):
    store = build_store(str(tmp_path))
    alex_hits = store.search(embed("what does the user like to eat?"), ALEX, top_k=3)
    assert "ramen" in alex_hits[0].memory.content
    sam_hits = store.search(embed("what does the user like to eat?"), SAM, top_k=3)
    assert [h.memory.content for h in sam_hits] == ["The user is a chef who likes to eat very simple food."]


def test_get_by_id_returns_the_stored_embedding(tmp_path):
    store = build_store(str(tmp_path))
    memory = Memory.new("The user plays chess.", MemoryScope(user_id="alex"))
    memory.embedding = embed(memory.content)
    store.upsert([memory])
    fetched = store.get_by_id(memory.id)
    assert fetched is not None and fetched.embedding is not None
    assert len(fetched.embedding) == len(memory.embedding)
