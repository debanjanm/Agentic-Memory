# examples

Try the building blocks from the command line, without the backend or the UI. Run from the repo root.

```bash
# Scoped vector store, real Chroma, toy embeddings: no API key, no Neo4j
python -m examples.store "what does the user like to eat?"

# The real fact extractor on a conversation: needs OPENROUTER_API_KEY in .env
python -m examples.extract
python -m examples.extract "User: I just moved to Lisbon." "Assistant: Nice!" "User: I work as a nurse."
```

| Example | Needs | What it shows |
|---------|-------|---------------|
| `store` | nothing | Memories stored per user, search ranked by similarity, one user never sees another's |
| `extract` | `OPENROUTER_API_KEY` | Facts, entities, confidence and type pulled from a conversation (one short LLM call) |

`toy_embedding.py` hashes words into a vector so `store` runs offline. It matches shared
words, not meaning; real runs use the OpenRouter embedding model.

For step-by-step exploration use the notebooks in [`nbs/`](../nbs/).
