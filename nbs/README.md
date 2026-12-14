# nbs (notebooks)

Explore Remembrane in-process, without running the FastAPI backend or the Streamlit UI.
Notebooks only call into `ai/` and `evals/`; no logic lives here, so anything worth keeping
moves into a package.

```bash
uv sync --all-extras          # the app's own dependencies
uv pip install -r nbs/requirements.txt
uv run jupyter lab nbs/
```

| Notebook | What it does | Needs API key |
|----------|--------------|---------------|
| `01_memory_store.ipynb` | `Memory` and `MemoryScope`, the Chroma store, scoped search, prompt context, update/delete | No (toy embeddings) |
| `02_extraction.ipynb` | Run the real extractor on normal talk, chit-chat and a correction | Yes (`OPENROUTER_API_KEY`) |
| `03_extraction_eval.ipynb` | How the eval scores a case; read a real `evals.extraction` report and its misses | Scorer: no. Report: run the eval first |

Neo4j is not needed by any notebook. Commit notebooks with outputs cleared, so diffs stay readable.
