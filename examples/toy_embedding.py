"""A tiny deterministic text embedding, so the vector store can be tried with no API key.

Demo only. It hashes words into a fixed-size vector, so texts that share words land close
together; it knows nothing about meaning ("car" and "automobile" are unrelated). Real runs
use the OpenRouter embedding model through `ai.clients.openrouter.OpenRouterClient.embed`.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import hashlib
import math
import re

# ── Constants ─────────────────────────────────────────────────────────────────

DIMENSIONS = 256
_WORD = re.compile(r"[a-z0-9]+")

# ── Public API ────────────────────────────────────────────────────────────────


def embed(text: str, dimensions: int = DIMENSIONS) -> list[float]:
    """Return a unit-length bag-of-words vector for `text`."""
    vector = [0.0] * dimensions
    for word in _WORD.findall(text.lower()):
        bucket = int(hashlib.md5(word.encode(), usedforsecurity=False).hexdigest(), 16)
        vector[bucket % dimensions] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]
