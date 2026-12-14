"""Extract memorable facts from a short conversation with the real extractor.

    python -m examples.extract
    python -m examples.extract "User: I just moved to Lisbon." "Assistant: Nice!" "User: I work as a nurse."

Needs OPENROUTER_API_KEY in `.env` (one LLM call, a fraction of a cent). Lines are
`User: ...` or `Assistant: ...`; with none given a sample conversation is used. Prints each
fact with its entities, confidence and memory type. No vector store or Neo4j is involved.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse
import asyncio

from ai.clients.openrouter import OpenRouterClient
from ai.config.settings import Settings
from ai.models.memory import MemoryScope
from ai.pipeline.extractor import MemoryExtractor
from evals.extraction import to_messages

# ── Constants ─────────────────────────────────────────────────────────────────

SAMPLE = [
    "User: Hi, I'm Alex, a senior ML engineer at a fintech startup in London.",
    "Assistant: Nice to meet you, Alex!",
    "User: I mostly write Python and PyTorch. I have a dog named Pixel, and I hate olives.",
    "User: Oh, and thanks for the help earlier!",
]

# ── Core ──────────────────────────────────────────────────────────────────────


async def run(lines: list[str]) -> None:
    """Extract and print the facts for `lines`."""
    settings = Settings()
    if not settings.openrouter_api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in .env first.")
    async with OpenRouterClient(settings) as llm:
        facts = await MemoryExtractor(llm).extract(to_messages(lines), MemoryScope(user_id="demo"))
    if not facts:
        print("(no memorable facts)")
    for fact in facts:
        print(f"- {fact.content}")
        print(f"    entities={fact.entities} confidence={fact.confidence} type={fact.memory_type.value}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lines", nargs="*", help="conversation lines, 'User: ...' / 'Assistant: ...'")
    args = parser.parse_args()
    asyncio.run(run(args.lines or SAMPLE))


if __name__ == "__main__":
    main()
