"""Single-model baselines, to measure what the agents actually add.

- closed_book: one LLM call, no retrieval.
- single_rag: retrieve with the claim itself, then one Judge call.
"""

from __future__ import annotations

import time

from . import config, prompts
from .graph import normalize_verdict
from .llm import chat_json
from .retrieval import gather


def closed_book(claim: str) -> dict:
    start = time.perf_counter()
    out = chat_json(prompts.CLOSED_BOOK, f"Claim: {claim}")
    return {
        "verdict": normalize_verdict(out.get("verdict")),
        "reason": str(out.get("reason", "")),
        "latency_s": round(time.perf_counter() - start, 1),
    }


def single_rag(claim: str) -> dict:
    start = time.perf_counter()
    passages = [p.to_dict() for p in gather([claim[:120]], set(), limit=config.MAX_PASSAGES)]
    out = chat_json(prompts.SINGLE_RAG, f"Claim: {claim}\n\nSources:\n{prompts.format_sources(passages)}")
    return {
        "verdict": normalize_verdict(out.get("verdict")),
        "reason": str(out.get("reason", "")),
        "n_passages": len(passages),
        "latency_s": round(time.perf_counter() - start, 1),
    }
