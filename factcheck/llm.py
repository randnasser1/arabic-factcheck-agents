"""Thin wrapper around a local Ollama model, with JSON parsing and retries."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache

from langchain_ollama import ChatOllama

from . import config

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _model(json_mode: bool, max_tokens: int) -> ChatOllama:
    return ChatOllama(
        model=config.MODEL,
        base_url=config.OLLAMA_URL,
        temperature=0,
        num_ctx=config.NUM_CTX,
        num_predict=max_tokens,
        format="json" if json_mode else None,
        keep_alive="30m",  # keep the model in memory between calls
        client_kwargs={"timeout": config.LLM_TIMEOUT_S},
    )


def _parse_json(text: str) -> dict | None:
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def chat_json(system: str, user: str, *, max_tokens: int = 400, retries: int = 2) -> dict:
    """Ask for a JSON object. Returns {} if the model never produces valid JSON."""
    for attempt in range(retries + 1):
        try:
            reply = _model(True, max_tokens).invoke([("system", system), ("human", user)])
        except Exception as exc:  # network error, timeout, model not pulled
            log.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
            continue
        parsed = _parse_json(str(reply.content))
        if parsed is not None:
            return parsed
        log.warning("LLM returned invalid JSON (attempt %d)", attempt + 1)
    return {}


CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def has_cjk(text: str) -> bool:
    """Small Qwen models sometimes drift into Chinese; we detect and fix that."""
    return bool(CJK.search(text))


def chat_text(system: str, user: str, *, max_tokens: int = 250, retries: int = 1) -> str:
    """Free-text answer. Retries once if the model drifts into Chinese, then strips it."""
    text = ""
    for _ in range(retries + 1):
        try:
            reply = _model(False, max_tokens).invoke([("system", system), ("human", user)])
        except Exception as exc:
            log.warning("LLM call failed: %s", exc)
            continue
        text = str(reply.content).strip()
        if not has_cjk(text):
            return text
        log.warning("model drifted into Chinese; retrying")
    return re.sub(r"\s{2,}", " ", CJK.sub("", text)).strip()
