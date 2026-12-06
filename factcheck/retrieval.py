"""Evidence retrieval: Arabic and English Wikipedia, plus web search.

Results are cached on disk so repeated runs (and the evaluation) don't hit the
network again. Fact-checking sites are filtered out (see config.BLOCKED_DOMAINS).
"""

from __future__ import annotations

import json
import logging
import pathlib
import threading
from dataclasses import asdict, dataclass

import requests

from . import config

log = logging.getLogger(__name__)

CACHE_PATH = pathlib.Path(__file__).resolve().parent.parent / ".cache" / "retrieval.json"
_cache_lock = threading.Lock()
_cache: dict[str, list[dict]] | None = None


@dataclass
class Passage:
    title: str
    url: str
    text: str
    source: str  # wikipedia-ar | wikipedia-en | web

    def to_dict(self) -> dict:
        return asdict(self)


def _load_cache() -> dict[str, list[dict]]:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            _cache = {}
    return _cache


def _cached(key: str, fetch) -> list[Passage]:
    with _cache_lock:
        cache = _load_cache()
        if key in cache:
            return [Passage(**p) for p in cache[key]]
    try:
        passages = fetch()
    except Exception as exc:  # network trouble shouldn't stop the pipeline
        log.warning("retrieval failed for %s: %s", key, exc)
        return []
    with _cache_lock:
        cache = _load_cache()
        cache[key] = [p.to_dict() for p in passages]
        CACHE_PATH.parent.mkdir(exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return passages


def is_blocked(url: str) -> bool:
    low = url.lower()
    return any(d in low for d in config.BLOCKED_DOMAINS) or any(
        part in low for part in config.BLOCKED_URL_PARTS
    )


def search_wikipedia(query: str, lang: str, k: int = config.PASSAGES_PER_SEARCH) -> list[Passage]:
    def fetch() -> list[Passage]:
        api = f"https://{lang}.wikipedia.org/w/api.php"
        headers = {"User-Agent": config.USER_AGENT}
        hits = requests.get(
            api,
            params={"action": "query", "list": "search", "srsearch": query,
                    "srlimit": k, "format": "json"},
            headers=headers, timeout=20,
        ).json().get("query", {}).get("search", [])
        if not hits:
            return []
        pages = requests.get(
            api,
            params={"action": "query", "prop": "extracts|info", "inprop": "url",
                    "exintro": 1, "explaintext": 1, "exchars": config.MAX_PASSAGE_CHARS,
                    "pageids": "|".join(str(h["pageid"]) for h in hits), "format": "json"},
            headers=headers, timeout=20,
        ).json().get("query", {}).get("pages", {})
        order = {h["pageid"]: i for i, h in enumerate(hits)}
        out = []
        for page in sorted(pages.values(), key=lambda p: order.get(p.get("pageid"), 99)):
            text = (page.get("extract") or "").strip()
            if text:
                out.append(Passage(page.get("title", ""), page.get("fullurl", ""), text,
                                   f"wikipedia-{lang}"))
        return out

    return _cached(f"wiki|{lang}|{query}", fetch)


def search_web(query: str, k: int = config.PASSAGES_PER_SEARCH) -> list[Passage]:
    def fetch() -> list[Passage]:
        from ddgs import DDGS

        results: list[dict] = []
        last_error: Exception | None = None
        for backend in ("auto", "bing", "brave"):  # some backends return nothing for Arabic
            try:
                results = DDGS().text(query, max_results=k * 4, backend=backend)
            except Exception as exc:
                last_error = exc
                continue
            if results:
                break
        if not results and last_error:
            raise last_error

        out = []
        for r in results:
            url = r.get("href") or ""
            body = (r.get("body") or "").strip()
            if not url or not body or is_blocked(url):
                continue
            out.append(Passage(r.get("title") or url, url, body[: config.MAX_PASSAGE_CHARS], "web"))
            if len(out) >= k:
                break
        return out

    return _cached(f"web|{query}", fetch)


def gather(queries: list[str], seen_urls: set[str], limit: int) -> list[Passage]:
    """Run each query against Wikipedia (ar + en) and the web; return new passages.

    Results are taken from the queries in turn, so one query can't fill every slot.
    """
    per_query: list[list[Passage]] = []
    for q in queries:
        q = q.strip()
        if not q:
            continue
        candidates = search_wikipedia(q, "ar") + search_wikipedia(q, "en")
        if config.USE_WEB_SEARCH:
            candidates += search_web(q)
        per_query.append(candidates)

    found: list[Passage] = []
    for rank in range(max((len(c) for c in per_query), default=0)):
        for candidates in per_query:
            if rank >= len(candidates):
                continue
            p = candidates[rank]
            if p.url in seen_urls or is_blocked(p.url):
                continue
            seen_urls.add(p.url)
            found.append(p)
            if len(found) >= limit:
                return found
    return found
