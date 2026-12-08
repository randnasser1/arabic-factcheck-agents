"""The multi-agent fact-checking graph (LangGraph).

Planner -> Researcher -> Skeptic --(needs more evidence)--> Researcher
                                 \\--(enough, or out of rounds)--> Judge -> Explainer
"""

from __future__ import annotations

import operator
import re
import time
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.graph import END, StateGraph

from . import config, prompts
from .llm import chat_json, chat_text, has_cjk
from .retrieval import gather

VERDICTS = ("SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO")
AGENT_LABELS = {
    "planner": "Planner",
    "researcher": "Researcher",
    "skeptic": "Skeptic",
    "judge": "Judge",
    "explainer": "Explainer",
}


class FactCheckState(TypedDict, total=False):
    claim: str
    explain: bool
    max_rounds: int
    language: str
    sub_claims: list[str]
    queries: list[str]
    passages: list[dict]
    research_summary: str
    findings: list[dict]
    objection: str
    pending_query: str
    rounds: int
    verdict: str
    confidence: float
    cited_sources: list[int]
    reason: str
    explanation: str
    transcript: Annotated[list[dict], operator.add]


def detect_language(text: str) -> str:
    arabic = len(re.findall(r"[؀-ۿ]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return "ar" if arabic >= latin else "en"


def normalize_verdict(value: Any) -> str:
    v = str(value or "").upper().replace(" ", "_")
    for verdict in VERDICTS:
        if verdict in v:
            return verdict
    return "NOT_ENOUGH_INFO"


def _say(agent: str, content: str) -> list[dict]:
    return [{"agent": agent, "content": content}]


# Nodes ---------------------------------------------------------------------


def planner(state: FactCheckState) -> dict:
    claim = state["claim"]
    out = chat_json(prompts.PLANNER, f"Claim: {claim}")
    queries = [q for q in out.get("queries", [])
               if isinstance(q, str) and q.strip() and not has_cjk(q)][:3]
    if not queries:  # fall back to the claim itself
        queries = [claim[:120]]
    sub_claims = [s for s in out.get("sub_claims", [])
                  if isinstance(s, str) and s.strip() and not has_cjk(s)][:2] or [claim]
    msg = "Sub-claims:\n" + "\n".join(f"- {s}" for s in sub_claims)
    msg += "\n\nSearching for:\n" + "\n".join(f"- `{q}`" for q in queries)
    return {
        "language": detect_language(claim),
        "sub_claims": sub_claims,
        "queries": queries,
        "passages": [],
        "rounds": 0,
        "transcript": _say("planner", msg),
    }


def researcher(state: FactCheckState) -> dict:
    passages = list(state.get("passages", []))
    queries = [state["pending_query"]] if state.get("pending_query") else state["queries"]
    seen = {p["url"] for p in passages}
    room = max(config.MAX_PASSAGES - len(passages), 0)
    new = [p.to_dict() for p in gather(queries, seen, limit=room)] if room else []
    passages += new

    out = chat_json(
        prompts.RESEARCHER,
        f"Claim: {state['claim']}\n\nSources:\n{prompts.format_sources(passages)}",
    )
    findings = [f for f in out.get("findings", []) if isinstance(f, dict)]
    summary = str(out.get("summary", "")).strip() or "I couldn't find sources about this claim."

    lines = [f"Found {len(new)} new source(s), {len(passages)} in total."]
    for f in findings:
        lines.append(f"- [{f.get('source')}] {f.get('stance', '?')}: “{str(f.get('quote', ''))[:160]}”")
    lines.append(f"\n{summary}")
    return {
        "passages": passages,
        "findings": findings,
        "research_summary": summary,
        "pending_query": "",
        "rounds": state.get("rounds", 0) + 1,
        "transcript": _say("researcher", "\n".join(lines)),
    }


def skeptic(state: FactCheckState) -> dict:
    out = chat_json(
        prompts.SKEPTIC,
        f"Claim: {state['claim']}\n\nSources:\n{prompts.format_sources(state['passages'])}"
        f"\n\nResearcher's summary: {state.get('research_summary', '')}",
    )
    objection = str(out.get("objection", "")).strip() or "No objection."
    sufficient = bool(out.get("evidence_is_sufficient", True))
    new_query = str(out.get("new_query", "")).strip()
    # A useful follow-up query is short keywords; small models sometimes write a sentence.
    if has_cjk(new_query) or len(new_query.split()) > 8:
        new_query = ""
    can_continue = state.get("rounds", 0) < state.get("max_rounds", config.MAX_RESEARCH_ROUNDS)
    asks_more = (not sufficient) and bool(new_query) and can_continue

    msg = objection
    if asks_more:
        msg += f"\n\nFollow-up query for the Researcher: `{new_query}`"
    elif not sufficient:
        msg += "\n\n(Research round limit reached; passing to the Judge.)"
    return {
        "objection": objection,
        "pending_query": new_query if asks_more else "",
        "transcript": _say("skeptic", msg),
    }


def judge(state: FactCheckState) -> dict:
    out = chat_json(
        prompts.JUDGE,
        f"Claim: {state['claim']}\n\nSources:\n{prompts.format_sources(state['passages'])}"
        f"\n\nResearcher: {state.get('research_summary', '')}"
        f"\nSkeptic: {state.get('objection', '')}",
    )
    verdict = normalize_verdict(out.get("verdict"))
    try:
        confidence = max(0.0, min(1.0, float(out.get("confidence", 0.5))))
    except (TypeError, ValueError):
        confidence = 0.5
    n = len(state.get("passages", []))
    cited = [int(c) for c in out.get("cited_sources", []) if str(c).isdigit() and 1 <= int(c) <= n]
    reason = str(out.get("reason", "")).strip()
    msg = f"**{verdict}** (confidence {confidence:.2f})"
    if cited:
        msg += " — sources " + ", ".join(f"[{c}]" for c in cited)
    msg += f"\n\n{reason}"
    return {
        "verdict": verdict,
        "confidence": confidence,
        "cited_sources": cited,
        "reason": reason,
        "transcript": _say("judge", msg),
    }


def explainer(state: FactCheckState) -> dict:
    cited = state.get("cited_sources", [])
    if state.get("language") == "ar":
        text = chat_text(
            prompts.EXPLAINER_AR,
            f"الادعاء: {state['claim']}\nالحكم: {prompts.VERDICT_AR[state['verdict']]}"
            f"\nالسبب (بالإنجليزية، ترجمه إلى العربية): {state.get('reason', '')}\nالمصادر: {cited}",
        )
    else:
        text = chat_text(
            prompts.EXPLAINER_EN,
            f"Claim: {state['claim']}\nVerdict: {state['verdict']}"
            f"\nReason: {state.get('reason', '')}\nSources: {cited}",
        )
    return {"explanation": text, "transcript": _say("explainer", text or "(no explanation)")}


# Wiring --------------------------------------------------------------------


def _after_skeptic(state: FactCheckState) -> str:
    return "researcher" if state.get("pending_query") else "judge"


def _after_judge(state: FactCheckState) -> str:
    return "explainer" if state.get("explain", True) else END


def build_graph():
    g = StateGraph(FactCheckState)
    for name, fn in [("planner", planner), ("researcher", researcher), ("skeptic", skeptic),
                     ("judge", judge), ("explainer", explainer)]:
        g.add_node(name, fn)
    g.set_entry_point("planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "skeptic")
    g.add_conditional_edges("skeptic", _after_skeptic, {"researcher": "researcher", "judge": "judge"})
    g.add_conditional_edges("judge", _after_judge, {"explainer": "explainer", END: END})
    g.add_edge("explainer", END)
    return g.compile()


_GRAPH = None


def graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def stream_claim(claim: str, explain: bool = True,
                 max_rounds: int = config.MAX_RESEARCH_ROUNDS) -> Iterator[tuple[str, dict]]:
    """Yield (node_name, update) as each agent finishes."""
    start = {"claim": claim, "explain": explain, "max_rounds": max_rounds, "transcript": []}
    for chunk in graph().stream(start,
                                stream_mode="updates"):
        for node, update in chunk.items():
            yield node, update or {}


def check_claim(claim: str, explain: bool = True) -> dict:
    """Run the whole pipeline and return the final state plus latency."""
    start = time.perf_counter()
    state = graph().invoke({"claim": claim, "explain": explain, "transcript": []})
    state["latency_s"] = round(time.perf_counter() - start, 1)
    return state
