"""Gradio demo: watch the agents discuss a claim, live.

Run:  python app.py   (Ollama must be running with the model pulled)
"""

from __future__ import annotations

import json
import logging
import pathlib

import gradio as gr

from factcheck import config
from factcheck.graph import AGENT_LABELS, stream_claim

logging.basicConfig(level=logging.WARNING)

EXAMPLES = [
    e["claim"]
    for e in json.loads(
        (pathlib.Path(__file__).parent / "examples" / "demo_claims.json").read_text(encoding="utf-8")
    )
]

VERDICT_STYLE = {
    "SUPPORTED": ("✅", "Supported", "صحيح"),
    "REFUTED": ("❌", "Refuted", "غير صحيح"),
    "NOT_ENOUGH_INFO": ("❔", "Not enough evidence", "لا تتوفر أدلة كافية"),
}

# Each paragraph takes its direction from its own first letter, so Arabic and
# English lines both read correctly in the same chat.
CSS = """
.message, .message p, .message li, #verdict, #sources { unicode-bidi: plaintext; text-align: start; }
"""


def _verdict_md(state: dict) -> str:
    icon, en, ar = VERDICT_STYLE.get(state.get("verdict", ""), ("…", "", ""))
    md = f"## {icon} {en} · {ar}\n"
    if "confidence" in state:
        md += f"Confidence: **{state['confidence']:.2f}**\n\n"
    if state.get("explanation"):
        md += state["explanation"]
    return md


def _sources_md(state: dict) -> str:
    passages = state.get("passages", [])
    if not passages:
        return ""
    cited = set(state.get("cited_sources", []))
    lines = ["### Sources"]
    for i, p in enumerate(passages, 1):
        mark = " ⭐ cited by the Judge" if i in cited else ""
        lines.append(f"{i}. [{p['title']}]({p['url']}) · {p['source']}{mark}")
    return "\n".join(lines)


def run(claim: str):
    claim = (claim or "").strip()
    if not claim:
        yield [], "", ""
        return
    chat = [{"role": "user", "content": claim}]
    state: dict = {}
    yield chat, "_The agents are working… (on a laptop CPU this takes a few minutes)_", ""
    for node, update in stream_claim(claim):
        state.update({k: v for k, v in update.items() if k != "transcript"})
        for msg in update.get("transcript", []):
            label = AGENT_LABELS.get(msg["agent"], msg["agent"])
            chat.append({"role": "assistant", "content": f"**{label}**\n\n{msg['content']}"})
        yield chat, (_verdict_md(state) if "verdict" in state else "_…_"), _sources_md(state)


with gr.Blocks(title="Arabic Fact-Check Agents") as demo:
    gr.Markdown(
        "# 🕵️ Arabic Fact-Check Agents\n"
        "Five AI agents check a claim together: the **Planner** splits it up, the **Researcher** "
        "searches Arabic and English Wikipedia and the web, the **Skeptic** challenges the evidence, "
        "the **Judge** decides, and the **Explainer** answers in your language. "
        f"Everything runs locally on `{config.MODEL}` via Ollama.\n\n"
        "أدخل ادعاءً بالعربية أو بالإنجليزية وشاهد الوكلاء وهم يتحققون منه."
    )
    with gr.Row():
        claim_box = gr.Textbox(label="Claim / الادعاء", placeholder="مثال: برج خليفة يقع في أبوظبي",
                               scale=5, lines=2)
        check_btn = gr.Button("Check / تحقّق", variant="primary", scale=1)
    gr.Examples(EXAMPLES, inputs=claim_box)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Agent discussion", height=560)
        with gr.Column(scale=2):
            verdict = gr.Markdown(elem_id="verdict")
            sources = gr.Markdown(elem_id="sources")
    check_btn.click(run, inputs=claim_box, outputs=[chat, verdict, sources])
    claim_box.submit(run, inputs=claim_box, outputs=[chat, verdict, sources])


if __name__ == "__main__":
    demo.launch(css=CSS)
