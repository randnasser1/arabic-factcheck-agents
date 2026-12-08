"""Gradio demo: watch the agents discuss a claim, live.

Run:  python app.py   (Ollama must be running with the model pulled)
"""

from __future__ import annotations

import json
import logging
import pathlib
import time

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
    "SUPPORTED": ("Supported", "صحيح"),
    "REFUTED": ("Refuted", "غير صحيح"),
    "NOT_ENOUGH_INFO": ("Not enough evidence", "لا تتوفر أدلة كافية"),
}

# Each paragraph takes its direction from its own first letter, so Arabic and
# English lines both read correctly in the same chat.
CSS = """
.message, .message p, .message li, #verdict, #sources { unicode-bidi: plaintext; text-align: start; }
#status { color: #1f3a68; font-weight: 600; }
#verdict { border-left: 4px solid #1f3a68; padding-left: 12px; }
"""

# Navy accent on a neutral grey base.
NAVY = gr.themes.Color(
    c50="#eef2f8", c100="#d5deec", c200="#aebfdb", c300="#7f97c2", c400="#5370a6",
    c500="#33528a", c600="#1f3a68", c700="#172d52", c800="#10213d", c900="#0b1730",
    c950="#070f20",
)
THEME = gr.themes.Base(
    primary_hue=NAVY, secondary_hue=NAVY, neutral_hue="stone",
    font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
).set(button_primary_background_fill="#1f3a68", button_primary_background_fill_hover="#172d52",
      button_primary_text_color="#ffffff")

NEXT_STEP = {
    "planner": "Researcher is searching for evidence",
    "researcher": "Skeptic is reviewing the evidence",
    "skeptic": "Next agent is working",
    "judge": "Explainer is writing the summary",
}


def _verdict_md(state: dict) -> str:
    en, ar = VERDICT_STYLE.get(state.get("verdict", ""), ("Pending", ""))
    md = f"### Verdict: {en}" + (f" / {ar}" if ar else "") + "\n"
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
        mark = " (cited by the Judge)" if i in cited else ""
        lines.append(f"{i}. [{p['title']}]({p['url']}) · {p['source']}{mark}")
    return "\n".join(lines)


def run(claim: str, fast: bool):
    claim = (claim or "").strip()
    if not claim:
        yield [], "", "", ""
        return
    chat = [{"role": "user", "content": claim}]
    state: dict = {}
    start = time.perf_counter()

    def status(text: str) -> str:
        return f"{text} ({time.perf_counter() - start:.0f} s elapsed)"

    yield chat, "_Awaiting verdict._", "", status("Planner is breaking down the claim")
    for node, update in stream_claim(claim, explain=not fast, max_rounds=1 if fast else config.MAX_RESEARCH_ROUNDS):
        state.update({k: v for k, v in update.items() if k != "transcript"})
        for msg in update.get("transcript", []):
            label = AGENT_LABELS.get(msg["agent"], msg["agent"])
            chat.append({"role": "assistant", "content": f"**{label}**\n\n{msg['content']}"})
        step = NEXT_STEP.get(node, "")
        if node == "skeptic":
            step = "Researcher is searching again" if state.get("pending_query") else "Judge is weighing the evidence"
        done = node == "explainer" or (node == "judge" and fast)
        yield (chat, (_verdict_md(state) if "verdict" in state else "_Awaiting verdict._"),
               _sources_md(state), status("Done" if done else step))


with gr.Blocks(title="Arabic Fact-Check Agents") as demo:
    gr.Markdown(
        "# Arabic Fact-Check Agents\n"
        "Multi-agent claim verification over Arabic and English sources. The **Planner** decomposes "
        "the claim, the **Researcher** retrieves evidence from Wikipedia and the web, the **Skeptic** "
        "challenges it, the **Judge** issues a cited verdict, and the **Explainer** summarises it in "
        f"the claim's language. Model: `{config.MODEL}` (local, via Ollama).\n\n"
        "أدخل ادعاءً بالعربية أو بالإنجليزية للتحقق منه."
    )
    with gr.Row():
        claim_box = gr.Textbox(label="Claim / الادعاء", placeholder="مثال: برج خليفة يقع في أبوظبي",
                               scale=5, lines=2)
        with gr.Column(scale=1, min_width=160):
            check_btn = gr.Button("Verify / تحقّق", variant="primary")
            fast_box = gr.Checkbox(label="Fast mode (1 research round, no explanation)", value=True)
    status_md = gr.Markdown(elem_id="status")
    gr.Examples(EXAMPLES, inputs=claim_box)
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(label="Agent discussion", height=560)
        with gr.Column(scale=2):
            verdict = gr.Markdown(elem_id="verdict")
            sources = gr.Markdown(elem_id="sources")
    outputs = [chat, verdict, sources, status_md]
    check_btn.click(run, inputs=[claim_box, fast_box], outputs=outputs)
    claim_box.submit(run, inputs=[claim_box, fast_box], outputs=outputs)


if __name__ == "__main__":
    demo.launch(css=CSS, theme=THEME)
