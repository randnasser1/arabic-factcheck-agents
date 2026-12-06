# 🕵️ Arabic Fact-Check Agents

Five LLM agents check a claim together, in Arabic or English, and you can watch them argue:

| Agent | Job |
|---|---|
| 🧭 **Planner** | Splits the claim into checkable parts and writes Arabic and English search queries |
| 🔎 **Researcher** | Searches Arabic Wikipedia, English Wikipedia and the web; reports which sources support or refute the claim, with quotes |
| 🤨 **Skeptic** | Challenges the evidence (wrong person? wrong date? contradictions?) and can send the Researcher back with a new query |
| ⚖️ **Judge** | Decides SUPPORTED / REFUTED / NOT_ENOUGH_INFO from the sources only, and cites them |
| 💬 **Explainer** | Explains the verdict to an ordinary reader in the claim's language |

Everything runs **locally and for free** on a laptop CPU, using [Qwen2.5-3B](https://ollama.com/library/qwen2.5) through Ollama. No API keys.

> **Demo video:** TODO

## How it works

```mermaid
flowchart LR
  C([Claim]) --> P[🧭 Planner]
  P --> R[🔎 Researcher]
  R --> S[🤨 Skeptic]
  S -- "evidence missing<br/>(max 2 rounds)" --> R
  S -- enough --> J[⚖️ Judge]
  J --> E[💬 Explainer]
  E --> V([Verdict + sources])
  R <-.-> W[(Wikipedia ar/en<br/>+ web search)]
```

The pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) state graph (`factcheck/graph.py`). Each agent reads the shared state (claim, sources, findings, objections) and adds its message to a transcript, which the UI streams live.

**Design choices**
- **No answer leakage.** AraFacts claims come from Arabic fact-checking sites (Misbar, Fatabyyano and others), so those sites and other fact-checkers are blocked from retrieval (`config.BLOCKED_DOMAINS`). The agents have to find primary evidence.
- **Built for a small model.** Short JSON outputs; a small evidence budget (5 passages of 400 characters); retries on invalid JSON; and checks that catch the model drifting into Chinese, which small Qwen models sometimes do on Arabic input.
- **The Judge may refuse.** NOT_ENOUGH_INFO is a valid answer. A fact-checker that guesses is worse than one that says it doesn't know.
- **Retrieval is cached** (`.cache/`), so runs are repeatable and the evaluation doesn't hit the network twice.

## Evaluation

**Question:** does splitting the work across agents beat a single model given the same retrieval?

**Data:** [AraFacts](https://gitlab.com/bigirqu/AraFacts) (Sheikh Ali et al., 2021), naturally occurring Arabic claims labelled by professional fact-checkers. I used a balanced sample of 60 text claims, 30 TRUE and 30 FALSE (seed 42, IDs in [`eval/sample_ids.csv`](eval/sample_ids.csv)).

**Systems compared** (same model, same retrieval tools):
1. **Single LLM, no retrieval:** one call, the model's own knowledge.
2. **Single LLM + retrieval:** search with the claim, then one Judge call.
3. **Multi-agent:** the full pipeline above (Explainer off).

RESULTS_TABLE

**What the numbers mean**

ANALYSIS

## Run it

```bash
# 1. Install Ollama (https://ollama.com) and pull the model
ollama pull qwen2.5:3b

# 2. Python 3.11+
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 3. Demo UI → http://127.0.0.1:7860
python app.py

# 4. Evaluation (downloads AraFacts first; the agent run takes hours on a CPU and can be resumed)
python scripts/download_arafacts.py
python -m eval.run_eval --n 60
python -m eval.report
```

You can switch to another model with `FACTCHECK_MODEL=qwen2.5:7b`, which is slower but better, and turn web search off with `FACTCHECK_WEB=0`.

## Project layout

```
factcheck/
  graph.py       agents + LangGraph wiring
  prompts.py     one prompt per agent
  retrieval.py   Wikipedia (ar/en) + web search, fact-checker blocklist, disk cache
  llm.py         Ollama wrapper: JSON mode, retries, language-drift guard
  baselines.py   single-LLM baselines
app.py           Gradio UI (streams the agents' conversation)
eval/            sampling, evaluation runner, metrics report
```

## Limitations

- A 3B model on a CPU is slow (a few minutes per claim) and its reasoning is shallow. The pipeline is model-agnostic, so a larger model is a one-line change.
- Wikipedia rarely covers viral rumours, and the free web search returns only snippets, so many real claims end as NOT_ENOUGH_INFO.
- AraFacts is mostly about false claims; TRUE claims are rarer and harder to confirm from snippets.
- The demo claims in `examples/` are well-known facts I wrote myself, for illustration only.

## Data and license

AraFacts is © its authors and licensed under CC BY-NC 4.0. It isn't redistributed here; `scripts/download_arafacts.py` fetches it. If you use it, cite:

```bibtex
@inproceedings{arafacts2021,
  title={AraFacts: The First Large Arabic Dataset of Naturally Occurring Claims},
  author={Sheikh Ali, Zien and Mansour, Watheq and Elsayed, Tamer and Al-Ali, Abdulaziz},
  booktitle={Proceedings of the Sixth Arabic Natural Language Processing Workshop},
  year={2021}
}
```

Code: MIT License. Author: Rand Mansour.
