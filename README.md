# Arabic Fact-Check Agents

A multi-agent system for verifying Arabic and English claims against retrieved evidence, built with LangGraph and a locally hosted LLM. Five specialised agents plan, research, challenge, judge and explain each claim, and every step of their exchange is shown to the user. The system is evaluated on real Arabic claims from AraFacts against two single-model baselines.

| Agent | Role |
|---|---|
| **Planner** | Splits the claim into checkable parts and writes Arabic and English search queries |
| **Researcher** | Searches Arabic Wikipedia, English Wikipedia and the web; reports which sources support or refute the claim, with quotes |
| **Skeptic** | Challenges the evidence (wrong entity, wrong date, contradictory sources) and can send the Researcher back with a new query |
| **Judge** | Decides SUPPORTED / REFUTED / NOT_ENOUGH_INFO from the sources only, and cites them |
| **Explainer** | Explains the verdict to an ordinary reader in the claim's language |

The system runs entirely locally on a laptop CPU, using [Qwen2.5-3B](https://ollama.com/library/qwen2.5) through Ollama. No external API keys are required.

**Demo video:** to be added.

## How it works

```mermaid
flowchart LR
  C([Claim]) --> P[Planner]
  P --> R[Researcher]
  R --> S[Skeptic]
  S -- "evidence missing<br/>(max 2 rounds)" --> R
  S -- enough --> J[Judge]
  J --> E[Explainer]
  E --> V([Verdict + sources])
  R <-.-> W[(Wikipedia ar/en<br/>+ web search)]
```

The pipeline is a [LangGraph](https://github.com/langchain-ai/langgraph) state graph (`factcheck/graph.py`). Each agent reads the shared state (claim, sources, findings, objections) and adds its message to a transcript, which the UI streams live.

### Design choices
- **No answer leakage.** AraFacts claims come from Arabic fact-checking sites (Misbar, Fatabyyano and others), so those sites and other fact-checkers are blocked from retrieval (`config.BLOCKED_DOMAINS`). The agents have to find primary evidence.
- **Built for a small model.** Short JSON outputs; a small evidence budget (5 passages of 400 characters); retries on invalid JSON; and checks that catch the model drifting into Chinese, which small Qwen models sometimes do on Arabic input.
- **The Judge may refuse.** NOT_ENOUGH_INFO is a valid answer. Abstaining is preferred over guessing.
- **Retrieval is cached** (`.cache/`), so runs are repeatable and the evaluation doesn't hit the network twice.

## Evaluation

**Question:** does splitting the work across agents beat a single model given the same retrieval?

**Data:** [AraFacts](https://gitlab.com/bigirqu/AraFacts) (Sheikh Ali et al., 2021), naturally occurring Arabic claims labelled by professional fact-checkers. I used a balanced sample of 60 text claims, 30 TRUE and 30 FALSE (seed 42, IDs in [`eval/sample_ids.csv`](eval/sample_ids.csv)).

**Systems compared** (same model, same retrieval tools):
1. **Single LLM, no retrieval:** one call, the model's own knowledge.
2. **Single LLM + retrieval:** search with the claim, then one Judge call.
3. **Multi-agent:** the full pipeline above (Explainer off).

| System | n | Accuracy | Macro F1 | Coverage | Acc. when answered | Recall TRUE | Recall FALSE | Median time |
|---|---|---|---|---|---|---|---|---|
| Single LLM, no retrieval | 60 | 0.02 | 0.03 | 0.03 | 0.50 | 0.03 | 0.00 | 15s |
| Single LLM + retrieval | 60 | 0.27 | 0.26 | 0.52 | 0.52 | 0.53 | 0.00 | 34s |
| Multi-agent (this project) | 60 | 0.17 | 0.25 | 0.28 | 0.59 | 0.23 | 0.10 | 222s |

NOT_ENOUGH_INFO counts as wrong in Accuracy and Macro F1. *Coverage* is the share of claims that got a TRUE or FALSE verdict. Per-claim outputs, including every agent transcript, are in [`eval/results/`](eval/results/).

### Analysis

How each system's verdicts split (predicted label counts; correct predictions in parentheses):

| System | SUPPORTED | REFUTED | NOT_ENOUGH_INFO |
|---|---|---|---|
| No retrieval | 2 (1 correct) | 0 | 58 |
| Single LLM + retrieval | 31 (16 correct) | 0 | 29 |
| Multi-agent | 14 (7 correct) | 3 (3 correct) | 43 |

- **On raw accuracy the multi-agent system loses** to the single-call baseline (0.17 vs 0.27). This is reported as observed.
- **The baseline's lead comes from a bias, not from checking.** It never said REFUTED. It called every claim it answered SUPPORTED, and half of those were false rumours. On a balanced set, that is a coin flip: 0.52 accuracy when answered.
- **The agents are the only system that refuted anything.** All three of their REFUTED verdicts were correct, and their accuracy when answering is the highest (0.59). The Skeptic's job is to look for contradicting evidence, and it shows here. It also makes the pipeline cautious: it abstained on 72% of claims.
- **The model alone knows almost nothing about these claims** (2 answers out of 60). AraFacts claims are local news rumours, which a 3B model hasn't memorised, so retrieval is the deciding factor.
- **Retrieval is the bottleneck.** Most AraFacts claims are debunked only on fact-checking sites, which are blocked here on purpose so the system can't copy the answer. Wikipedia and general web results rarely mention a specific viral rumour. That leaves NOT_ENOUGH_INFO as the honest answer for many claims.
- **Cost:** the agents take about 6.5 times as long per claim (median 222 s vs 34 s on a laptop CPU).

### Limitations

 Sixty claims is a small sample: one claim moves accuracy by 1.7 points, so the gaps between systems are indicative, not significant. One model (Qwen2.5-3B) was tested, with one run (temperature 0).

### Future work

 a larger model (7B+ on a GPU), a news-archive retriever with dated search, calibrating the Judge's abstention threshold, and a larger sample with confidence intervals.

## Run it

```bash
# 1. Install Ollama (https://ollama.com) and pull the model
ollama pull qwen2.5:3b

# 2. Python 3.11+
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 3. Demo UI at http://127.0.0.1:7860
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
