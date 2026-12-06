"""Summarise eval/results/*.jsonl into eval/RESULTS.md.

Metrics (gold labels are SUPPORTED or REFUTED):
  accuracy     NOT_ENOUGH_INFO counts as wrong
  coverage     share of claims that got a verdict other than NOT_ENOUGH_INFO
  answered acc accuracy on the claims that got a verdict
  macro F1     over SUPPORTED and REFUTED (NOT_ENOUGH_INFO counts as a miss)
"""

from __future__ import annotations

import json
import pathlib
import statistics

from sklearn.metrics import f1_score

ROOT = pathlib.Path(__file__).resolve().parent
ORDER = ["closed_book", "single_rag", "agents"]
NAMES = {"closed_book": "Single LLM, no retrieval", "single_rag": "Single LLM + retrieval",
         "agents": "Multi-agent (this project)"}


def summarise(path: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = [r["gold"] for r in rows]
    pred = [r["verdict"] for r in rows]
    answered = [(g, p) for g, p in zip(gold, pred) if p != "NOT_ENOUGH_INFO"]
    by_class = {}
    for label in ("SUPPORTED", "REFUTED"):
        sub = [(g, p) for g, p in zip(gold, pred) if g == label]
        by_class[label] = sum(g == p for g, p in sub) / len(sub) if sub else 0.0
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    return {
        "n": len(rows),
        "accuracy": sum(g == p for g, p in zip(gold, pred)) / len(rows),
        "coverage": len(answered) / len(rows),
        "answered_acc": (sum(g == p for g, p in answered) / len(answered)) if answered else 0.0,
        "macro_f1": f1_score(gold, pred, labels=["SUPPORTED", "REFUTED"], average="macro", zero_division=0),
        "true_recall": by_class["SUPPORTED"],
        "false_recall": by_class["REFUTED"],
        "median_latency": statistics.median(lat) if lat else 0.0,
    }


def main() -> None:
    results = {p.stem: summarise(p) for p in sorted((ROOT / "results").glob("*.jsonl"))}
    lines = [
        "| System | n | Accuracy | Macro F1 | Coverage | Acc. when answered | Recall TRUE | Recall FALSE | Median time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(results, key=lambda k: ORDER.index(k) if k in ORDER else 99):
        r = results[key]
        lines.append(
            f"| {NAMES.get(key, key)} | {r['n']} | {r['accuracy']:.2f} | {r['macro_f1']:.2f} | "
            f"{r['coverage']:.2f} | {r['answered_acc']:.2f} | {r['true_recall']:.2f} | "
            f"{r['false_recall']:.2f} | {r['median_latency']:.0f}s |"
        )
    table = "\n".join(lines)
    (ROOT / "RESULTS.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
