"""Evaluate the agents against two single-model baselines on AraFacts.

Sample: text-only claims whose normalized label is TRUE or FALSE, balanced, fixed seed.
Systems:
  closed_book  one LLM call, no retrieval
  single_rag   retrieve with the claim, one Judge call
  agents       the full Planner/Researcher/Skeptic/Judge pipeline (Explainer off)

Results are appended to eval/results/<system>.jsonl, so an interrupted run resumes.

    python -m eval.run_eval --n 60 --systems closed_book,single_rag,agents
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from factcheck.baselines import closed_book, single_rag  # noqa: E402
from factcheck.graph import check_claim  # noqa: E402

DATA = ROOT / "data" / "AraFacts.csv"
SAMPLE = ROOT / "eval" / "sample_ids.csv"
RESULTS = ROOT / "eval" / "results"
GOLD = {"TRUE": "SUPPORTED", "FALSE": "REFUTED"}


def load_sample(n: int, seed: int) -> list[dict]:
    """Balanced sample of text claims. The chosen IDs are saved so runs are comparable."""
    csv.field_size_limit(10**8)
    with DATA.open(encoding="utf-8") as f:
        rows = {r["ClaimID"]: r for r in csv.DictReader(f)}
    if SAMPLE.exists():
        with SAMPLE.open(encoding="utf-8") as f:
            ids = [r["ClaimID"] for r in csv.DictReader(f)]
    else:
        pools = {label: sorted(cid for cid, r in rows.items()
                               if r["claim_type"] == "0" and r["normalized_label"].upper() == label
                               and r["claim"].strip())
                 for label in GOLD}
        rng = random.Random(seed)
        ids = []
        for label in GOLD:
            ids += rng.sample(pools[label], n // 2)
        rng.shuffle(ids)
        with SAMPLE.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ClaimID", "gold"])
            for cid in ids:
                w.writerow([cid, GOLD[rows[cid]["normalized_label"].upper()]])
    return [{"id": cid, "claim": rows[cid]["claim"].strip(),
             "gold": GOLD[rows[cid]["normalized_label"].upper()]} for cid in ids[:n]]


def run_agents(claim: str) -> dict:
    state = check_claim(claim, explain=False)
    return {
        "verdict": state.get("verdict", "NOT_ENOUGH_INFO"),
        "reason": state.get("reason", ""),
        "n_passages": len(state.get("passages", [])),
        "rounds": state.get("rounds", 0),
        "latency_s": state.get("latency_s"),
        "transcript": state.get("transcript", []),
    }


SYSTEMS = {"closed_book": closed_book, "single_rag": single_rag, "agents": run_agents}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="number of claims (balanced)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", default="closed_book,single_rag,agents")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    sample = load_sample(args.n, args.seed)

    for name in args.systems.split(","):
        fn = SYSTEMS[name]
        out_path = RESULTS / f"{name}.jsonl"
        done = set()
        if out_path.exists():
            done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines()}
        todo = [s for s in sample if s["id"] not in done]
        print(f"== {name}: {len(done)} done, {len(todo)} to go")
        start = time.time()
        for i, item in enumerate(todo, 1):
            result = fn(item["claim"])
            record = {**item, **result}
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ok = "correct" if result["verdict"] == item["gold"] else "wrong  "
            print(f"  [{i}/{len(todo)}] {ok} gold={item['gold']:<9} pred={result['verdict']:<15} "
                  f"{result.get('latency_s', 0):>6}s  ({(time.time() - start) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
