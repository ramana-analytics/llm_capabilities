"""
Hyperparameter experiment runner.

Runs a prompt across a grid of temperature × top_p for selected models,
saves all responses (and errors) to a timestamped JSON file.

Usage:
    python scripts/run_experiments.py [--tier free|regular|premium|all] [--runs N]

Options:
    --tier    Which model tier to test (default: free)
    --runs    How many times to call each (model, temp, top_p) combo (default: 1)
              Set >1 to measure output variance at the same settings.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm.github_models import list_models, run_prompt

PROMPT = "What is retrieval-augmented generation in 3 sentences?"
SYSTEM = "You are a helpful assistant."

TEMPERATURES = [0.0, 0.3, 0.7, 1.0, 1.5]
TOP_PS = [1.0, 0.95, 0.9, 0.8]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="free", choices=["free", "regular", "premium", "all"])
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    tier = None if args.tier == "all" else args.tier
    models = list_models(tier=tier)
    print(f"Models ({args.tier}): {[m['id'] for m in models]}")
    print(f"Grid: {len(TEMPERATURES)} temps × {len(TOP_PS)} top_p × {args.runs} run(s) = "
          f"{len(models) * len(TEMPERATURES) * len(TOP_PS) * args.runs} total calls\n")

    results = []
    total = len(models) * len(TEMPERATURES) * len(TOP_PS) * args.runs
    done = 0

    for model in models:
        for temp in TEMPERATURES:
            for top_p in TOP_PS:
                for run_idx in range(args.runs):
                    done += 1
                    label = f"[{done}/{total}] {model['id']} T={temp} p={top_p} run={run_idx+1}"
                    try:
                        t0 = time.time()
                        response = run_prompt(
                            PROMPT,
                            model=model["id"],
                            system=SYSTEM,
                            temperature=temp,
                            top_p=top_p,
                            max_tokens=256,
                        )
                        elapsed = round(time.time() - t0, 2)
                        print(f"  OK  {label}  ({elapsed}s)")
                        results.append({
                            "model": model["id"],
                            "temperature": temp,
                            "top_p": top_p,
                            "run": run_idx + 1,
                            "response": response,
                            "latency_s": elapsed,
                        })
                    except Exception as e:
                        print(f"  ERR {label} -> {e}")
                        results.append({
                            "model": model["id"],
                            "temperature": temp,
                            "top_p": top_p,
                            "run": run_idx + 1,
                            "error": str(e),
                        })

    fn = f"experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    Path(fn).write_text(json.dumps(results, indent=2))
    success = sum(1 for r in results if "response" in r)
    print(f"\nSaved {len(results)} results ({success} ok, {len(results)-success} errors) → {fn}")


if __name__ == "__main__":
    main()
