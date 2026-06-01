"""
RAG Evaluation Pipeline

Runs inference + evaluation for a grid of (model × temperature) combinations
and produces a side-by-side comparison table across all metrics.

Metrics computed per run:
  N-gram   : Exact Match, F1, BLEU-1/2/4, METEOR
  ROUGE    : ROUGE-1, ROUGE-2, ROUGE-L
  Semantic : BERTScore F1 (distilbert-base-uncased)
  Behaviour: Refusal rate, avg response length
  Latency  : mean, median, p95, p99

Usage:
    python scripts/pipeline.py --tier free --temps 0.0,0.3,0.7
    python scripts/pipeline.py --models gpt-4.1,claude-haiku-4.5 --temps 0.0
    python scripts/pipeline.py --tier regular --temps 0.0 --no-bert --no-meteor

Options:
    --models      Comma-separated model IDs  (mutually exclusive with --tier)
    --tier        free | regular | premium | all
    --temps       Comma-separated temperatures  (default: 0.0,0.3,0.7)
    --samples     Samples per run              (default: 50)
    --data        Path to local dataset JSON
    --no-bert     Skip BERTScore  (faster, saves ~30 s/run)
    --no-meteor   Skip METEOR     (faster, saves NLTK WordNet lookup)
    --out-dir     Output directory            (default: results/)
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from llm.github_models import FREE_MODELS, REGUALR_MODELS, PREMIUM_MODEL_CATALOG, MODEL_CATALOG
from scripts.run_msmarco import run_inference
from scripts.evaluate_results import evaluate_records

# Ordered list of (metric_key, display_label) for the comparison table
METRIC_COLS = [
    ("exact_match",        "EM"),
    ("f1_token_overlap",   "F1"),
    ("bleu1",              "BLEU-1"),
    ("bleu2",              "BLEU-2"),
    ("bleu4",              "BLEU-4"),
    ("meteor",             "METEOR"),
    ("rouge1",             "R-1"),
    ("rouge2",             "R-2"),
    ("rouge_l",            "R-L"),
    ("bertscore_f1",       "BERTScore"),
    ("refusal_rate",       "Refuse%"),
    ("avg_response_words", "AvgWords"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _models_for_tier(tier: str) -> list[str]:
    mapping = {
        "free":    FREE_MODELS,
        "regular": REGUALR_MODELS,
        "premium": PREMIUM_MODEL_CATALOG,
        "all":     MODEL_CATALOG,
    }
    return [m["id"] for m in mapping[tier]]


def _fmt(v) -> str:
    """Format a metric value for the comparison table."""
    if v != v:          # nan
        return "n/a"
    if isinstance(v, float):
        # raw word-count style values > 2.0 are not percentages
        if v > 2.0:
            return f"{v:.1f}"
        return f"{v:.1%}"
    return str(v)


def print_comparison_table(rows: list[dict]) -> None:
    """Print a side-by-side table sorted by F1 descending."""
    if not rows:
        return

    rows = sorted(rows, key=lambda r: r.get("metrics", {}).get("f1_token_overlap", 0), reverse=True)

    model_w  = 26
    temp_w   = 5
    col_w    = 10

    header = f"  {'Model':<{model_w}} {'Temp':>{temp_w}}"
    for _, label in METRIC_COLS:
        header += f"  {label:>{col_w}}"
    sep = "  " + "-" * (len(header) - 2)

    print()
    print(sep)
    print(header)
    print(sep)
    for row in rows:
        model = row.get("model", "?")[:model_w]
        temp  = f"{row.get('temperature', 0):.1f}"
        line  = f"  {model:<{model_w}} {temp:>{temp_w}}"
        m = row.get("metrics", {})
        for key, _ in METRIC_COLS:
            v = m.get(key, float("nan"))
            line += f"  {_fmt(v):>{col_w}}"
        print(line)
    print(sep)
    print()


def save_csv(rows: list[dict], path: Path) -> None:
    lat_keys   = ["mean_s", "median_s", "p95_s", "p99_s"]
    fieldnames = (
        ["model", "temperature", "n_evaluated", "n_skipped"]
        + [f"lat_{k}" for k in lat_keys]
        + [k for k, _ in METRIC_COLS]
    )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            m = row.get("metrics", {})
            l = row.get("latency", {})
            writer.writerow({
                "model":       row.get("model", ""),
                "temperature": row.get("temperature", ""),
                "n_evaluated": row.get("n_evaluated", ""),
                "n_skipped":   row.get("n_skipped", ""),
                **{f"lat_{k}": l.get(k, "") for k in lat_keys},
                **{k: m.get(k, "") for k, _ in METRIC_COLS},
            })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    default_data = Path(__file__).parent.parent / "data" / "ms_marco_validation.json"
    #/Users/venkat/Documents/Desktop/work/resumes/code/rag_application/data/ms_marco_validation.json

    parser = argparse.ArgumentParser(
        description="RAG Evaluation Pipeline — inference + metrics for model × temperature grid",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--models", help="Comma-separated model IDs (e.g. gpt-4.1,claude-haiku-4.5)")
    grp.add_argument("--tier",   choices=["free", "regular", "premium", "all"],
                     help="Pre-defined model tier")
    parser.add_argument("--temps",     default="0.0,0.3,0.7",
                        help="Comma-separated temperatures (default: 0.0,0.3,0.7)")
    parser.add_argument("--samples",   type=int, default=50,
                        help="Samples per run (default: 50)")
    parser.add_argument("--data",      default=str(default_data),
                        help="Path to local dataset JSON from download_dataset.py")
    parser.add_argument("--no-bert",   action="store_true",
                        help="Skip BERTScore — ~30 s faster per run")
    parser.add_argument("--no-meteor", action="store_true",
                        help="Skip METEOR score")
    parser.add_argument("--out-dir",   default="results",
                        help="Directory for output files (default: results/)")
    args = parser.parse_args()

    models       = args.models.split(",") if args.models else _models_for_tier(args.tier)
    temperatures = [float(t.strip()) for t in args.temps.split(",")]
    data_path    = Path(args.data)
    out_dir      = Path(args.out_dir)
    run_bert     = not args.no_bert
    run_meteor   = not args.no_meteor

    if not data_path.exists():
        print(
            f"Dataset not found: {data_path}\n"
            "Run first: python scripts/download_dataset.py",
            file=sys.stderr,
        )
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_id      = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_cells = len(models) * len(temperatures)

    print(f"\n{'='*64}")
    print(f"  RAG Evaluation Pipeline — run {run_id}")
    print(f"  Models      : {', '.join(models)}")
    print(f"  Temperatures: {temperatures}")
    print(f"  Samples/run : {args.samples}")
    print(f"  BERTScore   : {'enabled' if run_bert else 'disabled (--no-bert)'}")
    print(f"  METEOR      : {'enabled' if run_meteor else 'disabled (--no-meteor)'}")
    print(f"  Total runs  : {total_cells}")
    print(f"  Output dir  : {out_dir}/")
    print(f"{'='*64}\n")

    summary_rows: list[dict] = []

    for model in models:
        for temp in temperatures:
            cell_label = f"{model}  temp={temp:.1f}"
            print(f"\n{'─'*64}")
            print(f"  [RUN] {cell_label}")
            print(f"{'─'*64}")

            # ── Inference ────────────────────────────────────────────────
            t_start = time.time()
            records  = run_inference(data_path, args.samples, model, temp)

            safe_model = model.replace("/", "_").replace(".", "-")
            raw_file   = out_dir / f"run_{run_id}_{safe_model}_t{temp:.1f}.json"
            raw_file.write_text(json.dumps(records, indent=2))
            n_ok  = sum(1 for r in records if r.get("response"))
            n_err = len(records) - n_ok
            print(f"  Inference done — {n_ok} ok, {n_err} errors  →  {raw_file.name}")

            # ── Evaluation ───────────────────────────────────────────────
            print(f"  Evaluating metrics ...")
            if run_bert:
                print(f"  Computing BERTScore ...")

            eval_result = evaluate_records(records, run_bert=run_bert, run_meteor=run_meteor)
            eval_result["file"]        = str(raw_file)
            eval_result["model"]       = model
            eval_result["temperature"] = temp

            eval_file = raw_file.with_suffix(".eval.json")
            eval_file.write_text(json.dumps(eval_result, indent=2))

            m = eval_result["metrics"]
            elapsed = round(time.time() - t_start, 1)
            print(
                f"  EM={m['exact_match']:.1%}  "
                f"F1={m['f1_token_overlap']:.1%}  "
                f"ROUGE-L={m['rouge_l']:.1%}  "
                f"BERTScore={m['bertscore_f1']:.1%}  "
                f"Refuse={m['refusal_rate']:.1%}  "
                f"[{elapsed}s total]"
            )
            print(f"  Eval saved  →  {eval_file.name}")

            summary_rows.append(eval_result)

    # ── Comparison Table ─────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  PIPELINE SUMMARY  —  {total_cells} runs  ({run_id})")
    print(f"  Sorted by F1 descending")
    print_comparison_table(summary_rows)

    # ── Save summary files ───────────────────────────────────────────────
    summary_json = out_dir / f"pipeline_{run_id}_summary.json"
    summary_csv  = out_dir / f"pipeline_{run_id}_summary.csv"

    # Strip per_sample from summary JSON to keep it small
    lean_rows = [
        {k: v for k, v in row.items() if k != "per_sample"}
        for row in summary_rows
    ]
    summary_json.write_text(json.dumps(lean_rows, indent=2))
    save_csv(summary_rows, summary_csv)

    print(f"  Summary JSON  →  {summary_json}")
    print(f"  Summary CSV   →  {summary_csv}")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
