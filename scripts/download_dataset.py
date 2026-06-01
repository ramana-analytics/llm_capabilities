"""
One-time dataset downloader.

Downloads a QA dataset from HuggingFace and saves it as a local JSON file.
Run this once; run_msmarco.py reads from the local file on every subsequent run.

Supported datasets (all Parquet-native, no trust_remote_code):
  squad_v2   — SQuAD v2 (Wikipedia Q&A, ~11K validation rows)
  trivia_qa  — TriviaQA rc (web-search style queries + evidence passages, ~11K val rows)
  ms_marco   — MS MARCO v2.1 (1M Bing queries, HF Parquet, ~101K validation rows)

All datasets are normalized to the same flat schema:
  {id, question, context, answers, title}

Usage:
    python scripts/download_dataset.py [--dataset squad_v2|trivia_qa|ms_marco] [--split validation|train] [--max N]

Options:
    --dataset  Which dataset to download (default: squad_v2)
    --split    Which split to download (default: validation)
    --max      Cap the number of records saved (default: all)
    --out      Output path (default: data/<dataset>_<split>[_N].json)
"""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")


def download_squad(split: str, max_rows: int | None, hf_token: str | None) -> list[dict]:
    from datasets import load_dataset
    split_expr = split if max_rows is None else f"{split}[:{max_rows}]"
    print(f"Downloading SQuAD v2 — {split_expr} ...")
    ds = load_dataset("rajpurkar/squad_v2", split=split_expr, token=hf_token)
    records = []
    for row in ds:
        if not row["answers"]["text"]:   # skip unanswerable
            continue
        records.append({
            "id":       row["id"],
            "question": row["question"],
            "context":  row["context"],
            "answers":  row["answers"]["text"],
            "title":    row["title"],
        })
    return records


def download_msmarco(split: str, max_rows: int | None, hf_token: str | None) -> list[dict]:
    from datasets import load_dataset
    # HF hosts microsoft/ms_marco as Parquet — v2.1 has ~101K validation rows
    # Schema: query, query_id, query_type, answers, wellFormedAnswers, passages
    split_expr = split if max_rows is None else f"{split}[:{max_rows}]"
    print(f"Downloading MS MARCO v2.1 from HuggingFace — {split_expr} ...")
    ds = load_dataset("microsoft/ms_marco", "v2.1", split=split_expr, token=hf_token)
    records = []
    for row in ds:
        # Prefer wellFormedAnswers; fall back to answers; skip unanswerable
        ans = [a for a in (row.get("wellFormedAnswers") or []) if a and a != "No Answer Present."]
        if not ans:
            ans = [a for a in (row.get("answers") or []) if a and a != "No Answer Present."]
        if not ans:
            continue
        # Build context from selected passage(s), fallback to first 3 passages
        passages   = row["passages"]
        texts      = passages["passage_text"]
        is_sel     = passages["is_selected"]
        selected   = [t for t, s in zip(texts, is_sel) if s == 1]
        context    = "\n\n".join(selected) if selected else "\n\n".join(texts[:3])
        if not context:
            continue
        records.append({
            "id":       str(row["query_id"]),
            "question": row["query"],
            "context":  context,
            "answers":  ans,
            "title":    "",
        })
    return records


def download_triviaqa(split: str, max_rows: int | None, hf_token: str | None) -> list[dict]:
    from datasets import load_dataset
    # rc config has Wikipedia + web evidence passages alongside answers
    split_expr = split if max_rows is None else f"{split}[:{max_rows}]"
    print(f"Downloading TriviaQA rc — {split_expr} ...")
    ds = load_dataset("trivia_qa", "rc", split=split_expr, token=hf_token,
                      trust_remote_code=False)
    records = []
    for row in ds:
        # Prefer Wikipedia context; fall back to web search context
        wiki_contexts = [
            s["content"] for s in row.get("entity_pages", {}).get("wiki_context", [])
            if s.get("content")
        ]
        web_results = row.get("search_results", {}).get("search_context", [])
        context = wiki_contexts[0] if wiki_contexts else (web_results[0] if web_results else "")
        if not context:
            continue
        answers = row["answer"]["aliases"] or [row["answer"]["value"]]
        records.append({
            "id":       row["question_id"],
            "question": row["question"],
            "context":  context,
            "answers":  answers,
            "title":    row.get("entity_pages", {}).get("title", [""])[0] if wiki_contexts else "",
        })
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="squad_v2", choices=["squad_v2", "trivia_qa", "ms_marco"])
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--max", type=int, default=None,
                        help="Max records to save (default: all)")
    parser.add_argument("--out", default=None, help="Output JSON path")
    args = parser.parse_args()

    try:
        from datasets import load_dataset  # noqa: F401
    except ImportError:
        print("Run: pip install datasets")
        sys.exit(1)

    hf_token = os.environ.get("HF_TOKEN")

    if args.dataset == "squad_v2":
        records = download_squad(args.split, args.max, hf_token)
    elif args.dataset == "trivia_qa":
        records = download_triviaqa(args.split, args.max, hf_token)
    else:
        records = download_msmarco(args.split, args.max, hf_token)

    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    suffix   = f"_{args.max}" if args.max else ""
    out_path = Path(args.out) if args.out else out_dir / f"{args.dataset}_{args.split}{suffix}.json"

    out_path.write_text(json.dumps(records, indent=2))
    print(f"Saved {len(records)} records -> {out_path}")


if __name__ == "__main__":
    main()
