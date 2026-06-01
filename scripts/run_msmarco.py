"""
RAG inference runner — SQuAD v2 Q&A benchmark.

Uses the SQuAD v2 validation split (Parquet-native, no trust_remote_code).
Each sample provides a Wikipedia passage as RAG context and a question with a
ground-truth answer string, making it ideal for F1/BERTScore/RAGAS evaluation.

Reads from a local JSON file produced by scripts/download_dataset.py.
No internet connection or HuggingFace download needed after the first setup.

Usage:
    # First time only:
    python scripts/download_dataset.py

    # Every run:
    python scripts/run_msmarco.py [--data PATH] [--samples N] [--model MODEL_ID] [--temperature T]

Options:
    --data        Path to local dataset JSON (default: data/ms_marco_validation.json)
    --samples     Number of queries to run (default: 50)
    --model       Model ID to use (default: gpt-4.1)
    --temperature Sampling temperature (default: 0.0 for deterministic eval)
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv(Path(__file__).parent.parent / ".env")

from llm.github_models import run_prompt

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question using ONLY the provided passages. "
    "Be concise. "
    "If the passages contain relevant information but not an exact answer, summarize what they do say. "
    "Only say 'no information available' if the passages are completely unrelated to the question."
)


def build_context_prompt(query: str, passages: list[str]) -> str:
    context = "\n\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(passages))
    return f"Passages:\n{context}\n\nQuestion: {query}\n\nAnswer:"


def run_inference(
    data_path: Path,
    samples: int,
    model: str,
    temperature: float,
) -> list[dict]:
    """Run RAG inference and return records list (does NOT save to file).

    Importable by pipeline.py so it can be called programmatically.
    """
    all_records = json.loads(data_path.read_text())
    answerable  = [r for r in all_records if r["answers"]]
    ds          = answerable[:samples]
    print(f"Loaded {len(ds)} samples from {data_path}\n")

    results = []
    ok_count = 0
    err_count = 0
    pbar = tqdm(ds, desc=f"{model} t={temperature}", unit="q", dynamic_ncols=True)
    for i, sample in enumerate(pbar):
        query            = sample["question"]
        context          = sample["context"]
        answer_texts     = sample["answers"]
        context_passages = [context]
        prompt           = build_context_prompt(query, context_passages)

        #print(f"[{i+1}/{len(ds)}] {query[:80]}...")
        try:
            t0 = time.time()
            response = run_prompt(
                prompt,
                model=model,
                system=SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=128,
            )
            elapsed = round(time.time() - t0, 2)
            ok_count += 1
            results.append({
                "query_id":         i,
                "query":            query,
                "model":            model,
                "temperature":      temperature,
                "context_passages": context_passages,
                "response":         response,
                "ground_truth":     answer_texts,
                "latency_s":        elapsed,
                "error":            None,
            })
            pbar.set_postfix({"lat_s": elapsed, "ok": ok_count, "err": err_count})
        except Exception as e:
            err_count += 1
            pbar.write(f"  ERR -> {e}")
            results.append({
                "query_id":         i,
                "query":            query,
                "model":            model,
                "temperature":      temperature,
                "context_passages": context_passages,
                "response":         None,
                "ground_truth":     answer_texts,
                "latency_s":        None,
                "error":            str(e),
            })
            pbar.set_postfix({"ok": ok_count, "err": err_count})
    return results


def main():
    default_data = Path(__file__).parent.parent / "data" / "ms_marco_validation.json"

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(default_data),
                        help="Path to local dataset JSON from download_dataset.py "
                             "(e.g. data/ms_marco_validation.json)")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Dataset not found at: {data_path}")
        print("Run first: python scripts/download_dataset.py")
        sys.exit(1)

    results = run_inference(data_path, args.samples, args.model, args.temperature)

    fn = f"squad_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    Path(fn).write_text(json.dumps(results, indent=2))
    success = sum(1 for r in results if r["response"])
    print(f"\nSaved {len(results)} results ({success} ok, {len(results)-success} errors) -> {fn}")


if __name__ == "__main__":
    main()
