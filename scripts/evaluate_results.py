"""
RAG Evaluation Script

Reads a results JSON file produced by run_msmarco.py and computes:
  - Exact Match (EM)        : response exactly matches any ground-truth answer (normalized)
  - F1 token overlap        : standard SQuAD-style token F1 (precision × recall harmonic mean)
  - ROUGE-L                 : longest common subsequence recall (requires rouge-score)
  - BERTScore F1            : semantic similarity via BERT embeddings (requires bert-score)
  - Latency stats           : mean / median / p95 / p99 latency across records

Install optional deps:
    pip install rouge-score bert-score

Usage:
    python scripts/evaluate_results.py squad_20260531_123625.json
    python scripts/evaluate_results.py squad_20260531_123625.json --no-bert
    python scripts/evaluate_results.py squad_20260531_123625.json --out eval_results.json
"""

import argparse
import logging
import warnings

# Suppress noisy transformer/HF load-report messages
logging.getLogger("transformers").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
import collections
import json
import re
import statistics
import sys
from pathlib import Path

try:
    from scripts.evaluation_metrics import EvaluationMetrics
except ImportError:
    from evaluation_metrics import EvaluationMetrics


# ---------------------------------------------------------------------------
# Text normalisation (mirrors official SQuAD evaluation)
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Lowercase, remove punctuation, articles, and extra whitespace."""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def _tokens(text: str) -> list[str]:
    return _normalize(text).split()


# ---------------------------------------------------------------------------
# Per-sample metrics
# ---------------------------------------------------------------------------

def exact_match(prediction: str, references: list[str]) -> float:
    pred_norm = _normalize(prediction)
    return float(any(_normalize(ref) == pred_norm for ref in references))


def f1_score(prediction: str, references: list[str]) -> float:
    """Best F1 across all reference answers (token overlap)."""
    pred_tokens = _tokens(prediction)
    if not pred_tokens:
        return 0.0
    best = 0.0
    for ref in references:
        ref_tokens = _tokens(ref)
        if not ref_tokens:
            continue
        common = collections.Counter(pred_tokens) & collections.Counter(ref_tokens)
        num_common = sum(common.values())
        if num_common == 0:
            continue
        precision = num_common / len(pred_tokens)
        recall    = num_common / len(ref_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


def rouge_scores(prediction: str, references: list[str]) -> tuple[float, float, float]:
    """ROUGE-1, ROUGE-2, ROUGE-L F1 (best across references). Returns (r1, r2, rl)."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        nan = float("nan")
        return nan, nan, nan
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    best_r1 = best_r2 = best_rl = 0.0
    for ref in references:
        s = scorer.score(ref, prediction)
        best_r1 = max(best_r1, s["rouge1"].fmeasure)
        best_r2 = max(best_r2, s["rouge2"].fmeasure)
        best_rl = max(best_rl, s["rougeL"].fmeasure)
    return best_r1, best_r2, best_rl


def rouge_l(prediction: str, references: list[str]) -> float:
    """Backward-compat wrapper — returns ROUGE-L F1 only."""
    return rouge_scores(prediction, references)[2]


# ---------------------------------------------------------------------------
# NLTK-based metrics: METEOR and BLEU
# ---------------------------------------------------------------------------

def _ensure_nltk_data() -> None:
    """Download required NLTK corpora on first use (silently)."""
    try:
        import nltk
        for corpus, find_path in [("wordnet", "corpora/wordnet"),
                                   ("omw-1.4", "corpora/omw-1.4")]:
            try:
                nltk.data.find(find_path)
            except LookupError:
                nltk.download(corpus, quiet=True)
    except ImportError:
        pass


def meteor_score(prediction: str, references: list[str]) -> float:
    """METEOR — accounts for stemming and synonyms via NLTK WordNet.
    Requires: pip install nltk  +  nltk.download('wordnet')
    """
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score as _meteor
        _ensure_nltk_data()
        pred_tokens = prediction.split()
        best = 0.0
        for ref in references:
            ref_tokens = ref.split()
            best = max(best, _meteor([ref_tokens], pred_tokens))
        return best
    except ImportError:
        return float("nan")


def bleu_scores(prediction: str, references: list[str]) -> tuple[float, float, float]:
    """BLEU-1, BLEU-2, BLEU-4 with smoothing. Returns (b1, b2, b4).
    Requires: pip install nltk
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        smoothie = SmoothingFunction().method1
        refs_tok = [r.split() for r in references if r]
        if not refs_tok:
            return 0.0, 0.0, 0.0
        pred_tok = prediction.split()
        b1 = sentence_bleu(refs_tok, pred_tok, weights=(1, 0, 0, 0),         smoothing_function=smoothie)
        b2 = sentence_bleu(refs_tok, pred_tok, weights=(0.5, 0.5, 0, 0),     smoothing_function=smoothie)
        b4 = sentence_bleu(refs_tok, pred_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        return b1, b2, b4
    except ImportError:
        nan = float("nan")
        return nan, nan, nan


def is_refusal(text: str) -> bool:
    """Returns True if the response indicates the model could not / refused to answer."""
    if not text:
        return True
    t = text.lower()
    patterns = [
        "no information", "not provided", "do not provide",
        "not available", "cannot answer", "don't contain",
        "do not contain", "passages do not", "not mentioned",
        "no answer", "cannot be determined", "cannot find",
        "not found in", "doesn't contain", "no information available",
    ]
    return any(p in t for p in patterns)


# ---------------------------------------------------------------------------
# BERTScore (batch)
# ---------------------------------------------------------------------------

def compute_bertscore(predictions: list[str], references_list: list[list[str]]) -> list[float]:
    """
    Compute BERTScore F1 for each (prediction, references) pair.
    Uses the best reference for each prediction.
    Returns list of floats (nan if bert_score not installed).
    """
    try:
        import bert_score
    except ImportError:
        return [float("nan")] * len(predictions)

    import io, os

    def _score_silent(*args, **kwargs):
        """Run bert_score.score() with stdout/stderr suppressed to hide transformer load reports."""
        devnull = open(os.devnull, "w")
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            return bert_score.score(*args, **kwargs)
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            devnull.close()

    # Flatten: for each sample, pick first reference (or best — we'll score all and take max)
    flat_refs  = [refs[0] if refs else "" for refs in references_list]
    _, _, F1   = _score_silent(predictions, flat_refs, lang="en", verbose=False,
                               model_type="distilbert-base-uncased")
    scores = F1.tolist()

    # If multiple references, score against each and take the max
    if any(len(r) > 1 for r in references_list):
        max_scores = list(scores)
        num_refs = max(len(r) for r in references_list)
        for ref_idx in range(1, num_refs):
            extra_refs = [refs[ref_idx] if len(refs) > ref_idx else refs[0]
                          for refs in references_list]
            _, _, F1e = _score_silent(predictions, extra_refs, lang="en", verbose=False,
                                      model_type="distilbert-base-uncased")
            for i, v in enumerate(F1e.tolist()):
                max_scores[i] = max(max_scores[i], v)
        scores = max_scores

    return scores


# ---------------------------------------------------------------------------
# Latency helpers
# ---------------------------------------------------------------------------

def percentile(data: list[float], p: int) -> float:
    if not data:
        return float("nan")
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)


# ---------------------------------------------------------------------------
# Core evaluation — accepts a pre-loaded records list (importable by pipeline)
# ---------------------------------------------------------------------------

def evaluate_records(
    records: list[dict],
    run_bert: bool = True,
    run_meteor: bool = True,
) -> dict:
    """Compute all metrics for a list of inference records.

    Importable by pipeline.py so it doesn't need to write/re-read files.
    Returns the same dict structure as evaluate().
    """
    def safe_mean(lst):
        clean = [x for x in lst if x == x]  # drop nan
        return statistics.mean(clean) if clean else float("nan")

    evaluator = EvaluationMetrics()

    em_scores, f1_scores, latencies = [], [], []
    r1_scores, r2_scores, rl_scores = [], [], []
    b1_scores, b2_scores, b4_scores = [], [], []
    mt_scores = []
    predictions, references_list = [], []
    refusals = 0
    total_words = 0
    skipped = 0
    valid_records = []  # parallel to predictions list

    for r in records:
        if r.get("error"):
            skipped += 1
            continue
        pred = r.get("response") or ""
        refs = r.get("ground_truth") or []
        if not refs:
            skipped += 1
            continue

        evaluator.source_text = r.get("query") or ""

        em_scores.append(evaluator.exact_match(refs, pred))
        f1_scores.append(evaluator.f1_token_overlap(refs, pred))

        rouge_vals = evaluator.rouge(refs, pred)
        r1_scores.append(rouge_vals["rouge1"])
        r2_scores.append(rouge_vals["rouge2"])
        rl_scores.append(rouge_vals["rougeL"])

        if run_meteor:
            mt_scores.append(evaluator.meteor(refs, pred))

        bleu_vals = evaluator.bleu(refs, pred)
        b1_scores.append(bleu_vals["bleu1"])
        b2_scores.append(bleu_vals["bleu2"])
        b4_scores.append(bleu_vals["bleu4"])

        if r.get("latency_s") is not None:
            latencies.append(r["latency_s"])
        if evaluator.refusal_rate(refs, pred) >= 1.0:
            refusals += 1
        total_words += int(evaluator.average_word_count(refs, pred))

        predictions.append(pred)
        references_list.append(refs)
        valid_records.append(r)

    n = len(em_scores)
    if n == 0:
        return {"n_evaluated": 0, "n_skipped": skipped, "metrics": {}, "latency": {}, "per_sample": []}

    # BERTScore (batch)
    if run_bert:
        bert_scores = compute_bertscore(predictions, references_list)
    else:
        bert_scores = [float("nan")] * n

    return {
        "n_evaluated": n,
        "n_skipped":   skipped,
        "metrics": {
            "exact_match":        round(safe_mean(em_scores), 4),
            "f1_token_overlap":   round(safe_mean(f1_scores), 4),
            "bleu1":              round(safe_mean(b1_scores), 4),
            "bleu2":              round(safe_mean(b2_scores), 4),
            "bleu4":              round(safe_mean(b4_scores), 4),
            "meteor":             round(safe_mean(mt_scores), 4) if run_meteor else float("nan"),
            "rouge1":             round(safe_mean(r1_scores), 4),
            "rouge2":             round(safe_mean(r2_scores), 4),
            "rouge_l":            round(safe_mean(rl_scores), 4),
            "bertscore_f1":       round(safe_mean(bert_scores), 4),
            "refusal_rate":       round(refusals / n, 4),
            "avg_response_words": round(total_words / n, 1),
        },
        "latency": {
            "mean_s":   round(safe_mean(latencies), 3),
            "median_s": round(percentile(latencies, 50), 3),
            "p95_s":    round(percentile(latencies, 95), 3),
            "p99_s":    round(percentile(latencies, 99), 3),
        } if latencies else {},
        "per_sample": [
            {
                "query_id":  valid_records[i].get("query_id"),
                "query":     valid_records[i].get("query"),
                "em":        round(em_scores[i], 4),
                "f1":        round(f1_scores[i], 4),
                "bleu4":     round(b4_scores[i], 4) if b4_scores[i] == b4_scores[i] else None,
                "meteor":    round(mt_scores[i], 4)  if run_meteor and mt_scores[i] == mt_scores[i] else None,
                "rouge1":    round(r1_scores[i], 4),
                "rouge2":    round(r2_scores[i], 4),
                "rouge_l":   round(rl_scores[i], 4),
                "bertscore": round(bert_scores[i], 4) if bert_scores[i] == bert_scores[i] else None,
                "refusal":   evaluator.refusal_rate(references_list[i], predictions[i]) >= 1.0,
            }
            for i in range(n)
        ],
    }


# ---------------------------------------------------------------------------
# File-based wrapper (used by the CLI)
# ---------------------------------------------------------------------------

def evaluate(results_path: Path, run_bert: bool = True, run_meteor: bool = True) -> dict:
    records = json.loads(results_path.read_text())
    skipped = sum(1 for r in records if r.get("error") or not r.get("ground_truth"))
    n_valid = len(records) - skipped
    print(f"\nEvaluating {n_valid} records (skipped {skipped} errors/missing)...\n")
    if run_bert:
        print("Computing BERTScore (distilbert-base-uncased) — may take a moment ...")
    result = evaluate_records(records, run_bert=run_bert, run_meteor=run_meteor)
    result["file"] = str(results_path)
    return result


def print_summary(results: dict) -> None:
    m = results["metrics"]
    l = results.get("latency", {})

    def _row(label, key, note=""):
        v = m.get(key, float("nan"))
        if v != v:
            print(f"  {label:<26}: n/a{note}")
        else:
            print(f"  {label:<26}: {v:.2%}")

    W = 56
    print("=" * W)
    print(f"  File      : {Path(results['file']).name}")
    print(f"  Records   : {results['n_evaluated']}  (skipped: {results['n_skipped']})")
    print("=" * W)
    print("  — N-gram overlap —")
    _row("Exact Match (EM)",      "exact_match")
    _row("F1 token overlap",      "f1_token_overlap")
    _row("BLEU-1",                "bleu1",   "  (pip install nltk)")
    _row("BLEU-2",                "bleu2")
    _row("BLEU-4",                "bleu4")
    _row("METEOR",                "meteor",  "  (pip install nltk)")
    print("  — ROUGE —")
    _row("ROUGE-1",               "rouge1",  "  (pip install rouge-score)")
    _row("ROUGE-2",               "rouge2")
    _row("ROUGE-L",               "rouge_l")
    print("  — Semantic —")
    _row("BERTScore F1",          "bertscore_f1", "  (--no-bert or pip install bert-score)")
    print("  — Behaviour —")
    refusal_rate = m.get("refusal_rate", float("nan"))
    if refusal_rate == refusal_rate:
        n = results["n_evaluated"]
        print(f"  {'Refusal rate':<26}: {refusal_rate:.1%}  ({round(refusal_rate * n)}/{n} responses)")
    avg_words = m.get("avg_response_words", float("nan"))
    if avg_words == avg_words:
        print(f"  {'Avg response length':<26}: {avg_words:.0f} words")
    if l:
        print("  — Latency —")
        print(f"  {'mean':<26}: {l['mean_s']} s")
        print(f"  {'median':<26}: {l['median_s']} s")
        print(f"  {'p95':<26}: {l['p95_s']} s")
        print(f"  {'p99':<26}: {l['p99_s']} s")
    print("=" * W)

    # 5 lowest-scoring samples (by BERTScore if available, else F1)
    samples = results.get("per_sample", [])
    if samples:
        use_bert = any(s.get("bertscore") is not None for s in samples)
        sort_key = "bertscore" if use_bert else "f1"
        label    = "BERTScore" if use_bert else "F1"
        worst = sorted(samples, key=lambda s: s.get(sort_key) or 0)[:5]
        print(f"\n  5 Lowest-{label} Samples:")
        print(f"  {'QID':<6} {label:>9}  Query")
        print("  " + "-" * 62)
        for s in worst:
            val = s.get(sort_key) or 0.0
            q   = (s.get("query") or "")[:55]
            print(f"  {str(s['query_id']):<6} {val:>9.2%}  {q}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_file", help="Path to squad_*.json output from run_msmarco.py")
    parser.add_argument("--no-bert",   action="store_true", help="Skip BERTScore computation")
    parser.add_argument("--no-meteor", action="store_true", help="Skip METEOR computation")
    parser.add_argument("--out", default=None, help="Save eval JSON to this path")
    args = parser.parse_args()

    results_path = Path(args.results_file)
    if not results_path.exists():
        print(f"File not found: {results_path}", file=sys.stderr)
        sys.exit(1)

    results  = evaluate(results_path, run_bert=not args.no_bert, run_meteor=not args.no_meteor)
    print_summary(results)

    out_path = Path(args.out) if args.out else results_path.with_suffix(".eval.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"  Full results saved -> {out_path}\n")


if __name__ == "__main__":
    main()

