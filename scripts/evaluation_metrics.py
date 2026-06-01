"""
Comprehensive text-evaluation module for LLM/RAG QA.

Installation notes (optional extras can be heavy):

Core metrics:
    pip install nltk rouge-score bert-score

Additional learned/eval metrics:
    pip install bleurt
    pip install unbabel-comet
    pip install moverscore
    pip install unieval
    pip install qafacteval

If a metric dependency or model checkpoint is unavailable, this module returns
NaN for that metric instead of failing the entire evaluation run.
"""

from __future__ import annotations

import collections
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text for robust lexical matching."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Tokenize by whitespace after normalization."""
    return normalize_text(text).split()


def compute_overlap(tokens_a: list[str], tokens_b: list[str]) -> dict[str, float]:
    """Compute token-overlap precision/recall/F1 between two token lists."""
    if not tokens_a or not tokens_b:
        return {"common": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    common = collections.Counter(tokens_a) & collections.Counter(tokens_b)
    n_common = float(sum(common.values()))
    if n_common == 0:
        return {"common": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision = n_common / len(tokens_a)
    recall = n_common / len(tokens_b)
    f1 = 2 * precision * recall / (precision + recall)
    return {"common": n_common, "precision": precision, "recall": recall, "f1": f1}


@dataclass
class EvaluationMetrics:
    """Production-ready evaluator for QA/RAG text generation metrics.

    All public metric methods accept `(ground_truth, prediction)` as required.
    `ground_truth` can be a single string or a list/tuple of reference strings.
    """

    bleurt_checkpoint: str | None = None
    comet_model: str = "Unbabel/wmt22-comet-da"
    source_text: str = ""
    device: str | None = None

    _warned: set[str] = field(default_factory=set, init=False)
    _comet_model_obj: Any = field(default=None, init=False)
    _unieval_summarization_evaluator: Any = field(default=None, init=False)
    _unieval_qa_evaluator: Any = field(default=None, init=False)
    _qafacteval_model: Any = field(default=None, init=False)

    @staticmethod
    def _nan() -> float:
        return float("nan")

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            LOGGER.warning(message)

    @staticmethod
    def _to_references(ground_truth: str | list[str] | tuple[str, ...]) -> list[str]:
        if isinstance(ground_truth, (list, tuple)):
            refs = [str(x).strip() for x in ground_truth if str(x).strip()]
            return refs if refs else [""]
        s = str(ground_truth).strip()
        return [s]

    @staticmethod
    def _safe_prediction(prediction: str) -> str:
        return "" if prediction is None else str(prediction)

    @staticmethod
    def _best_reference(ground_truth: str | list[str] | tuple[str, ...]) -> str:
        refs = EvaluationMetrics._to_references(ground_truth)
        return refs[0] if refs else ""

    @staticmethod
    def _is_nan(v: float) -> bool:
        return isinstance(v, float) and math.isnan(v)

    def exact_match(self, ground_truth: str | list[str], prediction: str) -> float:
        """Exact Match (EM): normalized prediction equals any normalized reference."""
        pred = normalize_text(self._safe_prediction(prediction))
        refs = self._to_references(ground_truth)
        return float(any(normalize_text(r) == pred for r in refs))

    def f1_token_overlap(self, ground_truth: str | list[str], prediction: str) -> float:
        """Best token-overlap F1 across references."""
        pred_tokens = tokenize(self._safe_prediction(prediction))
        refs = self._to_references(ground_truth)
        best = 0.0
        for ref in refs:
            overlap = compute_overlap(pred_tokens, tokenize(ref))
            best = max(best, overlap["f1"])
        return best

    def bleu(self, ground_truth: str | list[str], prediction: str) -> dict[str, float]:
        """BLEU-1/2/4 with smoothing (best effort via NLTK)."""
        try:
            from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
        except Exception:
            self._warn_once("bleu_import", "BLEU unavailable: install nltk")
            nan = self._nan()
            return {"bleu1": nan, "bleu2": nan, "bleu4": nan}

        refs = [tokenize(r) for r in self._to_references(ground_truth)]
        pred = tokenize(self._safe_prediction(prediction))
        if not refs or not pred:
            return {"bleu1": 0.0, "bleu2": 0.0, "bleu4": 0.0}

        smooth = SmoothingFunction().method1
        return {
            "bleu1": sentence_bleu(refs, pred, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth),
            "bleu2": sentence_bleu(refs, pred, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smooth),
            "bleu4": sentence_bleu(refs, pred, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth),
        }

    def rouge(self, ground_truth: str | list[str], prediction: str) -> dict[str, float]:
        """ROUGE-1/2/L F1, best score across references."""
        try:
            from rouge_score import rouge_scorer
        except Exception:
            self._warn_once("rouge_import", "ROUGE unavailable: install rouge-score")
            nan = self._nan()
            return {"rouge1": nan, "rouge2": nan, "rougeL": nan}

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        pred = self._safe_prediction(prediction)
        refs = self._to_references(ground_truth)

        best_r1, best_r2, best_rl = 0.0, 0.0, 0.0
        for ref in refs:
            s = scorer.score(ref, pred)
            best_r1 = max(best_r1, s["rouge1"].fmeasure)
            best_r2 = max(best_r2, s["rouge2"].fmeasure)
            best_rl = max(best_rl, s["rougeL"].fmeasure)

        return {"rouge1": best_r1, "rouge2": best_r2, "rougeL": best_rl}

    def meteor(self, ground_truth: str | list[str], prediction: str) -> float:
        """METEOR score (best across references)."""
        try:
            import nltk
            from nltk.translate.meteor_score import meteor_score as nltk_meteor

            for corpus, path_name in (("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")):
                try:
                    nltk.data.find(path_name)
                except LookupError:
                    nltk.download(corpus, quiet=True)
        except Exception:
            self._warn_once("meteor_import", "METEOR unavailable: install nltk and WordNet corpora")
            return self._nan()

        pred_tokens = self._safe_prediction(prediction).split()
        refs = self._to_references(ground_truth)
        if not pred_tokens:
            return 0.0

        best = 0.0
        for ref in refs:
            ref_tokens = ref.split()
            best = max(best, nltk_meteor([ref_tokens], pred_tokens))
        return best

    def bertscore(self, ground_truth: str | list[str], prediction: str) -> float:
        """BERTScore F1 (best across references)."""
        try:
            import bert_score
        except Exception:
            self._warn_once("bertscore_import", "BERTScore unavailable: install bert-score")
            return self._nan()

        pred = self._safe_prediction(prediction)
        refs = self._to_references(ground_truth)
        if not pred:
            return 0.0

        try:
            preds = [pred] * len(refs)
            _, _, f1 = bert_score.score(preds, refs, lang="en", verbose=False)
            return float(max(f1.tolist()))
        except Exception as exc:
            self._warn_once("bertscore_runtime", f"BERTScore failed at runtime: {exc}")
            return self._nan()

    def bleurt(self, ground_truth: str | list[str], prediction: str) -> float:
        """BLEURT score (best across references), run in subprocess to isolate crashes."""
        _default_bleurt = os.path.expanduser("~/.cache/bleurt/BLEURT-20-D3")
        checkpoint = self.bleurt_checkpoint or os.getenv("BLEURT_CHECKPOINT") or (
            _default_bleurt if os.path.isdir(_default_bleurt) else None
        )
        if not checkpoint:
            self._warn_once(
                "bleurt_checkpoint",
                "BLEURT checkpoint not configured. Set BLEURT_CHECKPOINT or pass bleurt_checkpoint.",
            )
            return self._nan()

        refs = self._to_references(ground_truth)
        pred = self._safe_prediction(prediction)

        # Run in a subprocess so SIGABRT on macOS ARM doesn't kill the main process
        import json as _json
        import subprocess as _sp
        import sys as _sys
        script = (
            "import json, sys\n"
            "from bleurt import score as bs\n"
            f"ck = {_json.dumps(checkpoint)}\n"
            f"refs = {_json.dumps(refs)}\n"
            f"pred = {_json.dumps(pred)}\n"
            "scorer = bs.BleurtScorer(ck)\n"
            "scores = scorer.score(references=refs, candidates=[pred]*len(refs))\n"
            "print(json.dumps(float(max(scores))))\n"
        )
        try:
            result = _sp.run(
                [_sys.executable, "-c", script],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0 and result.stdout.strip():
                return float(_json.loads(result.stdout.strip()))
            self._warn_once("bleurt_runtime", f"BLEURT subprocess failed (rc={result.returncode}): {result.stderr[-200:]}")
            return self._nan()
        except Exception as exc:
            self._warn_once("bleurt_runtime", f"BLEURT subprocess error: {exc}")
            return self._nan()

    def _load_comet(self) -> Any | None:
        if self._comet_model_obj is not None:
            return self._comet_model_obj

        try:
            from comet import download_model, load_from_checkpoint

            model_ref = self.comet_model
            model_path = model_ref
            if not Path(model_ref).exists():
                model_path = download_model(model_ref)
            self._comet_model_obj = load_from_checkpoint(model_path)
            return self._comet_model_obj
        except Exception as exc:
            self._warn_once("comet_load", f"COMET unavailable or failed to load: {exc}")
            return None

    def comet(self, ground_truth: str | list[str], prediction: str) -> float:
        """COMET score (best across references).

        COMET expects src/mt/ref triples. Here we use `source_text` if available,
        otherwise an empty source string.
        """
        model = self._load_comet()
        if model is None:
            return self._nan()

        refs = self._to_references(ground_truth)
        pred = self._safe_prediction(prediction)
        src = self.source_text or ""

        data = [{"src": src, "mt": pred, "ref": ref} for ref in refs]
        try:
            output = model.predict(data, batch_size=min(8, len(data)), gpus=0, num_workers=1, progress_bar=False)
            scores = getattr(output, "scores", output)
            if isinstance(scores, list) and scores:
                return float(max(scores))
            return self._nan()
        except Exception as exc:
            self._warn_once("comet_runtime", f"COMET runtime failure: {exc}")
            return self._nan()

    def moverscore(self, ground_truth: str | list[str], prediction: str) -> float:
        """MoverScore (best across references)."""
        try:
            from moverscore_v2 import get_idf_dict, word_mover_score
        except Exception:
            self._warn_once("moverscore_import", "MoverScore unavailable: install moverscore")
            return self._nan()

        refs = self._to_references(ground_truth)
        pred = self._safe_prediction(prediction)
        if not pred:
            return 0.0

        try:
            idf_hyp = get_idf_dict([pred])
            idf_ref = get_idf_dict(refs)
            scores = word_mover_score(
                refs,
                [pred] * len(refs),
                idf_ref,
                idf_hyp,
                stop_words=[],
                n_gram=1,
                remove_subwords=True,
            )
            return float(max(scores)) if scores else self._nan()
        except Exception as exc:
            self._warn_once("moverscore_runtime", f"MoverScore runtime failure: {exc}")
            return self._nan()

    def _load_unieval_summarization(self) -> Any | None:
        if self._unieval_summarization_evaluator is not None:
            return self._unieval_summarization_evaluator

        try:
            from unieval.metric.evaluator import get_evaluator

            self._unieval_summarization_evaluator = get_evaluator("summarization")
            return self._unieval_summarization_evaluator
        except Exception as exc:
            self._warn_once("unieval_sum_load", f"UniEval summarization evaluator unavailable: {exc}")
            return None

    def _load_unieval_qa(self) -> Any | None:
        if self._unieval_qa_evaluator is not None:
            return self._unieval_qa_evaluator

        try:
            from unieval.metric.evaluator import get_evaluator

            # UniEval's closest task to QA-style faithfulness in open-source release.
            self._unieval_qa_evaluator = get_evaluator("fact")
            return self._unieval_qa_evaluator
        except Exception as exc:
            self._warn_once("unieval_qa_load", f"UniEval QA/fact evaluator unavailable: {exc}")
            return None

    def _unieval_pack(self, prediction: str, reference: str) -> list[dict[str, str]] | None:
        try:
            from unieval.utils import convert_to_json

            return convert_to_json(
                output_list=[prediction],
                src_list=[self.source_text or ""],
                ref_list=[reference],
            )
        except Exception as exc:
            self._warn_once("unieval_pack", f"UniEval JSON conversion failed: {exc}")
            return None

    @staticmethod
    def _extract_unieval_scalar(result: Any) -> float:
        if isinstance(result, list) and result and isinstance(result[0], dict):
            d = result[0]
            if "overall" in d and isinstance(d["overall"], (float, int)):
                return float(d["overall"])
            nums = [float(v) for v in d.values() if isinstance(v, (int, float))]
            if nums:
                return float(sum(nums) / len(nums))
        return float("nan")

    def unieval(self, ground_truth: str | list[str], prediction: str) -> dict[str, float]:
        """UniEval scores for summarization and QA-style factual evaluation."""
        ref = self._best_reference(ground_truth)
        pred = self._safe_prediction(prediction)

        packed = self._unieval_pack(pred, ref)
        if packed is None:
            nan = self._nan()
            return {"unieval_summarization": nan, "unieval_qa": nan}

        sum_eval = self._load_unieval_summarization()
        qa_eval = self._load_unieval_qa()

        sum_score = self._nan()
        qa_score = self._nan()

        if sum_eval is not None:
            try:
                sum_score = self._extract_unieval_scalar(sum_eval.evaluate(packed, print_result=False))
            except Exception as exc:
                self._warn_once("unieval_sum_runtime", f"UniEval summarization runtime failure: {exc}")

        if qa_eval is not None:
            try:
                qa_score = self._extract_unieval_scalar(qa_eval.evaluate(packed, print_result=False))
            except Exception as exc:
                self._warn_once("unieval_qa_runtime", f"UniEval QA runtime failure: {exc}")

        return {"unieval_summarization": sum_score, "unieval_qa": qa_score}

    def _load_qafacteval(self) -> Any | None:
        if self._qafacteval_model is not None:
            return self._qafacteval_model

        try:
            from qafacteval import QAFactEval

            self._qafacteval_model = QAFactEval()
            return self._qafacteval_model
        except Exception as exc:
            self._warn_once("qafacteval_load", f"QAFactEval unavailable or failed to load: {exc}")
            return None

    def qafacteval(self, ground_truth: str | list[str], prediction: str) -> float:
        """QAFactEval factual-consistency score.

        API shapes vary by release; this method supports common interfaces and
        returns NaN when no compatible interface is found.
        """
        model = self._load_qafacteval()
        if model is None:
            return self._nan()

        source = self.source_text or self._best_reference(ground_truth)
        pred = self._safe_prediction(prediction)
        ref = self._best_reference(ground_truth)

        try:
            if hasattr(model, "score_batch_qafacteval"):
                out = model.score_batch_qafacteval([source], [pred], [ref])
            elif hasattr(model, "score_batch"):
                out = model.score_batch([source], [pred], [ref])
            elif hasattr(model, "score"):
                out = model.score(source, pred, ref)
            else:
                self._warn_once("qafacteval_api", "QAFactEval loaded but no known scoring method found")
                return self._nan()

            if isinstance(out, dict):
                for key in ("score", "f1", "qa_f1", "qafacteval"):
                    if key in out and isinstance(out[key], (float, int)):
                        return float(out[key])
                return self._nan()

            if isinstance(out, list) and out:
                first = out[0]
                if isinstance(first, (float, int)):
                    return float(first)
                if isinstance(first, dict):
                    for key in ("score", "f1", "qa_f1", "qafacteval"):
                        if key in first and isinstance(first[key], (float, int)):
                            return float(first[key])

            if isinstance(out, (float, int)):
                return float(out)

            return self._nan()
        except Exception as exc:
            self._warn_once("qafacteval_runtime", f"QAFactEval runtime failure: {exc}")
            return self._nan()

    def refusal_rate(self, ground_truth: str | list[str], prediction: str) -> float:
        """Per-sample refusal indicator as a rate in [0,1]."""
        _ = ground_truth
        text = self._safe_prediction(prediction).lower()
        if not text.strip():
            return 1.0

        patterns = [
            "no information available",
            "no information",
            "cannot answer",
            "i don't know",
            "i do not know",
            "not enough information",
            "cannot be determined",
            "not provided",
            "not mentioned",
            "insufficient context",
        ]
        return float(any(p in text for p in patterns))

    def average_word_count(self, ground_truth: str | list[str], prediction: str) -> float:
        """Per-sample word count (averaging happens across samples externally)."""
        _ = ground_truth
        return float(len(self._safe_prediction(prediction).split()))

    def run_all_metrics(self, ground_truth: str | list[str], prediction: str) -> dict[str, float]:
        """Run all requested metrics and return a flat score dictionary."""
        bleu_scores = self.bleu(ground_truth, prediction)
        rouge_scores = self.rouge(ground_truth, prediction)
        unieval_scores = self.unieval(ground_truth, prediction)

        return {
            "exact_match": self.exact_match(ground_truth, prediction),
            "f1_token_overlap": self.f1_token_overlap(ground_truth, prediction),
            "bleu1": bleu_scores["bleu1"],
            "bleu2": bleu_scores["bleu2"],
            "bleu4": bleu_scores["bleu4"],
            "rouge1": rouge_scores["rouge1"],
            "rouge2": rouge_scores["rouge2"],
            "rouge_l": rouge_scores["rougeL"],
            "meteor": self.meteor(ground_truth, prediction),
            "bertscore": self.bertscore(ground_truth, prediction),
            "bleurt": self.bleurt(ground_truth, prediction),
            "comet": self.comet(ground_truth, prediction),
            "moverscore": self.moverscore(ground_truth, prediction),
            "unieval_summarization": unieval_scores["unieval_summarization"],
            "unieval_qa": unieval_scores["unieval_qa"],
            "qafacteval": self.qafacteval(ground_truth, prediction),
            "refusal_rate": self.refusal_rate(ground_truth, prediction),
            "average_word_count": self.average_word_count(ground_truth, prediction),
        }


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Demo input
    gt = [
        "Paris is the capital and most populous city of France.",
        "The capital of France is Paris.",
    ]
    pred = "Paris is the capital city of France."

    evaluator = EvaluationMetrics(
        bleurt_checkpoint=os.getenv("BLEURT_CHECKPOINT"),
        comet_model=os.getenv("COMET_MODEL", "Unbabel/wmt22-comet-da"),
        source_text="What is the capital of France?",
    )

    print("Running all metrics on demo sample...\n")
    results = evaluator.run_all_metrics(gt, pred)
    print(json.dumps(results, indent=2, sort_keys=True))
