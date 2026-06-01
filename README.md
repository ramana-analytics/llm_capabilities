# RAG Evaluation Playground

This repository contains a small RAG evaluation harness for comparing LLM behavior across models and temperatures. It can download a local QA dataset, run retrieval-augmented inference, compute automatic metrics, and summarize the results in CSV/JSON form.

## What The Code Does

- `main.py` runs a simple prompt sweep over all available GitHub Models entries returned by `llm/github_models.py`.
- `scripts/download_dataset.py` downloads a QA dataset from Hugging Face and normalizes it to a local JSON schema.
- `scripts/run_msmarco.py` runs single-model inference over the local dataset and saves raw responses.
- `scripts/evaluate_results.py` evaluates one run file with EM, F1, ROUGE-L, BERTScore, BLEU, METEOR, refusal rate, and latency stats.
- `scripts/pipeline.py` runs the full model × temperature grid, evaluates every run, and writes summary files.
- `scripts/analyze_results.py` analyzes response diversity and consistency across temperature / top-p sweeps.

## Data Flow

```mermaid
flowchart LR
    A[download_dataset.py] --> B[Local JSON dataset]
    B --> C[run_msmarco.py or pipeline.py]
    C --> D[Raw run JSON]
    D --> E[evaluate_results.py]
    E --> F[Run .eval.json]
    E --> G[pipeline summary CSV/JSON]
```

The default pipeline expects a local dataset file. The repository already includes `data/ms_marco_validation.json`, and the downloader can also generate SQuAD v2 or TriviaQA files.

## Setup

```bash
pip install -r requirements.txt
```

If you are using GitHub Models or another hosted provider, make sure the required credentials are present in your `.env` file.

## Typical Commands

Download a dataset:

```bash
python scripts/download_dataset.py --dataset squad_v2 --split validation
```

Run a single inference job:

```bash
python scripts/run_msmarco.py --model gpt-4.1 --temperature 0.0 --samples 50
```

Evaluate an existing run file:

```bash
python scripts/evaluate_results.py squad_20260531_123625.json
```

Run the full comparison pipeline:

```bash
python scripts/pipeline.py --tier all --temps 0.0,1.0 --samples 50
```

Analyze response diversity:

```bash
python scripts/analyze_results.py experiments_20260530_145543.json
```

## Example Results

The checked-in pipeline outputs show a consistent pattern: `gpt-4.1` scores higher on token-overlap metrics, while `gpt-5-mini` tends to be slower at the same sample size in this repo’s runs.

| Model | Temp | EM | F1 | ROUGE-L | BERTScore | Refusal | Avg Words | Mean Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4.1 | 1.0 | 6.0% | 54.4% | 50.0% | 86.9% | 4.0% | 25.9 | 1.61s |
| gpt-5-mini | 1.0 | 0.0% | 44.6% | 38.8% | 83.6% | 0.0% | 25.3 | 2.27s |
| gpt-4.1 | 0.0 | 6.0% | 54.5% | 50.5% | 86.6% | 10.0% | 25.7 | 1.50s |
| claude-haiku-4.5 | 0.0 | 0.0% | 39.4% | 36.4% | 82.0% | 8.0% | 48.1 | 1.40s |

Example summary files in `results/` include:

- `results/pipeline_20260531_220956_summary.csv`
- `results/pipeline_20260531_220956_summary.json`
- `results/run_20260531_220956_gpt-4-1_t1.0.eval.json`

## Output Files

The pipeline writes one raw JSON and one evaluation JSON per run, plus a summary CSV and JSON:

- `run_<timestamp>_<model>_t<temperature>.json`
- `run_<timestamp>_<model>_t<temperature>.eval.json`
- `pipeline_<timestamp>_summary.csv`
- `pipeline_<timestamp>_summary.json`

`scripts/analyze_results.py` also writes `<input>.analysis.json` and, unless disabled, per-model PNG charts.

## Notes

- `main.py` is a lightweight sweep script for quick experiments across all available models and temperatures.
- `scripts/run_msmarco.py` keeps the context simple by feeding a single passage block into the model.
- `scripts/evaluate_results.py` falls back gracefully when optional metrics are unavailable, so the run still completes with partial scores.
