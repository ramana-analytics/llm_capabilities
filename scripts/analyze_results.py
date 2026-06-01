"""
Hyperparameter impact analyzer.

Reads an experiments JSON file and computes diversity/consistency metrics
per (model, temperature, top_p) group:

  - avg_length    : average response length in words
  - distinct_1    : fraction of unique unigrams  (higher = more diverse vocab)
  - distinct_2    : fraction of unique bigrams   (higher = more diverse phrases)
  - avg_entropy   : average Shannon entropy of word distribution (higher = less repetitive)
  - unique_ratio  : fraction of responses that are unique strings (1.0 = all different)
  - avg_latency_s : average API latency in seconds

Outputs:
  - Console table (sorted by chosen key)
  - <input>.analysis.json  — full stats as JSON
  - <input>_<model>.png    — line graphs per model (metrics vs temperature, one line per top_p)

Usage:
    python scripts/analyze_results.py experiments_YYYYMMDD_HHMMSS.json [--sort entropy|length|unique]
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


# ── metric helpers ────────────────────────────────────────────────────────────

def words(text: str) -> list[str]:
    return text.lower().split()


def distinct_n(all_words: list[str], n: int) -> float:
    if len(all_words) < n:
        return 0.0
    grams = {tuple(all_words[i : i + n]) for i in range(len(all_words) - n + 1)}
    return len(grams) / max(1, len(all_words) - n + 1)


def entropy(word_list: list[str]) -> float:
    if not word_list:
        return 0.0
    c = Counter(word_list)
    total = sum(c.values())
    return -sum((v / total) * math.log2(v / total) for v in c.values())


# ── plotting ─────────────────────────────────────────────────────────────────

def plot_model(model_id: str, stats: list[dict], out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed — skipping plots. Run: pip install matplotlib")
        return

    metrics = [
        ("avg_length",   "Avg Response Length (words)",  "steelblue"),
        ("distinct_1",   "Distinct-1 (vocab diversity)", "darkorange"),
        ("distinct_2",   "Distinct-2 (phrase diversity)","green"),
        ("avg_entropy",  "Avg Entropy (bits)",            "crimson"),
        ("unique_ratio", "Unique Response Ratio",         "purple"),
    ]

    # group by top_p
    by_top_p: dict[float, list[dict]] = defaultdict(list)
    for s in sorted(stats, key=lambda x: x["temperature"]):
        by_top_p[s["top_p"]].append(s)

    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4 * len(metrics)), sharex=True)
    fig.suptitle(f"Hyperparameter Impact — {model_id}", fontsize=14, fontweight="bold", y=1.01)

    colors = plt.cm.tab10.colors

    for ax, (metric_key, metric_label, _) in zip(axes, metrics):
        for i, (top_p_val, rows) in enumerate(sorted(by_top_p.items(), reverse=True)):
            temps = [r["temperature"] for r in rows]
            vals  = [r[metric_key] for r in rows]
            ax.plot(temps, vals, marker="o", label=f"top_p={top_p_val}",
                    color=colors[i % len(colors)], linewidth=2, markersize=5)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xticks(sorted({r["temperature"] for r in stats}))

    axes[-1].set_xlabel("Temperature", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot → {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Path to experiments JSON file")
    parser.add_argument("--sort", default="temperature",
                        choices=["temperature", "entropy", "length", "unique", "distinct1"])
    parser.add_argument("--model", default=None, help="Filter to a single model ID")
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG plots")
    args = parser.parse_args()

    data = json.loads(Path(args.file).read_text())
    rows = [r for r in data if "response" in r and r["response"].strip()]

    if args.model:
        rows = [r for r in rows if r["model"] == args.model]

    if not rows:
        print("No successful responses found.")
        sys.exit(1)

    # group by (model, temperature, top_p)
    groups: dict[tuple, list] = {}
    for r in rows:
        key = (r["model"], r["temperature"], r["top_p"])
        groups.setdefault(key, []).append(r)

    stats = []
    for (model, temp, top_p), group in groups.items():
        responses = [r["response"] for r in group]
        all_w = [w for resp in responses for w in words(resp)]
        avg_len = sum(len(words(r)) for r in responses) / len(responses)
        avg_ent = sum(entropy(words(r)) for r in responses) / len(responses)
        latencies = [r["latency_s"] for r in group if "latency_s" in r]
        stats.append({
            "model":         model,
            "temperature":   temp,
            "top_p":         top_p,
            "samples":       len(responses),
            "avg_length":    round(avg_len, 1),
            "distinct_1":    round(distinct_n(all_w, 1), 4),
            "distinct_2":    round(distinct_n(all_w, 2), 4),
            "avg_entropy":   round(avg_ent, 4),
            "unique_ratio":  round(len(set(responses)) / len(responses), 4),
            "avg_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        })

    sort_map = {
        "temperature": lambda x: (x["model"], x["temperature"], x["top_p"]),
        "entropy":     lambda x: (x["model"], -x["avg_entropy"]),
        "length":      lambda x: (x["model"], -x["avg_length"]),
        "unique":      lambda x: (x["model"], -x["unique_ratio"]),
        "distinct1":   lambda x: (x["model"], -x["distinct_1"]),
    }
    stats.sort(key=sort_map[args.sort])

    # console table
    header = (f"{'model':<26} {'temp':>5} {'top_p':>5} {'n':>3} {'avg_len':>7}"
              f" {'d1':>6} {'d2':>6} {'entropy':>7} {'uniq%':>6} {'lat(s)':>6}")
    print(header)
    print("-" * len(header))
    for s in stats:
        lat = f"{s['avg_latency_s']:.2f}" if s["avg_latency_s"] is not None else "  n/a"
        print(
            f"{s['model']:<26} {s['temperature']:>5.1f} {s['top_p']:>5.2f}"
            f" {s['samples']:>3} {s['avg_length']:>7.1f}"
            f" {s['distinct_1']:>6.4f} {s['distinct_2']:>6.4f}"
            f" {s['avg_entropy']:>7.4f} {s['unique_ratio']*100:>5.0f}%"
            f" {lat:>6}"
        )

    # write analysis JSON
    out_json = Path(args.file).with_suffix(".analysis.json")
    out_json.write_text(json.dumps(stats, indent=2))
    print(f"\nFull analysis → {out_json}")

    # generate plots per model
    if not args.no_plot:
        models = sorted({s["model"] for s in stats})
        print(f"\nGenerating plots for {len(models)} model(s)...")
        stem = Path(args.file).stem
        for model_id in models:
            model_stats = [s for s in stats if s["model"] == model_id]
            safe_name = model_id.replace("/", "_").replace(".", "-")
            out_png = Path(args.file).parent / f"{stem}_{safe_name}.png"
            plot_model(model_id, model_stats, out_png)


if __name__ == "__main__":
    main()

