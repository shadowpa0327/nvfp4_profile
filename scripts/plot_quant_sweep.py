#!/usr/bin/env python3
"""
Plot NVFP4 vs BF16 sweep results.

Usage:
    python plot_quant_sweep.py <result_dir>

Reads <result_dir>/summary.csv (must contain rows for at least two quants),
writes PNGs into <result_dir>/plots/.
"""
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("usage: plot_quant_sweep.py <result_dir> [model_label]", file=sys.stderr)
    sys.exit(2)

RESULT_DIR = sys.argv[1]
# Optional label for plot titles. If not given, derived from the folder name.
MODEL_LABEL = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(os.path.abspath(RESULT_DIR))
# Cap x-axis at this concurrency. c=1024 in these sweeps is past the saturation knee
# (KV preemption dominates), so exclude by default. Override via MAX_CONCURRENCY env.
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "512"))
csv = os.path.join(RESULT_DIR, "summary.csv")
df = pd.read_csv(csv)
df = df[df["concurrency"] <= MAX_CONCURRENCY]
df = df.sort_values(["quant", "concurrency"])

plots_dir = os.path.join(RESULT_DIR, "plots")
os.makedirs(plots_dir, exist_ok=True)

COLORS = {"nvfp4": "#1f77b4", "bf16": "#d62728"}
MARKERS = {"nvfp4": "o", "bf16": "s"}

def line_plot(metric, ylabel, fname, logx=True, logy=False):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for quant, sub in df.groupby("quant"):
        ax.plot(sub["concurrency"], sub[metric],
                marker=MARKERS.get(quant, "x"),
                color=COLORS.get(quant), label=quant.upper(), linewidth=2)
    if logx: ax.set_xscale("log", base=2)
    if logy: ax.set_yscale("log")
    ax.set_xlabel("max concurrency (batch size)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs concurrency  ({MODEL_LABEL}, in={int(df['input_len'].iloc[0])}, out={int(df['output_len'].iloc[0])})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(plots_dir, fname)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out}")

def speedup_plot():
    # Pivot to compute NVFP4/BF16 ratios per concurrency.
    if not {"nvfp4", "bf16"}.issubset(df["quant"].unique()):
        print("  (skipping speedup: need both nvfp4 and bf16 in summary)")
        return
    p = df.pivot_table(index="concurrency",
                       columns="quant",
                       values=["output_throughput", "mean_ttft_ms", "p99_ttft_ms", "mean_e2el_ms"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Throughput speedup (higher=better)
    tput = p["output_throughput"]["nvfp4"] / p["output_throughput"]["bf16"]
    axes[0].plot(tput.index, tput.values, "o-", color="#2ca02c", linewidth=2)
    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("concurrency")
    axes[0].set_ylabel("NVFP4 / BF16 output_throughput")
    axes[0].set_title("Throughput speedup (higher = NVFP4 wins)")
    axes[0].grid(True, alpha=0.3)
    # Latency ratio (lower=better)
    lat = p["mean_e2el_ms"]["bf16"] / p["mean_e2el_ms"]["nvfp4"]
    axes[1].plot(lat.index, lat.values, "s-", color="#9467bd", linewidth=2)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("concurrency")
    axes[1].set_ylabel("BF16 / NVFP4 mean_e2el_ms")
    axes[1].set_title("Latency speedup (higher = NVFP4 wins)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(plots_dir, "speedup.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"  wrote {out}")

print(f"Plotting {len(df)} rows from {csv}")
line_plot("output_throughput",  "Output throughput (tok/s)", "throughput_output.png")
line_plot("request_throughput", "Request throughput (req/s)", "throughput_request.png")
line_plot("mean_ttft_ms",       "Mean TTFT (ms)",   "ttft_mean.png")
line_plot("p99_ttft_ms",        "p99 TTFT (ms)",    "ttft_p99.png")
line_plot("mean_itl_ms",        "Mean ITL (ms)",    "itl_mean.png")
line_plot("mean_e2el_ms",       "Mean E2E latency (ms)", "e2el_mean.png")
speedup_plot()
print("done.")
