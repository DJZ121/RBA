import argparse
import os
from pathlib import Path

_mpl_cache = "/tmp/cpgc_matplotlib_cache"
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_cache)

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap


MODEL_ORDER = ["ALBEF", "TCL", "BLIP", "XVLM", "ViT-B/16", "RN101"]
MODEL_LABELS = {
    "ALBEF": "ALBEF",
    "TCL": "TCL",
    "BLIP": "BLIP",
    "XVLM": "X-VLM",
    "ViT-B/16": "CLIP-ViT",
    "RN101": "CLIP-CNN",
}
K_LABELS = ["R@1", "R@5", "R@10"]
TR_COLOR = "#3568A8"
IR_COLOR = "#D56A3C"
ACCENT = "#2F9C95"
GRID = "#D7DCE2"


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_figure(fig, output_dir, name):
    png_path = Path(output_dir) / f"{name}.png"
    pdf_path = Path(output_dir) / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def read_eval_xlsx(path):
    df = pd.read_excel(path)
    if len(df) < 3:
        raise ValueError(f"Expected at least 3 rows for R@1/R@5/R@10 in {path}")

    rows = []
    for model in MODEL_ORDER:
        tr_col = f"{model} i2t"
        ir_col = f"{model} t2i"
        if tr_col not in df.columns or ir_col not in df.columns:
            continue
        for i, k in enumerate(K_LABELS):
            rows.append({
                "model": model,
                "label": MODEL_LABELS.get(model, model),
                "k": k,
                "k_index": i,
                "TR": float(df.loc[i, tr_col]),
                "IR": float(df.loc[i, ir_col]),
            })
    parsed = pd.DataFrame(rows)
    if parsed.empty:
        raise ValueError(f"No C-PGC evaluation columns found in {path}")
    return parsed


def prettify_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB2BD")
    ax.spines["bottom"].set_color("#AAB2BD")
    ax.tick_params(colors="#27313F", labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def add_bar_labels(ax, bars, fmt="{:.1f}", dy=1.2):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + dy,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1F2933",
        )


def plot_asr_r1_bars(results, output_dir, source_model):
    r1 = results[results["k"] == "R@1"].copy()
    x = np.arange(len(r1))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    bars_tr = ax.bar(
        x - width / 2, r1["TR"], width,
        label="TR: image-to-text", color=TR_COLOR, edgecolor="white", linewidth=0.9,
    )
    bars_ir = ax.bar(
        x + width / 2, r1["IR"], width,
        label="IR: text-to-image", color=IR_COLOR, edgecolor="white", linewidth=0.9,
    )

    if source_model in list(r1["model"]):
        src_idx = int(r1.index[r1["model"] == source_model][0] - r1.index.min())
        ax.axvspan(src_idx - 0.5, src_idx + 0.5, color="#F3E9D2", alpha=0.55, zorder=0)
        ax.text(src_idx, 102.5, "white-box", ha="center", va="top", fontsize=9, color="#7A5525")

    add_bar_labels(ax, bars_tr)
    add_bar_labels(ax, bars_ir)
    ax.set_xticks(x)
    ax.set_xticklabels(r1["label"], fontsize=10)
    ax.set_ylabel("ASR (%)", fontsize=11)
    ax.set_ylim(0, 106)
    ax.set_title(f"Universal Attack Success Rate at R@1 ({source_model} source)", fontsize=13, weight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    prettify_axis(ax)
    save_figure(fig, output_dir, "asr_r1_grouped_bars")


def plot_asr_curves(results, output_dir, source_model):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), sharey=True)
    for ax, metric, title, color in [
        (axes[0], "TR", "Text Retrieval Attack", TR_COLOR),
        (axes[1], "IR", "Image Retrieval Attack", IR_COLOR),
    ]:
        for model in MODEL_ORDER:
            sub = results[results["model"] == model].sort_values("k_index")
            if sub.empty:
                continue
            lw = 2.7 if model == source_model else 1.8
            alpha = 1.0 if model == source_model else 0.78
            marker = "o" if model == source_model else "s"
            ax.plot(
                sub["k_index"], sub[metric],
                marker=marker, linewidth=lw, alpha=alpha,
                label=MODEL_LABELS.get(model, model),
            )
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(K_LABELS)
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=12, weight="bold")
        ax.set_xlabel("Retrieval cutoff", fontsize=10)
        prettify_axis(ax)
    axes[0].set_ylabel("ASR (%)", fontsize=11)
    axes[1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"ASR Across Retrieval Cutoffs ({source_model} source)", fontsize=14, weight="bold", y=1.03)
    save_figure(fig, output_dir, "asr_at_k_curves")


def plot_heatmap(results, output_dir, source_model):
    matrix = []
    row_labels = []
    for metric, prefix in [("TR", "TR"), ("IR", "IR")]:
        for k in K_LABELS:
            sub = results[results["k"] == k].set_index("model")
            matrix.append([sub.loc[m, metric] for m in MODEL_ORDER if m in sub.index])
            row_labels.append(f"{prefix} {k}")
    cols = [MODEL_LABELS[m] for m in MODEL_ORDER if m in set(results["model"])]
    mat = np.asarray(matrix)

    cmap = LinearSegmentedColormap.from_list(
        "paper_asr",
        ["#F7FBFF", "#B9D7EA", "#5AA9A8", "#F2A65A", "#C84C31"],
    )
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    im = ax.imshow(mat, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if val >= 68 else "#17212B"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=9, color=txt_color, weight="bold")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title(f"ASR Heatmap Across Victim Models ({source_model} source)", fontsize=13, weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("ASR (%)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, output_dir, "asr_heatmap")


def plot_summary_dashboard(results, output_dir, source_model):
    r1 = results[results["k"] == "R@1"].copy()
    labels = list(r1["label"])
    x = np.arange(len(labels))

    fig = plt.figure(figsize=(13.2, 8.0))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 0.92], width_ratios=[1.25, 1.0])

    ax1 = fig.add_subplot(gs[0, 0])
    width = 0.35
    ax1.bar(x - width / 2, r1["TR"], width, color=TR_COLOR, label="TR", edgecolor="white")
    ax1.bar(x + width / 2, r1["IR"], width, color=IR_COLOR, label="IR", edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("ASR@1 (%)")
    ax1.set_title("R@1 Attack Success", weight="bold")
    ax1.legend(frameon=False)
    prettify_axis(ax1)

    ax2 = fig.add_subplot(gs[0, 1])
    avg = (r1["TR"].to_numpy() + r1["IR"].to_numpy()) / 2
    colors = [ACCENT if m != source_model else "#B2782B" for m in r1["model"]]
    bars = ax2.barh(labels, avg, color=colors, edgecolor="white")
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Mean ASR@1 (%)")
    ax2.set_title("Average TR/IR Transferability", weight="bold")
    ax2.xaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#AAB2BD")
    ax2.spines["bottom"].set_color("#AAB2BD")
    for bar, val in zip(bars, avg):
        ax2.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9)

    ax3 = fig.add_subplot(gs[1, :])
    for metric, color, linestyle in [("TR", TR_COLOR, "-"), ("IR", IR_COLOR, "--")]:
        means = results.groupby("k_index")[metric].mean().reindex([0, 1, 2])
        ax3.plot(K_LABELS, means, marker="o", linewidth=2.6, linestyle=linestyle, color=color, label=f"Mean {metric}")
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("Mean ASR (%)")
    ax3.set_title("Mean ASR Decay Across Retrieval Cutoffs", weight="bold")
    ax3.legend(frameon=False, ncol=2)
    prettify_axis(ax3)

    fig.suptitle("C-PGC 2K Subset Evaluation Summary", fontsize=15, weight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, output_dir, "paper_summary_dashboard")


def plot_uap_noise(uap_path, output_dir):
    if not uap_path or not os.path.exists(uap_path):
        print(f"Skip UAP visualization, missing: {uap_path}")
        return

    noise = torch.load(uap_path, map_location="cpu")
    if isinstance(noise, dict):
        print(f"Skip UAP visualization, expected tensor but got dict: {uap_path}")
        return
    noise = noise.detach().float().cpu()
    if noise.ndim == 4:
        noise = noise[0]
    if noise.ndim != 3:
        print(f"Skip UAP visualization, unexpected shape {tuple(noise.shape)}")
        return

    arr = noise.numpy()
    chw = arr
    hwc = np.transpose(chw, (1, 2, 0))
    vmax = float(np.max(np.abs(hwc))) if np.max(np.abs(hwc)) > 0 else 1.0
    vis = np.clip(hwc / (2 * vmax) + 0.5, 0, 1)

    fig = plt.figure(figsize=(11.2, 4.6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.15])
    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(vis)
    ax_img.set_title("Universal Image Perturbation", fontsize=12, weight="bold")
    ax_img.axis("off")
    ax_img.text(
        0.02, 0.97, f"range: [{arr.min():.4f}, {arr.max():.4f}]",
        transform=ax_img.transAxes, ha="left", va="top", fontsize=9,
        bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=3),
    )

    ax_hist = fig.add_subplot(gs[0, 1])
    channel_names = ["R", "G", "B"]
    channel_colors = ["#C84C31", "#2F9C95", "#3568A8"]
    for c, name, color in zip(range(3), channel_names, channel_colors):
        ax_hist.hist(chw[c].reshape(-1), bins=70, density=True, alpha=0.55, color=color, label=name)
    ax_hist.set_title("Perturbation Value Distribution", fontsize=12, weight="bold")
    ax_hist.set_xlabel("pixel perturbation")
    ax_hist.set_ylabel("density")
    ax_hist.legend(frameon=False, ncol=3)
    prettify_axis(ax_hist)
    fig.tight_layout()
    save_figure(fig, output_dir, "uap_noise_visualization")


def export_clean_table(results, output_dir):
    table_path = Path(output_dir) / "asr_long_table.csv"
    results.to_csv(table_path, index=False)
    print(f"Saved {table_path}")


def main():
    parser = argparse.ArgumentParser(description="Create paper-style figures for C-PGC evaluation results.")
    parser.add_argument("--result_xlsx", default="outputs/result_2k/ALBEF_flickr30k.xlsx")
    parser.add_argument("--uap_path", default="output_2k/ALBEF/flickr30k/uap_noise-9.pth")
    parser.add_argument("--output_dir", default="outputs/paper_figures/result_2k")
    parser.add_argument("--source_model", default="ALBEF")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    results = read_eval_xlsx(args.result_xlsx)
    export_clean_table(results, args.output_dir)
    plot_asr_r1_bars(results, args.output_dir, args.source_model)
    plot_asr_curves(results, args.output_dir, args.source_model)
    plot_heatmap(results, args.output_dir, args.source_model)
    plot_summary_dashboard(results, args.output_dir, args.source_model)
    plot_uap_noise(args.uap_path, args.output_dir)


if __name__ == "__main__":
    main()
