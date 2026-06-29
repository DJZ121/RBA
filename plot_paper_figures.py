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
STD_MODEL_NAMES = {
    "ALBEF": "ALBEF",
    "TCL": "TCL",
    "BLIP": "BLIP",
    "XVLM": "XVLM",
    "ViT-B/16": "CLIP_ViT",
    "RN101": "CLIP_CNN",
}
DATASET_SIZES = {
    "flickr30k": {"TR": 1000, "IR": 5000},
    "mscoco": {"TR": 5000, "IR": 25000},
}
K_LABELS = ["R@1", "R@5", "R@10"]
TR_COLOR = "#3568A8"
IR_COLOR = "#D56A3C"
ACCENT = "#2F9C95"
GRID = "#D7DCE2"
CLEAN_COLOR = "#2F9C95"
RETAINED_COLOR = "#E6A23C"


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


def read_clean_recall(index_dir, dataset):
    if dataset not in DATASET_SIZES:
        raise ValueError(f"Unsupported dataset for clean baseline sizes: {dataset}")

    rows = []
    index_dir = Path(index_dir) / dataset
    for model in MODEL_ORDER:
        std_name = STD_MODEL_NAMES[model]
        for metric, prefix in [("TR", "tr"), ("IR", "ir")]:
            denominator = DATASET_SIZES[dataset][metric]
            for i, k in enumerate([1, 5, 10]):
                path = index_dir / f"{std_name}_{prefix}{k}_rank_index.npy"
                if not path.exists():
                    raise FileNotFoundError(f"Missing clean rank index: {path}")
                correct_count = len(np.load(path))
                rows.append({
                    "model": model,
                    "label": MODEL_LABELS[model],
                    "k": K_LABELS[i],
                    "k_index": i,
                    "metric": metric,
                    "correct_count": correct_count,
                    "total_count": denominator,
                    "clean_recall": 100.0 * correct_count / denominator,
                })
    return pd.DataFrame(rows)


def combine_clean_and_attack(clean, results):
    attack = results.melt(
        id_vars=["model", "label", "k", "k_index"],
        value_vars=["TR", "IR"],
        var_name="metric",
        value_name="asr",
    )
    combined = clean.merge(
        attack[["model", "k", "metric", "asr"]],
        on=["model", "k", "metric"],
        how="inner",
        validate="one_to_one",
    )
    combined["retained_clean_correct"] = (
        combined["clean_recall"] * (1.0 - combined["asr"] / 100.0)
    )
    combined["clean_correct_drop"] = (
        combined["clean_recall"] - combined["retained_clean_correct"]
    )
    return combined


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


def plot_asr_r1_bars(results, output_dir, source_model, attack_name):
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
        ax.text(
            src_idx,
            -0.13,
            "white-box source",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=9,
            color="#7A5525",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E8D7B9", alpha=0.9),
            clip_on=False,
        )

    add_bar_labels(ax, bars_tr)
    add_bar_labels(ax, bars_ir)
    ax.set_xticks(x)
    ax.set_xticklabels(r1["label"], fontsize=10)
    ax.set_ylabel("ASR (%)", fontsize=11)
    ax.set_ylim(0, 106)
    ax.set_title(f"{attack_name} Success Rate at R@1 ({source_model} source)", fontsize=13, weight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    prettify_axis(ax)
    save_figure(fig, output_dir, "asr_r1_grouped_bars")


def plot_asr_curves(results, output_dir, source_model, attack_name):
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
    fig.suptitle(f"{attack_name} ASR Across Retrieval Cutoffs ({source_model} source)",
                 fontsize=14, weight="bold", y=1.03)
    save_figure(fig, output_dir, "asr_at_k_curves")


def plot_heatmap(results, output_dir, source_model, attack_name):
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
    ax.set_title(f"{attack_name} ASR Heatmap Across Victim Models ({source_model} source)",
                 fontsize=13, weight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("ASR (%)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, output_dir, "asr_heatmap")


def plot_clean_baseline(clean, output_dir, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    for ax, metric, color, title in [
        (axes[0], "TR", TR_COLOR, "Text Retrieval"),
        (axes[1], "IR", IR_COLOR, "Image Retrieval"),
    ]:
        for model in MODEL_ORDER:
            sub = clean[(clean["model"] == model) & (clean["metric"] == metric)].sort_values("k_index")
            ax.plot(
                sub["k_index"], sub["clean_recall"],
                marker="o", linewidth=2.0, markersize=5,
                label=MODEL_LABELS[model],
            )
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(K_LABELS)
        ax.set_ylim(50, 102)
        ax.set_xlabel("Retrieval cutoff")
        ax.set_title(title, fontsize=12, weight="bold", color=color)
        prettify_axis(ax)
    axes[0].set_ylabel("Clean Recall (%)")
    axes[1].legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"Clean Retrieval Baseline on {dataset}", fontsize=14, weight="bold", y=1.03)
    save_figure(fig, output_dir, "clean_retrieval_baseline")


def plot_clean_vs_retained_r1(combined, output_dir, source_model, attack_name):
    r1 = combined[combined["k"] == "R@1"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=True)

    for ax, metric, title in [
        (axes[0], "TR", "Text Retrieval R@1"),
        (axes[1], "IR", "Image Retrieval R@1"),
    ]:
        sub = r1[r1["metric"] == metric].set_index("model").loc[MODEL_ORDER].reset_index()
        x = np.arange(len(sub))
        width = 0.36
        clean_bars = ax.bar(
            x - width / 2, sub["clean_recall"], width,
            color=CLEAN_COLOR, label="Clean recall", edgecolor="white",
        )
        retained_bars = ax.bar(
            x + width / 2, sub["retained_clean_correct"], width,
            color=RETAINED_COLOR, label="Retained clean-correct", edgecolor="white",
        )
        add_bar_labels(ax, clean_bars, dy=0.8)
        add_bar_labels(ax, retained_bars, dy=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], rotation=20, ha="right")
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=12, weight="bold")
        prettify_axis(ax)
    axes[0].set_ylabel("Dataset proportion (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(
        f"Clean Baseline vs Correct Samples Retained After {attack_name} ({source_model} source)",
        fontsize=14, weight="bold", y=1.05,
    )
    fig.text(
        0.5, -0.02,
        "Retained clean-correct = clean Recall x (1 - ASR); newly corrected queries are not included.",
        ha="center", fontsize=9, color="#52606D",
    )
    save_figure(fig, output_dir, "clean_vs_attack_retained_r1")


def plot_clean_attack_dumbbell(combined, output_dir, source_model, attack_name):
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.3), sharex=True, sharey=True)
    y = np.arange(len(MODEL_ORDER))

    for row, metric in enumerate(["TR", "IR"]):
        for col, k_label in enumerate(K_LABELS):
            ax = axes[row, col]
            sub = combined[
                (combined["metric"] == metric) & (combined["k"] == k_label)
            ].set_index("model").loc[MODEL_ORDER]
            clean_values = sub["clean_recall"].to_numpy()
            retained_values = sub["retained_clean_correct"].to_numpy()

            for yi, clean_value, retained_value in zip(y, clean_values, retained_values):
                ax.plot(
                    [retained_value, clean_value], [yi, yi],
                    color="#BBC4CE", linewidth=3.0, solid_capstyle="round", zorder=1,
                )
            ax.scatter(
                clean_values, y, s=58, color=CLEAN_COLOR, edgecolor="white",
                linewidth=0.8, label="Clean recall", zorder=3,
            )
            ax.scatter(
                retained_values, y, s=58, color=RETAINED_COLOR, edgecolor="white",
                linewidth=0.8, label="Retained after attack", zorder=3,
            )

            for yi, value in zip(y, retained_values):
                ax.text(value - 1.4, yi - 0.18, f"{value:.1f}", ha="right", va="center", fontsize=7.5)
            for yi, value in zip(y, clean_values):
                ax.text(value + 1.4, yi - 0.18, f"{value:.1f}", ha="left", va="center", fontsize=7.5)

            ax.set_xlim(0, 105)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.xaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.8)
            ax.set_axisbelow(True)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#AAB2BD")
            ax.tick_params(axis="both", colors="#27313F", labelsize=9)
            ax.set_title(f"{metric} {k_label}", fontsize=11, weight="bold")
            if col == 0:
                ax.set_yticks(y)
                ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
            if row == 1:
                ax.set_xlabel("Dataset proportion (%)", fontsize=9)

    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(
        f"Clean Retrieval vs Correct Samples Retained After {attack_name} ({source_model} source)",
        fontsize=15, weight="bold", y=0.995,
    )
    fig.text(
        0.5, 0.01,
        "Retained after attack = clean Recall x (1 - ASR); values exclude newly corrected queries.",
        ha="center", fontsize=9, color="#52606D",
    )
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.91], h_pad=2.0, w_pad=1.2)
    save_figure(fig, output_dir, "clean_vs_attack_all_k_dumbbell")


def plot_summary_dashboard(results, output_dir, source_model, dataset, attack_name):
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

    dataset_label = {"flickr30k": "Flickr30K", "mscoco": "MSCOCO"}.get(dataset, dataset)
    fig.suptitle(f"C-PGC {dataset_label} {attack_name} Summary", fontsize=15, weight="bold", y=0.98)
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


def export_asr_table(results, output_dir):
    table_path = Path(output_dir) / "asr_long_table.csv"
    results.to_csv(table_path, index=False)
    print(f"Saved {table_path}")


def export_clean_comparison(combined, output_dir):
    table_path = Path(output_dir) / "clean_attack_comparison.csv"
    combined.to_csv(table_path, index=False)
    print(f"Saved {table_path}")


def main():
    parser = argparse.ArgumentParser(description="Create paper-style figures for C-PGC evaluation results.")
    parser.add_argument("--result_xlsx", default="outputs/result_2k/ALBEF_flickr30k.xlsx")
    parser.add_argument("--uap_path", default="")
    parser.add_argument("--output_dir", default="outputs/paper_figures/result_2k")
    parser.add_argument("--source_model", default="ALBEF")
    parser.add_argument("--clean_index_dir", default="std_eval_idx")
    parser.add_argument("--dataset", default="flickr30k", choices=sorted(DATASET_SIZES))
    parser.add_argument("--attack_name", default="Universal Attack")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    results = read_eval_xlsx(args.result_xlsx)
    clean = read_clean_recall(args.clean_index_dir, args.dataset)
    combined = combine_clean_and_attack(clean, results)
    export_asr_table(results, args.output_dir)
    export_clean_comparison(combined, args.output_dir)
    plot_asr_r1_bars(results, args.output_dir, args.source_model, args.attack_name)
    plot_asr_curves(results, args.output_dir, args.source_model, args.attack_name)
    plot_heatmap(results, args.output_dir, args.source_model, args.attack_name)
    plot_clean_baseline(clean, args.output_dir, args.dataset)
    plot_clean_vs_retained_r1(combined, args.output_dir, args.source_model, args.attack_name)
    plot_clean_attack_dumbbell(combined, args.output_dir, args.source_model, args.attack_name)
    plot_summary_dashboard(results, args.output_dir, args.source_model, args.dataset, args.attack_name)
    plot_uap_noise(args.uap_path, args.output_dir)


if __name__ == "__main__":
    main()
