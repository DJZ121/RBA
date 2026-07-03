import argparse
import json
import os
from pathlib import Path

_mpl_cache = "/tmp/cpgc_matplotlib_cache"
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_cache)

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLEAN_COLOR = "#2F9C95"
ADV_COLOR = "#D56A3C"
ASR_COLOR = "#3568A8"
IOU_COLOR = "#6A4C93"
GRID = "#D7DCE2"


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_figure(fig, output_dir, name):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    png_path = output_dir / f"{name}.png"
    pdf_path = output_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def prettify_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAB2BD")
    ax.spines["bottom"].set_color("#AAB2BD")
    ax.tick_params(colors="#27313F", labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def add_bar_labels(ax, bars, fmt="{:.1f}", dy=1.0):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1F2933",
        )


def read_summary(result_dir):
    path = Path(result_dir) / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing grounding summary: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    df = pd.DataFrame(rows)
    required = {"model", "clean_acc", "adv_acc", "asr", "mean_clean_iou", "mean_adv_iou"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df


def read_predictions(result_dir):
    path = Path(result_dir) / "per_sample_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing per-sample grounding predictions: {path}")
    df = pd.read_csv(path)
    required = {"model", "clean_iou", "adv_iou", "clean_correct", "adv_correct", "attack_success"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return df


def model_labels(models, source_model):
    labels = []
    for model in models:
        labels.append(f"{model}\nsource" if model == source_model else model)
    return labels


def plot_clean_adv_asr(summary, output_dir, source_model, title):
    models = list(summary["model"])
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(7.8, len(models) * 1.65), 4.9))
    bars_clean = ax.bar(x - width, summary["clean_acc"], width, label="Clean Acc@0.5",
                        color=CLEAN_COLOR, edgecolor="white", linewidth=0.9)
    bars_adv = ax.bar(x, summary["adv_acc"], width, label="Adv Acc@0.5",
                      color=ADV_COLOR, edgecolor="white", linewidth=0.9)
    bars_asr = ax.bar(x + width, summary["asr"], width, label="ASR",
                      color=ASR_COLOR, edgecolor="white", linewidth=0.9)
    if source_model in models:
        idx = models.index(source_model)
        ax.axvspan(idx - 0.5, idx + 0.5, color="#F3E9D2", alpha=0.55, zorder=0)
    add_bar_labels(ax, bars_clean, dy=0.9)
    add_bar_labels(ax, bars_adv, dy=0.9)
    add_bar_labels(ax, bars_asr, dy=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels(models, source_model))
    ax.set_ylabel("%")
    ax.set_ylim(0, 106)
    ax.set_title(f"{title}: Clean vs Adversarial Grounding", fontsize=13, weight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    prettify_axis(ax)
    save_figure(fig, output_dir, "grounding_clean_adv_asr_grouped_bars")


def plot_iou_dumbbell(summary, output_dir, source_model, title):
    summary = summary.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(8.6, max(3.8, len(summary) * 0.72)))
    for yi, clean, adv in zip(y, summary["mean_clean_iou"], summary["mean_adv_iou"]):
        ax.plot([adv, clean], [yi, yi], color="#CBD3DD", linewidth=4, solid_capstyle="round", zorder=1)
    ax.scatter(summary["mean_clean_iou"], y, s=70, color=CLEAN_COLOR, edgecolor="white", label="Clean mean IoU", zorder=3)
    ax.scatter(summary["mean_adv_iou"], y, s=70, color=ADV_COLOR, edgecolor="white", label="Adv mean IoU", zorder=3)
    for yi, clean, adv in zip(y, summary["mean_clean_iou"], summary["mean_adv_iou"]):
        ax.text(clean + 0.015, yi + 0.08, f"{clean:.3f}", fontsize=8, color="#1F2933")
        ax.text(adv + 0.015, yi - 0.20, f"{adv:.3f}", fontsize=8, color="#1F2933")
    labels = model_labels(list(summary["model"]), source_model)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, min(1.02, max(float(summary[["mean_clean_iou", "mean_adv_iou"]].max().max()) + 0.12, 0.62)))
    ax.set_xlabel("Mean IoU")
    ax.set_title(f"{title}: Grounding Box Shift", fontsize=13, weight="bold")
    ax.legend(frameon=False, loc="lower right")
    prettify_axis(ax)
    save_figure(fig, output_dir, "grounding_clean_adv_iou_dumbbell")


def plot_iou_distribution(predictions, output_dir, source_model, title):
    models = list(dict.fromkeys(predictions["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(max(6.8, len(models) * 4.2), 4.6), sharey=True)
    if len(models) == 1:
        axes = [axes]
    bins = np.linspace(0, 1, 21)
    for ax, model in zip(axes, models):
        sub = predictions[predictions["model"] == model]
        ax.hist(sub["clean_iou"], bins=bins, alpha=0.72, color=CLEAN_COLOR, label="Clean")
        ax.hist(sub["adv_iou"], bins=bins, alpha=0.62, color=ADV_COLOR, label="Adv")
        ax.axvline(0.5, color="#2F3640", linewidth=1.2, linestyle="--")
        suffix = " (source)" if model == source_model else ""
        ax.set_title(f"{model}{suffix}", fontsize=11, weight="bold")
        ax.set_xlabel("IoU")
        prettify_axis(ax)
    axes[0].set_ylabel("Samples")
    axes[-1].legend(frameon=False, loc="upper right")
    fig.suptitle(f"{title}: Clean/Adversarial IoU Distribution", fontsize=13, weight="bold", y=1.03)
    save_figure(fig, output_dir, "grounding_iou_distribution")


def export_tables(summary, predictions, output_dir):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    summary.to_csv(output_dir / "grounding_summary_table.csv", index=False)
    grouped = predictions.groupby("model").agg(
        samples=("model", "size"),
        clean_acc=("clean_correct", "mean"),
        adv_acc=("adv_correct", "mean"),
        asr=("attack_success", "sum"),
        clean_correct=("clean_correct", "sum"),
        mean_clean_iou=("clean_iou", "mean"),
        mean_adv_iou=("adv_iou", "mean"),
    ).reset_index()
    grouped["clean_acc"] *= 100.0
    grouped["adv_acc"] *= 100.0
    grouped["asr"] = grouped["asr"] / grouped["clean_correct"].clip(lower=1) * 100.0
    grouped.to_csv(output_dir / "grounding_per_sample_recomputed.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--source_model", default="XVLM")
    parser.add_argument("--title", default="Targeted Grounding Attack")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    output_dir = Path(args.output_dir) if args.output_dir else result_dir / "paper_figures"
    summary = read_summary(result_dir)
    predictions = read_predictions(result_dir)
    export_tables(summary, predictions, output_dir)
    plot_clean_adv_asr(summary, output_dir, args.source_model, args.title)
    plot_iou_dumbbell(summary, output_dir, args.source_model, args.title)
    plot_iou_distribution(predictions, output_dir, args.source_model, args.title)


if __name__ == "__main__":
    main()
