import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = "/home/djz/disk8t/djz/envs/CPGC/bin/python"
DEFAULT_TEXT_ENCODER = (
    "/home/djz/.cache/huggingface/hub/models--bert-base-uncased/"
    "snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"
)
MODEL_COLUMNS = {
    "ALBEF": "ALBEF",
    "TCL": "TCL",
    "BLIP": "BLIP",
    "XVLM": "XVLM",
    "ViT-B/16": "CLIP_ViT",
    "RN101": "CLIP_CNN",
}
TARGET_COLUMNS = ["TCL", "BLIP", "XVLM", "CLIP_ViT", "CLIP_CNN"]


def add_common_args(parser):
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--cuda", default="0")
    parser.add_argument("--config", default="configs/Retrieval_flickr_test.yaml")
    parser.add_argument("--source_model", default="ALBEF")
    parser.add_argument("--checkpoint", default="/home/djz/disk8t/djz/dataset_model/model")
    parser.add_argument("--text_encoder", default=DEFAULT_TEXT_ENCODER)
    parser.add_argument("--output_root", default="/home/djz/disk8t/djz/evolution/results/runs")
    parser.add_argument("--summary_root", default="/home/djz/disk8t/djz/evolution/results")
    parser.add_argument("--batch_size", default="2")
    parser.add_argument("--target_batch_size", default="2")
    parser.add_argument("--eps", default="8")
    parser.add_argument("--temperature", default="0.1")
    parser.add_argument("--alpha", default="0.1")
    parser.add_argument("--instance_steps", default="30")
    parser.add_argument("--instance_image_lr", default="0.0015")
    parser.add_argument("--rank_margin", default="0.03")
    parser.add_argument("--rank_margin_weight", default="0.05")
    parser.add_argument("--feature_dropout_p", default="0.2")
    parser.add_argument("--feature_dropout_samples", default="2")
    parser.add_argument("--image_grad_momentum", default="0.9")
    parser.add_argument("--image_grad_neighbor_samples", default="1")
    parser.add_argument("--rank_index_mode", default="std", choices=["std", "current"])
    parser.add_argument("--visualize_examples", default="0")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--worker_index", type=int, default=0,
                        help="Run only specs where spec_index %% num_workers == worker_index.")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Split the experiment list into this many non-overlapping workers.")


def base_cmd(args, run_id, seed):
    return [
        args.python,
        "tasks/retrieval/targeted_attack.py",
        "--config", args.config,
        "--source_model", args.source_model,
        "--checkpoint", args.checkpoint,
        "--text_encoder", args.text_encoder,
        "--batch_size", args.batch_size,
        "--target_batch_size", args.target_batch_size,
        "--eps", args.eps,
        "--temperature", args.temperature,
        "--alpha", args.alpha,
        "--instance_steps", args.instance_steps,
        "--instance_image_lr", args.instance_image_lr,
        "--rank_index_mode", args.rank_index_mode,
        "--visualize_examples", args.visualize_examples,
        "--output_root", args.output_root,
        "--output", run_id,
        "--run_id", run_id,
        "--seed", str(seed),
    ]


def feature_flags(args, hn=False, rank=False, fm=False, gs=False, negative=None):
    flags = []
    if hn:
        flags.append("--hard_negative_targets")
    if negative is not None:
        flags += ["--negative_target_strategy", negative]
    if rank:
        flags += ["--rank_margin", args.rank_margin, "--rank_margin_weight", args.rank_margin_weight]
    if fm:
        flags += ["--feature_dropout_p", args.feature_dropout_p,
                  "--feature_dropout_samples", args.feature_dropout_samples]
    if gs:
        flags += ["--image_grad_momentum", args.image_grad_momentum,
                  "--image_grad_neighbor_samples", args.image_grad_neighbor_samples]
    return flags


def first_priority_specs(args):
    specs = []
    main = [
        ("Base", False, False, False, False),
        ("+HN", True, False, False, False),
        ("+HN+Rank", True, True, False, False),
        ("+HN+Rank+FM", True, True, True, False),
        ("Full", True, True, True, True),
    ]
    for name, hn, rank, fm, gs in main:
        run_id = f"flickr_albef_main_{safe_name(name)}"
        specs.append(("main_ablation", name, run_id, feature_flags(args, hn, rank, fm, gs), {
            "variant": name, "HN": hn, "Rank": rank, "FM": fm, "GS": gs,
        }))
    for name, strategy in [
        ("Easy Negative", "easy"),
        ("Random Negative", "random"),
        ("Boundary Hard Negative", "boundary"),
    ]:
        run_id = f"flickr_albef_negative_{safe_name(name)}"
        flags = feature_flags(args, True, True, True, True, negative=strategy)
        specs.append(("negative_strategy", name, run_id, flags, {
            "negative_type": name,
            "initial_margin": "NA",
            "final_margin": "NA",
            "ranking_flip_rate": "NA",
            "mean_rank_drop": "NA",
        }))
    for rho in ["0", "0.1", "0.2", "0.3", "0.4", "0.5"]:
        run_id = f"flickr_albef_mask_rho_{rho.replace('.', 'p')}"
        flags = feature_flags(args, True, True, False, True)
        if float(rho) > 0:
            flags += ["--feature_dropout_p", rho, "--feature_dropout_samples", args.feature_dropout_samples]
        specs.append(("mask_ratio", rho, run_id, flags, {"rho": rho}))
    grad = [
        ("Vanilla", False, False, "0"),
        ("Momentum", True, False, "0"),
        ("Momentum+Nesterov", None, True, "0"),
        ("Momentum+Neighborhood", True, False, args.image_grad_neighbor_samples),
        ("Full", None, True, args.image_grad_neighbor_samples),
    ]
    for name, momentum, nesterov, neighbor in grad:
        run_id = f"flickr_albef_gradient_{safe_name(name)}"
        flags = None
        if momentum is not None:
            flags = feature_flags(args, True, True, True, False)
            if momentum:
                flags += ["--image_grad_momentum", args.image_grad_momentum]
            if int(neighbor) > 0:
                flags += ["--image_grad_neighbor_samples", str(neighbor)]
        specs.append(("gradient_ablation", name, run_id, flags, {
            "variant": name,
            "momentum": "NA" if momentum is None else momentum,
            "nesterov": nesterov,
            "variance_tuning": int(neighbor) > 0,
            "gradient_cosine_similarity": "NA",
        }))
    return specs


def safe_name(name):
    return name.lower().replace("+", "plus").replace("/", "_").replace(" ", "_").replace("-", "_")


def run_experiment(args, run_id, flags, seed=42):
    if flags is None:
        print(f"Skipping unsupported run: {run_id}", flush=True)
        return 0
    cmd = base_cmd(args, run_id, seed) + flags
    env = os.environ.copy()
    env.update({
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": args.cuda,
        "TORCH_CUDNN_V8_API_DISABLED": "1",
    })
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env).returncode


def read_xlsx(run_dir, source_model):
    source_file = MODEL_COLUMNS.get(source_model, source_model)
    run_dir = Path(run_dir)
    candidate_dirs = [run_dir]
    if run_dir.parent.exists():
        candidate_dirs.extend(
            sorted(
                [p for p in run_dir.parent.glob(f"{run_dir.name}_*") if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        )
    matches = []
    for candidate in candidate_dirs:
        matches = list(candidate.glob(f"{source_file}_*.xlsx"))
        if matches:
            break
    if not matches:
        return None
    import pandas as pd

    frame = pd.read_excel(matches[0])
    values = {}
    for model, column_prefix in MODEL_COLUMNS.items():
        i2t_col = f"{model} i2t"
        t2i_col = f"{model} t2i"
        if i2t_col in frame:
            values[f"{column_prefix}_TR"] = float(frame[i2t_col].iloc[0])
        if t2i_col in frame:
            values[f"{column_prefix}_IR"] = float(frame[t2i_col].iloc[0])
    return values


def summarize(args, specs):
    summary_root = Path(args.summary_root)
    run_root = Path(args.output_root)
    grouped = {}
    for group, _, run_id, _, meta in specs:
        row = dict(meta)
        values = read_xlsx(run_root / run_id, args.source_model)
        if values is None:
            values = {}
        source_prefix = MODEL_COLUMNS[args.source_model]
        row["WB_TR"] = values.get(f"{source_prefix}_TR", "NA")
        row["WB_IR"] = values.get(f"{source_prefix}_IR", "NA")
        for target in TARGET_COLUMNS:
            row[f"{target}_TR"] = values.get(f"{target}_TR", "NA")
            row[f"{target}_IR"] = values.get(f"{target}_IR", "NA")
        tr_vals = [values[f"{target}_TR"] for target in TARGET_COLUMNS if f"{target}_TR" in values]
        ir_vals = [values[f"{target}_IR"] for target in TARGET_COLUMNS if f"{target}_IR" in values]
        row["BB_TR"] = round(sum(tr_vals) / len(tr_vals), 2) if tr_vals else "NA"
        row["BB_IR"] = round(sum(ir_vals) / len(ir_vals), 2) if ir_vals else "NA"
        grouped.setdefault(group, []).append(row)

    output_paths = {
        "main_ablation": summary_root / "ablation" / "main_ablation.csv",
        "negative_strategy": summary_root / "ablation" / "negative_strategy.csv",
        "mask_ratio": summary_root / "ablation" / "mask_ratio.csv",
        "gradient_ablation": summary_root / "ablation" / "gradient_ablation.csv",
    }
    for group, rows in grouped.items():
        path = output_paths[group]
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(path)


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--phase", choices=["first_priority"], default="first_priority")
    parser.add_argument("--only_summarize", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    specs = first_priority_specs(args)
    if args.num_workers < 1:
        raise ValueError("--num_workers must be >= 1")
    if args.worker_index < 0 or args.worker_index >= args.num_workers:
        raise ValueError("--worker_index must be in [0, num_workers)")
    selected_specs = [spec for idx, spec in enumerate(specs) if idx % args.num_workers == args.worker_index]
    if not args.only_summarize:
        for _, name, run_id, flags, _ in selected_specs:
            print(f"Running {name} -> {run_id}", flush=True)
            code = run_experiment(args, run_id, flags, seed=args.seed)
            if code != 0:
                print(f"Run failed with code {code}: {run_id}", file=sys.stderr, flush=True)
    summarize(args, specs)


if __name__ == "__main__":
    main()
