"""Re-score saved checkpoints and turn the training logs into a table and a figure.

    python eval.py            # re-score every checkpoint, then write the summary
    python eval.py --no-ckpt  # only use the committed logs (no checkpoints needed)
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import Transformer
from train import VOCAB_SIZE, division_table, evaluate, split


def first_step_at(rows, column, threshold=0.99):
    """First logged step where `column` reaches the threshold, or None if it never does."""
    return next((int(r["step"]) for r in rows if r[column] >= threshold), None)


def load_run(folder):
    """Read a run. config.json is local only, so a fresh clone uses the folder name."""
    with open(folder / "metrics.csv", newline="") as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if (folder / "config.json").exists():
        return json.loads((folder / "config.json").read_text()), rows
    match = re.fullmatch(r"wd(\d+)_frac(\d+)_seed(\d+)", folder.name)
    if not match:
        raise ValueError(f"{folder.name}: no config.json and the name is not wd<W>_frac<F>_seed<S>")
    decay, percent, seed = map(int, match.groups())
    return {"weight_decay": float(decay), "train_frac": percent / 100, "seed": seed,
            "last_step": int(rows[-1]["step"]), "seconds": None}, rows


def rescore(folder, config):
    """Rebuild the split from the seed and score the checkpoint from scratch."""
    model = Transformer(VOCAB_SIZE)
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    train_set, val_set = split(*division_table(), config["train_frac"], config["seed"])
    return evaluate(model, train_set)[1], evaluate(model, val_set)[1]


def summarize(folder, use_checkpoint=True):
    config, rows = load_run(folder)
    result = {
        "run": folder.name,
        "train_frac": config["train_frac"],
        "weight_decay": config["weight_decay"],
        "seed": config["seed"],
        "last_step": config["last_step"],
        "train99_step": first_step_at(rows, "train_acc"),
        "val99_step": first_step_at(rows, "val_acc"),
        "best_val_acc": max(r["val_acc"] for r in rows),
        "final_val_acc": rows[-1]["val_acc"],
        "minutes": round(config["seconds"] / 60, 1) if config["seconds"] else None,
    }
    if use_checkpoint and (folder / "model.pt").exists():
        _, val_acc = rescore(folder, config)
        if abs(val_acc - result["final_val_acc"]) > 1e-3:
            raise RuntimeError(f"{folder.name}: checkpoint gives {val_acc:.4f}, log says {result['final_val_acc']:.4f}")
        result["checkpoint_verified"] = True
    return result


def plot(folders, summary, path):
    """Left: accuracy curves at 50% data. Right: steps to 99% validation vs data fraction."""
    fig, (curves, sweep) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {1.0: "#2a78d6", 0.0: "#c8502d"}
    names = {1.0: "AdamW, weight decay 1", 0.0: "Adam, no weight decay"}

    for folder, result in zip(folders, summary):
        if result["train_frac"] != 0.5 or result["seed"] != 0 or result["weight_decay"] not in colors:
            continue
        _, rows = load_run(folder)
        steps, color = [r["step"] for r in rows], colors[result["weight_decay"]]
        label = names[result["weight_decay"]]
        curves.plot(steps, [100 * r["train_acc"] for r in rows], "--", color=color, lw=1.3, label=f"train ({label})")
        curves.plot(steps, [100 * r["val_acc"] for r in rows], color=color, lw=2, label=f"validation ({label})")
    curves.set(xscale="log", xlabel="Optimization steps", ylabel="Accuracy (%)",
               title="x / y mod 97, 50% of equations for training")
    curves.legend(fontsize=8, frameon=False)

    decayed = [r for r in summary if r["weight_decay"] == 1.0]
    reached = [r for r in decayed if r["val99_step"]]
    missed = [r for r in decayed if not r["val99_step"]]
    sweep.scatter([100 * r["train_frac"] for r in reached], [r["val99_step"] for r in reached],
                  color=colors[1.0], label="reached 99%")
    if missed:
        sweep.scatter([100 * r["train_frac"] for r in missed], [r["last_step"] for r in missed],
                      marker="^", color=colors[0.0], label="stopped before 99%")
    sweep.set(yscale="log", xlabel="Training data (%)", ylabel="Steps to 99% validation accuracy",
              title="Less data, longer wait (weight decay 1)")
    sweep.legend(fontsize=8, frameon=False)

    for axis in (curves, sweep):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results")
    parser.add_argument("--no-ckpt", action="store_true", help="skip re-scoring checkpoints")
    args = parser.parse_args()

    root = Path(args.results)
    folders = sorted(p.parent for p in root.glob("*/metrics.csv"))
    if not folders:
        raise SystemExit(f"No runs found in {root}/. Run train.py first.")
    summary = [summarize(folder, not args.no_ckpt) for folder in folders]

    print(f"{'run':<24}{'train>=99%':>12}{'val>=99%':>12}{'best val':>10}{'last step':>11}{'verified':>10}")
    for r in summary:
        print(f"{r['run']:<24}{r['train99_step'] or '-':>12}{r['val99_step'] or '-':>12}"
              f"{r['best_val_acc']:>10.2%}{r['last_step']:>11}{str(r.get('checkpoint_verified', False)):>10}")
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(folders, summary, root / "grokking.png")


if __name__ == "__main__":
    main()
