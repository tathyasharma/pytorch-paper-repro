"""Train a small transformer on modular division and log when it generalizes.

Example:
    python train.py --name wd1_frac50_seed0 --train-frac 0.5 --weight-decay 1 --seed 0
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import Transformer

P = 97  # the prime used in the paper
OP, EQUALS = P, P + 1  # two extra token ids, after the residues 0..96
VOCAB_SIZE = P + 2


# ---------------------------------------------------------------- data

def division_table(p=P):
    """Every equation x / y = c (mod p) with y != 0.

    Returns inputs of shape (p*(p-1), 4) holding <x> <op> <y> <=>, and the answers c.
    Division is built backwards: c / y being x means x = c * y, so no inverse is needed.
    """
    y = torch.arange(1, p).repeat_interleave(p)
    c = torch.arange(p).repeat(p - 1)
    x = (c * y) % p
    inputs = torch.stack([x, torch.full_like(x, p), y, torch.full_like(x, p + 1)], dim=1)
    return inputs, c


def split(inputs, answers, train_frac, seed):
    """Random disjoint train / validation split, fixed by the seed."""
    order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(seed))
    cut = round(train_frac * len(inputs))
    train, val = order[:cut], order[cut:]
    return (inputs[train], answers[train]), (inputs[val], answers[val])


def minibatches(data, batch_size, generator):
    """Endless minibatches; reshuffles after each pass over the training set."""
    inputs, answers = data
    while True:
        order = torch.randperm(len(inputs), generator=generator)
        for start in range(0, len(inputs) - batch_size + 1, batch_size):
            index = order[start : start + batch_size]
            yield inputs[index], answers[index]


# ---------------------------------------------------------------- training

@torch.no_grad()
def evaluate(model, data):
    """Mean loss and accuracy on the answer token over a whole split."""
    inputs, answers = data
    model.eval()
    loss, correct = 0.0, 0
    for x, c in zip(inputs.split(2048), answers.split(2048)):
        logits = model(x)[:, -1]  # prediction made at "=", i.e. for the answer
        loss += F.cross_entropy(logits, c, reduction="sum").item()
        correct += (logits.argmax(-1) == c).sum().item()
    model.train()
    return loss / len(inputs), correct / len(inputs)


def next_eval(step):
    """Evaluation steps grow by 5%, since the effect is spread over a log scale."""
    return max(step + 1, int(step * 1.05))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)  # tiny decayed weights are slow on CPU otherwise

    train_set, val_set = split(*division_table(), args.train_frac, args.seed)
    batch_size = min(512, len(train_set[0]) // 2)  # rule from the paper
    batches = minibatches(train_set, batch_size, torch.Generator().manual_seed(args.seed))

    model = Transformer(VOCAB_SIZE)
    # With weight_decay=0, AdamW is exactly Adam.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.weight_decay
    )
    warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / 10))

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    rows, passed, eval_at, started = [], 0, 1, time.time()

    for step in range(1, args.steps + 1):
        x, c = next(batches)
        loss = F.cross_entropy(model(x)[:, -1], c)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        warmup.step()

        if step == eval_at or step == args.steps:
            eval_at = next_eval(step)
            train_loss, train_acc = evaluate(model, train_set)
            val_loss, val_acc = evaluate(model, val_set)
            rows.append([step, train_loss, train_acc, val_loss, val_acc])
            if len(rows) % 10 == 0:
                save(out, args, model, rows, time.time() - started)
                print(f"{args.name} step {step:>7}  train {train_acc:6.1%}  val {val_acc:6.1%}", flush=True)
            # Stop early only after validation has held at 99% for several evaluations.
            passed = passed + 1 if val_acc >= 0.99 else 0
            if passed == args.patience:
                break

    save(out, args, model, rows, time.time() - started)
    print(f"{args.name} finished at step {step}: train {train_acc:.2%}, val {val_acc:.2%}", flush=True)


def save(out, args, model, rows, seconds):
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writerows([r[0], *(f"{v:.6g}" for v in r[1:])] for r in rows)
    config = {**vars(args), "last_step": rows[-1][0], "seconds": round(seconds)}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    torch.save(model.state_dict(), out / "model.pt")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="folder name for this run")
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=100_000, help="maximum updates")
    parser.add_argument("--patience", type=int, default=5, help="evaluations at >=99%% val before stopping")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="results")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
