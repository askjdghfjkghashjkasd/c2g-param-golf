"""Train one configuration and write a reproducible result record.

Usage:
    python src/train.py --tag E0_baseline --ctx 8 --d 8 --hidden 64 \
        --steps 2000 --batch 128 --lr 0.01 --schedule const [--dropout 0.1] [--wd 1e-4] [--tie]

Every run writes results/<tag>.json with the exact config, parameter count, the
loss curve, val BPC and wall-clock time, so a reviewer can rerun the same command.
"""
import argparse
import json
import os
import time

import numpy as np

from data import build_vocab, encode, eval_loss_bpc, load_text, sample_batch, split_ids
from model import CharMLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def lr_at(step, total, base, schedule):
    if schedule == "const":
        return base
    if schedule == "cosine":
        return base * 0.5 * (1.0 + np.cos(np.pi * step / max(1, total)))
    if schedule == "warmup_cosine":
        warm = max(1, total // 20)
        if step < warm:
            return base * (step + 1) / warm
        prog = (step - warm) / max(1, total - warm)
        return base * 0.5 * (1.0 + np.cos(np.pi * prog))
    raise ValueError(schedule)


def run(cfg):
    text = load_text()
    stoi, itos = build_vocab(text)
    ids = encode(text, stoi)
    train_ids, val_ids = split_ids(ids, 0.1)

    model = CharMLM(len(stoi), cfg["ctx"], cfg["d"], cfg["hidden"], seed=cfg["seed"],
                    dropout=cfg["dropout"], wd=cfg["wd"], tie=cfg["tie"])
    rng = np.random.default_rng(cfg["seed"] + 1)

    curve, t0 = [], time.time()
    for step in range(cfg["steps"]):
        X, Y = sample_batch(train_ids, cfg["ctx"], cfg["batch"], rng)
        loss, grads = model.loss_and_grads(X, Y, train=True)
        model.adam_step(grads, lr_at(step, cfg["steps"], cfg["lr"], cfg["schedule"]))
        if step % 100 == 0 or step == cfg["steps"] - 1:
            curve.append({"step": step, "train_bpc": round(loss / np.log(2.0), 4)})
    wall = time.time() - t0

    val_loss, val_bpc = eval_loss_bpc(model, val_ids)
    train_loss, train_bpc = eval_loss_bpc(model, train_ids, max_windows=256)

    rec = {
        "tag": cfg["tag"],
        "config": cfg,
        "n_params": model.n_params,
        "vocab": len(stoi),
        "val_loss": round(val_loss, 4),
        "val_bpc": round(val_bpc, 4),
        "train_bpc_eval": round(train_bpc, 4),
        "gap_bpc": round(val_bpc - train_bpc, 4),
        "wall_seconds": round(wall, 2),
        "steps_per_second": round(cfg["steps"] / wall, 2),
        "curve": curve,
        "command": "python src/train.py " + " ".join(
            f"--{k} {v}" for k, v in cfg.items() if k != "tag"
        ) + f" --tag {cfg['tag']}",
    }
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{cfg['tag']}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=2)
    return rec


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--ctx", type=int, default=8)
    p.add_argument("--d", type=int, default=8)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--schedule", default="const", choices=["const", "cosine", "warmup_cosine"])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--tie", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse()
    rec = run(vars(a))
    print(json.dumps({k: rec[k] for k in ("tag", "n_params", "val_bpc", "gap_bpc", "wall_seconds")},
                     ensure_ascii=False))
