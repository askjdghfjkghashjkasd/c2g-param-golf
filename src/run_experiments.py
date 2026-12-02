"""Run the whole ablation ladder and emit a leaderboard.

The ladder is intentionally cumulative: each row adds exactly ONE change to the
previous row, so the delta in val BPC can be attributed to that change.

Usage: python src/run_experiments.py [--steps 2000]
"""
import argparse
import json
import os

from train import RESULTS, run

BASE = dict(ctx=8, d=8, hidden=64, steps=2000, batch=128, lr=0.01,
            dropout=0.0, wd=0.0, schedule="const", seed=1337, tie=False)

LADDER = [
    ("E0_baseline", {}),
    ("E1_ctx16", dict(ctx=16)),
    ("E2_hidden128", dict(hidden=128)),
    ("E3_dropout_wd", dict(dropout=0.1, wd=1e-4)),
    ("E4_cosine", dict(schedule="warmup_cosine")),
    ("E5_bigger_batch", dict(batch=256, lr=0.02)),
    ("E6_golf_tied", dict(hidden=8, tie=True, dropout=0.0, wd=0.0)),
    ("E7_golf_tied_reg", dict(hidden=8, tie=True, dropout=0.1, wd=1e-4)),
    ("E8_golf_mid", dict(ctx=16, d=16, hidden=16, tie=True, dropout=0.1, wd=1e-4)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="override steps for all runs")
    args = ap.parse_args()

    records = []
    for tag, override in LADDER:
        cfg = dict(BASE)
        cfg.update(override)
        if args.steps:
            cfg["steps"] = args.steps
        cfg["tag"] = tag
        rec = run(cfg)
        records.append(rec)
        print(f"{tag:20s} params={rec['n_params']:>7d} val_bpc={rec['val_bpc']:.4f} "
              f"gap={rec['gap_bpc']:+.3f} time={rec['wall_seconds']}s", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "leaderboard.json"), "w", encoding="utf-8") as fh:
        json.dump([{k: r[k] for k in ("tag", "n_params", "val_bpc", "gap_bpc",
                                     "wall_seconds", "config")} for r in records],
                  fh, ensure_ascii=False, indent=2)

    # Golf score: lowest params among runs that reached the target line.
    TARGET_BPC = 2.30
    qual = [r for r in records if r["val_bpc"] <= TARGET_BPC]
    best = min(qual, key=lambda r: r["n_params"]) if qual else None
    print("\nTARGET_BPC =", TARGET_BPC)
    print("golf winner:", (best["tag"], best["n_params"], best["val_bpc"]) if best else "none reached target")
    print("best_bpc_any:", min(records, key=lambda r: r["val_bpc"])["tag"])


if __name__ == "__main__":
    main()
