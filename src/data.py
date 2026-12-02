"""Deterministic corpus + vocabulary utilities for the char-level LM.

Corpus is committed in data/tinyshakespeare.txt so every run sees identical bytes.
Splits are contiguous (not shuffled) to avoid information leakage across the
train/val boundary, which is the usual way people accidentally "win" a BPC race.
"""
import os

import numpy as np

CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tinyshakespeare.txt")


def load_text(path=CORPUS):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    return np.array([stoi[c] for c in text], dtype=np.int32)


def split_ids(ids, val_frac=0.1):
    cut = int(len(ids) * (1.0 - val_frac))
    return ids[:cut], ids[cut:]


def sample_batch(ids, ctx, batch, rng):
    """Random contiguous windows; the target is the char right after the window."""
    starts = rng.integers(0, len(ids) - ctx - 1, size=batch)
    X = np.stack([ids[s:s + ctx] for s in starts])
    Y = np.array([ids[s + ctx] for s in starts], dtype=np.int64)
    return X, Y


def eval_loss_bpc(model, ids, max_windows=400, batch=256):
    """Fixed, non-overlapping-ish evaluation: samples `max_windows` windows from a
    fixed seed so every checkpoint is scored on exactly the same tokens."""
    rng = np.random.default_rng(20260401)
    total, count = 0.0, 0
    for _ in range(max_windows // batch):
        X, Y = sample_batch(ids, model.C, batch, rng)
        probs, _ = model.forward(X, train=False)
        p = probs[np.arange(len(Y)), Y]
        total += float(-np.log(p + 1e-12).sum())
        count += len(Y)
    loss = total / count
    return loss, loss / np.log(2.0)
