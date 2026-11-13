"""Workstream B.3: trajectory retrieval (nearest training nights so far).

Run from the repo root (needs full_table_psg.npz):

    python Track3/validate_retrieval.py                       # default config
    python Track3/validate_retrieval.py --configs "k=128,d=24,tw=1;k=256,d=16,tw=2"

No network. At every window the night so far is summarised by a descriptor:
the scaled per-window features (same inputs as the best feature GRU) and
their causal exponential averages over several time scales (how the night
got here), reduced by a projection fitted on the training nights, plus
elapsed time. The K nearest descriptors among all pre-onset windows of the
TRAINING nights give a distribution over remaining time (their own
remaining times, kernel-weighted), and the prediction is the one that
minimises the expected W-bMAE under it (sweep_gru.dist_decision).

Causal: a descriptor uses only the current and past windows of its night.
Scaler, projection and the neighbour bank come from the training rows of
each split only. Same splits, scoring and saved format as sweep_gru.py, so
the output is a blend_oof.py member.

Config keys:
  k=128    neighbours
  d=24     projection size
  proj=pca | sup (sup: ridge regression of the features onto soft bins of
           the remaining time; distances are then taken between predicted
           bin profiles, i.e. a metric learned from the training nights)
  tw=1.0   weight of elapsed time in the distance (0 = ignore)
  taus=30+120+600   time scales (s) of the causal averages ("" = none)
  dmode=0  1: also add (current - slowest average), the change vs the night
"""

import argparse
import os
import time

import numpy as np
import torch
from scipy.signal import lfilter

from validate import wbmae  # noqa: F401,E402 (sets sys.path)
from sweep_gru import (N_DIST, ORD_STEP, _load, _splits, bin_mae,  # noqa: E402
                       dist_decision, make_inputs, score)
from physio_gbm import CAP_S  # noqa: E402

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
COLS = "fm+post+sem+blink+psg_p"
DEFAULTS = dict(k=128, d=24, proj="pca", tw=1.0, taus="30+120+600", dmode=0)


def parse_config(s):
    cfg = dict(DEFAULTS)
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=")
        cfg[k] = type(DEFAULTS[k])(v)
    return cfg


def config_name(cfg):
    diff = [f"{k}={cfg[k]}" for k in DEFAULTS if cfg[k] != DEFAULTS[k]]
    return "retr_" + (",".join(diff) or "default")


def descriptors(F, rec, t, cfg):
    """Causal multi-scale summary of each night so far. F (rows, feats) is
    already scaled; rows of a night are in time order after sorting by t."""
    taus = [float(x) for x in cfg["taus"].split("+") if x]
    out = [F] + [np.zeros_like(F) for _ in taus]
    order = np.lexsort((t, rec))
    cuts = np.flatnonzero(np.diff(rec[order])) + 1
    for idx in np.split(order, cuts):
        x = F[idx]
        for j, tau in enumerate(taus):
            a = 1.0 - np.exp(-5.0 / tau)
            # EMA started at the first window: y0 = x0
            y, _ = lfilter([a], [1.0, a - 1.0], x, axis=0,
                           zi=((1.0 - a) * x[:1]))
            out[1 + j][idx] = y
    if cfg["dmode"] and taus:
        out.append(F - out[-1])
    return np.concatenate(out, 1).astype(np.float32)


def soft_bins(y):
    """Smooth targets for the supervised projection: 8 overlapping bumps
    over remaining time, denser near onset."""
    c = torch.tensor([0.0, 20.0, 45.0, 90.0, 160.0, 280.0, 430.0, 600.0])
    w = torch.tensor([15.0, 15.0, 25.0, 40.0, 60.0, 90.0, 120.0, 120.0])
    return torch.exp(-0.5 * ((y[:, None] - c) / w) ** 2)


def run_split(D, tfeat, y, tr, te, cfg, device):
    """Predictions for rows te from the bank of training rows tr."""
    Dt = torch.from_numpy(D).to(device)
    mu = Dt[tr].mean(0, keepdim=True)
    A, Bq = Dt[tr] - mu, Dt[te] - mu
    if cfg["proj"] == "pca":
        cov = (A.T @ A) / len(A)
        ev, V = torch.linalg.eigh(cov.double())
        V = V[:, -cfg["d"]:].float()
        A, Bq = A @ V, Bq @ V
    else:                                # ridge onto soft bins of the target
        T = soft_bins(torch.from_numpy(y[tr])).to(device)
        T = T - T.mean(0, keepdim=True)
        G = (A.T @ A).double() + 1e-2 * len(A) * torch.eye(
            A.shape[1], device=device, dtype=torch.float64)
        W = torch.linalg.solve(G, (A.T @ T).double()).float()
        A, Bq = A @ W, Bq @ W
    s = A.std(0, keepdim=True).clamp(min=1e-6)       # equal say per axis
    A, Bq = A / s, Bq / s
    if cfg["tw"] > 0:                    # elapsed time as one more axis
        tt = torch.from_numpy(tfeat).to(device)
        ts = tt[tr].std().clamp(min=1e-6)
        scale = cfg["tw"] * (A.shape[1] ** 0.5)      # tw=1: as much as the rest
        A = torch.cat([A, scale * tt[tr, None] / ts], 1)
        Bq = torch.cat([Bq, scale * tt[te, None] / ts], 1)
    lab = torch.clamp(torch.round(torch.from_numpy(y[tr]) / ORD_STEP), 0,
                      N_DIST - 1).long().to(device)
    k = cfg["k"]
    prob = torch.zeros(len(te), N_DIST, device=device)
    for b in range(0, len(te), 4096):
        d = torch.cdist(Bq[b:b + 4096], A)
        dk, ik = d.topk(k, dim=1, largest=False)
        w = (1.0 - (dk / dk[:, -1:].clamp(min=1e-6)) ** 2).clamp(min=0.02)
        prob[b:b + 4096].scatter_add_(1, lab[ik], w)
    prob = (prob / prob.sum(1, keepdim=True)).cpu()
    elapsed = torch.from_numpy(tfeat[te]) * 1500.0
    return dist_decision(prob, elapsed).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="tracks/sleep_onset/outputs/sweeps")
    args = ap.parse_args()
    cfgs = [parse_config(s) for s in args.configs.split(";")]

    X, y, rec, sub, _, names, post = _load(TABLE)
    y32 = np.clip(y, 0, CAP_S).astype(np.float32)
    pre = ~post
    pos = np.cumsum(pre) - 1
    splits = list(range(5)) + ["seen"]
    parts = [_splits(TABLE, sub, rec, s) for s in splits]
    seen_te = parts[-1][1][pre[parts[-1][1]]]
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(cfgs)} configs | {args.device}")
    print(f"{'config':<44}{'unseen':>8}{'seen':>8}{'FINAL':>8}"
          "   bin MAE unseen | seen")
    t0 = time.time()
    cache = {}
    for cfg in cfgs:
        un = np.zeros(len(y), np.float32)
        for s, (tr, te) in zip(splits, parts):
            tr, te = tr[pre[tr]], te[pre[te]]    # bank and queries: pre-onset
            key = (s, cfg["taus"], cfg["dmode"])
            if key not in cache:                 # scaler: training rows only
                inp = make_inputs(X, tr, "now", COLS, names)
                cache[key] = (descriptors(inp[:, :-2], rec, X[:, 0], cfg),
                              inp[:, -1].copy())
            D, tfeat = cache[key]
            p = run_split(D, tfeat, y32, tr, te, cfg, args.device)
            if s == "seen":
                sn = p
            else:
                un[te] = p
        yp, rp = y32[pre], rec[pre]
        u, sc, f = score(yp, rp, un[pre], pos[seen_te], sn)
        bu = bin_mae(yp, un[pre], rp)
        bs = bin_mae(y32[seen_te], sn, rec[seen_te])
        name = config_name(cfg)
        print(f"{name[:42]:<44}{u:>8.1f}{sc:>8.1f}{f:>8.1f}   "
              + " ".join(f"{v:5.1f}" for v in bu) + " | "
              + " ".join(f"{v:5.1f}" for v in bs)
              + f"   ({time.time() - t0:.0f} s)", flush=True)
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(os.path.join(args.out, name + ".npz"),
                            unseen=un[pre][None], seen=sn[None],
                            seen_te=pos[seen_te])


if __name__ == "__main__":
    main()
