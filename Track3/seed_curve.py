"""Seed curve of the hc10cv blend, on saved out-of-fold cut-stream predictions.

    python Track3/seed_curve.py

Scores the ten-member blend with every subset of 1, 2 or 3 of each member's
seeds (the same subset for all members), at head cuts of 120 / 300 / 600 s.
The seed-noise part of the score falls as 1/n, so FINAL(n) ~ a + b / n.

Gate inputs per window (causal, per-window only): signal-quality columns of
the window, |GRU mean - CNN mean|, log elapsed time since the cut.
  two:  p = g * GRU-mean + (1 - g) * CNN-mean, g = sigmoid(q . a + b)
  ten:  p = softmax(Q W + c) . members (per-window weights on all 10)
Fitted with metric-weighted L1 on cut-300 predictions; scored at 120/300/600.
Unseen: 5 sleeper-grouped folds. Seen: fitted on the unseen OOF rows of the
nights that are not seen-test nights, applied to the seen predictions.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "Track3")
from validate import unseen_splits, wbmae  # noqa: E402
from physio_gbm import metric_weights  # noqa: E402

DIR = "tracks/sleep_onset/outputs/sweeps"
G = "tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0"
V = "tgt=dist,cols=fm+post+sem+blink+psg_p+cv,aux=1.0,hc=300.0,cm=2"
F = [f"h=256,do=0.35,{V}__full", f"h=256,L=2,do=0.35,{V}__full",
     f"h=384,do=0.4,{V}__full",
     f"h=256,do=0.35,{G},nsp=2.0,hc=300.0,cm=2__full",
     f"h=256,L=2,do=0.35,{G},nsp=2.0,hc=300.0,cm=2__full",
     f"h=384,do=0.4,{G},nsp=2.0,hc=300.0,cm=2__full",
     "hc_hmc_600_bn", "hc_boas_600_bn", "hc_hmc_base", "hc_boas_base"]
t = np.load("tracks/sleep_onset/data/full_table_psg.npz")
pre = ~t["post"]
names = [str(n) for n in t["names"]]
y = np.clip(t["y"][pre].astype(float), 0, 600)
rec, sub = t["recording"][pre], t["subject"][pre]
X = t["X"][pre]
QN = ["n_valid_channels", "post_log_linelength", "front_log_linelength",
      "frontal_big_frac", "heog_lowpow", "frontal_lowpow"]
QN += [n for n in names if ("logpow_high" in n or "log_std" in n) and n.startswith(
    ("post_", "front_"))]
#print("quality columns:", QN)
Q0 = X[:, [names.index(n) for n in QN]].astype(np.float32)
med = np.nanmedian(Q0, 0)
iqr = np.nanpercentile(Q0, 75, 0) - np.nanpercentile(Q0, 25, 0)
Q0 = np.clip(np.nan_to_num((Q0 - med) / np.where(iqr > 0, iqr, 1)), -5, 5)
pos = np.zeros(len(rec), int)
for r in np.unique(rec):
    m = rec == r
    pos[m] = np.arange(m.sum())


def load(c):
    u, s, idx = [], [], None
    for f in F:
        d = np.load(os.path.join(DIR, f"{f}__cut{c}.npz"))
        u.append(d["unseen"].reshape(-1, len(rec)))
        s.append(d["seen"].reshape(-1, d["seen"].shape[-1]))
        idx = d["seen_te"]
    return u, s, idx
from itertools import combinations

for c in (120, 300, 600):
    U, S, idx = load(c)
    print(f"cut {c}: seeds per member", [u.shape[0] for u in U], flush=True)
    for n in (1, 2, 3):
        res = []
        for sub_ in combinations(range(3), n):
            pu = np.stack([u[list(sub_)].mean(0) for u in U], 1)
            ps = np.stack([s[list(sub_)].mean(0) for s in S], 1)
            ok_u, ok_s = np.isfinite(pu).all(1), np.isfinite(ps).all(1)
            a = wbmae(y[ok_u], np.clip(pu[ok_u].mean(1), 0, 600), rec[ok_u])
            b = wbmae(y[idx][ok_s], np.clip(ps[ok_s].mean(1), 0, 600), rec[idx][ok_s])
            res.append(((a + b) / 2, a, b))
        r = np.array(res)
        print(f"  {n} seeds: FINAL {r[:,0].mean():.3f} (sd over subsets {r[:,0].std():.3f})  unseen {r[:,1].mean():.2f} seen {r[:,2].mean():.2f}", flush=True)
