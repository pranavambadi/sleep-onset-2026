"""RALF-style reliability-gated blend of hc10cv's members (PhysioWave-T,

    python Track3/gate_oof.py

arXiv 2611.08969, Sec. 4.3), on saved out-of-fold cut-stream predictions.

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
print("quality columns:", QN)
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
        u.append(d["unseen"].reshape(-1, len(rec)).mean(0))
        s.append(d["seen"].mean(0))
        idx = d["seen_te"]
    return np.stack(u, 1), np.stack(s, 1), idx


def inputs(P, rows, c):
    g, k = P[:, :6].mean(1), P[:, 6:].mean(1)
    el = 5.0 * (pos[rows] - c // 5 + 1)
    return np.column_stack([Q0[rows], np.abs(g - k)[:, None] / 100.0,
                            np.log1p(el / 60.0)[:, None] / 3]).astype(np.float32)


def fit(kind, Z, P, yy, rr, seed=0):
    torch.manual_seed(seed)
    Z, P = torch.as_tensor(Z), torch.as_tensor(P, dtype=torch.float32)
    yt = torch.as_tensor(yy, dtype=torch.float32)
    w = torch.as_tensor(metric_weights(yy, rr), dtype=torch.float32)
    k = 1 if kind == "two" else P.shape[1]
    W = torch.zeros(Z.shape[1], k, requires_grad=True)
    b = torch.zeros(k, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.02)
    for _ in range(400):
        p = apply(kind, W, b, Z, P)
        loss = (w * (p - yt).abs()).sum() / w.sum() + 1e-3 * (W ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


def apply(kind, W, b, Z, P):
    Z, P = torch.as_tensor(Z), torch.as_tensor(P, dtype=torch.float32)
    if kind == "two":
        g = torch.sigmoid(Z @ W + b)[:, 0]
        return g * P[:, :6].mean(1) + (1 - g) * P[:, 6:].mean(1)
    a = torch.softmax(Z @ W + b, 1)
    return (a * P).sum(1)


U3, S3, idx = load(300)
ok3 = np.isfinite(U3).all(1)
splits = unseen_splits(sub, 5)
seen_nights = np.unique(rec[idx])
res = {}
for kind in ("two", "ten"):
    models_u = []
    for tr, te in splits:
        m = np.zeros(len(rec), bool)
        m[tr] = True
        m &= ok3
        r = np.flatnonzero(m)
        models_u.append((te, fit(kind, inputs(U3[r], r, 300), U3[r], y[r],
                                 rec[r])))
    m = ok3 & ~np.isin(rec, seen_nights)
    r = np.flatnonzero(m)
    model_s = fit(kind, inputs(U3[r], r, 300), U3[r], y[r], rec[r])
    for c in (120, 300, 600):
        U, S, idx = load(c)
        ok_u, ok_s = np.isfinite(U).all(1), np.isfinite(S).all(1)
        pu = np.full(len(rec), np.nan)
        for te, (W, b) in models_u:
            r = te[ok_u[te]]
            pu[r] = apply(kind, W, b, inputs(U[r], r, c), U[r]).numpy()
        rs = np.flatnonzero(ok_s)
        ps = apply(kind, *model_s, inputs(S[rs], idx[rs], c), S[rs]).numpy()
        base_u = wbmae(y[ok_u], np.clip(U[ok_u].mean(1), 0, 600), rec[ok_u])
        base_s = wbmae(y[idx][rs], np.clip(S[rs].mean(1), 0, 600), rec[idx][rs])
        gu = wbmae(y[ok_u], np.clip(pu[ok_u], 0, 600), rec[ok_u])
        gs = wbmae(y[idx][rs], np.clip(ps, 0, 600), rec[idx][rs])
        print(f"{kind} cut {c}: equal-weight {(base_u + base_s) / 2:.2f} "
              f"({base_u:.1f}/{base_s:.1f})  gated {(gu + gs) / 2:.2f} "
              f"({gu:.1f}/{gs:.1f})", flush=True)
