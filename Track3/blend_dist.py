"""Combine and calibrate the distributional GRUs at the distribution level.

Run from the repo root after `sweep_gru.py --save-prob` (review items B3/C3):

    python Track3/blend_dist.py

Today each seed's distribution is turned into seconds (metric-optimal
decision) and the seconds are averaged. This script scores, on the saved
out-of-fold distributions:

  seconds   mean of the per-seed decisions (what Nocturne does)
  pooled    one decision on the mean distribution (seeds, then members)
  tuned     pooled, with a temperature (p ** (1 / tau), renormalised) and
            the assumed excess of the ">= 600 s" class chosen out of fold:
            for the unseen score on the other 4/5 of the sleepers, for the
            seen score on the nights that are not seen-test nights

and the five-member blend with each version of the GRU part.
"""

import argparse
import os

import numpy as np
import torch

from validate import unseen_splits, wbmae  # noqa: E402 (sets sys.path)
from sweep_gru import dist_decision  # noqa: E402
from blend_oof import DIR, MEMBERS, TABLE, load_member  # noqa: E402
from physio_gbm import CAP_S  # noqa: E402

TAUS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.6, 2.0)
EXCESS = (0.0, 75.0, 150.0, 300.0)


def decide(prob, elapsed, tau=1.0, excess=150.0):
    """prob (..., rows, 121) float -> seconds (..., rows)."""
    p = torch.as_tensor(np.asarray(prob, np.float32))
    if tau != 1.0:
        p = p.clamp(min=1e-8) ** (1.0 / tau)
    p = p / p.sum(-1, keepdim=True)
    e = torch.as_tensor(elapsed, dtype=torch.float32).expand(p.shape[:-1])
    return dist_decision(p, e, excess=excess).numpy()


def best(prob, elapsed, y, rec):
    """(tau, excess) with the lowest W-bMAE on these rows."""
    grid = [(wbmae(y, decide(prob, elapsed, t, x), rec), t, x)
            for t in TAUS for x in EXCESS]
    return min(grid)[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="dist256,dist256L2,dist384")
    ap.add_argument("--cnn", default="cnn_hmc,cnn_boas")
    args = ap.parse_args()
    t = np.load(TABLE)
    pre = ~t["post"]
    y = np.clip(t["y"][pre].astype(np.float32), 0, CAP_S)
    rec, sub = t["recording"][pre], t["subject"][pre]
    el = t["X"][pre, 0].astype(np.float32)

    names = args.use.split(",")
    U, S, seen_te = [], [], None
    for n in names:                      # (seeds, rows, 121)
        d = np.load(os.path.join(DIR, MEMBERS[n][0] + "__prob.npz"))
        U.append(d["unseen"].astype(np.float32))
        S.append(d["seen"].astype(np.float32))
        seen_te = d["seen_te"]
    ys, rs, es = y[seen_te], rec[seen_te], el[seen_te]

    def report(label, u, s):
        a, b = wbmae(y, u, rec), wbmae(ys, s, rs)
        print(f"{label:<34}{a:>8.2f}{b:>8.2f}{(a + b) / 2:>8.2f}")
        return u, s

    def tuned(Pu, Ps):
        u = np.zeros(len(y), np.float32)
        picks = []
        for tr, te in unseen_splits(sub, 5):
            tau, x = best(Pu[tr], el[tr], y[tr], rec[tr])
            picks.append((tau, x))
            u[te] = decide(Pu[te], el[te], tau, x)
        other = np.ones(len(y), bool)
        other[seen_te] = False
        tau, x = best(Pu[other], el[other], y[other], rec[other])
        return u, decide(Ps, es, tau, x), picks + [(tau, x)]

    print(f"{'GRU part':<34}{'unseen':>8}{'seen':>8}{'FINAL':>8}")
    sec_u, sec_s, pool_u, pool_s = [], [], [], []
    for n, u, s in zip(names, U, S):
        a = report(f"{n}: seconds (now)", decide(u, el).mean(0),
                   decide(s, es).mean(0))
        b = report(f"{n}: pooled over seeds", decide(u.mean(0), el),
                   decide(s.mean(0), es))
        sec_u.append(a[0]), sec_s.append(a[1])
        pool_u.append(u.mean(0)), pool_s.append(s.mean(0))
    Pu, Ps = np.mean(pool_u, 0), np.mean(pool_s, 0)
    g_sec = report("all: seconds (now)", np.mean(sec_u, 0), np.mean(sec_s, 0))
    g_pool = report("all: pooled", decide(Pu, el), decide(Ps, es))
    tu, ts, picks = tuned(Pu, Ps)
    g_tun = report("all: pooled, tuned out of fold", tu, ts)
    print("  (tau, excess) per unseen fold, then for seen:", picks)
    tu1, ts1, picks1 = tuned(pool_u[0], pool_s[0])
    report(f"{names[0]}: pooled, tuned out of fold", tu1, ts1)
    print("  (tau, excess):", picks1)

    cnn = [load_member(MEMBERS[c])[:2] for c in args.cnn.split(",")]
    k, m = len(names), len(names) + len(cnn)
    print(f"\n{'blend with ' + args.cnn:<34}{'unseen':>8}{'seen':>8}{'FINAL':>8}")
    for label, (gu, gs) in (("GRUs as seconds (now)", g_sec),
                            ("GRUs pooled", g_pool),
                            ("GRUs pooled, tuned", g_tun)):
        report(label,
               np.clip((k * gu + sum(np.clip(c[0], 0, CAP_S) for c in cnn))
                       / m, 0, CAP_S),
               np.clip((k * gs + sum(np.clip(c[1], 0, CAP_S) for c in cnn))
                       / m, 0, CAP_S))


if __name__ == "__main__":
    main()
