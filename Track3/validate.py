"""Local validation that mimics the sealed scoring (seen + unseen sleepers).

Run from the root of the competition repo (so ``benchmark_utils`` imports),
after one training run has written ``feature_table.npz``:

    python path/to/validate.py --table feature_table.npz
    python path/to/validate.py --table feature_table.npz --quick   # faster

What it reports
---------------
- UNSEEN score: 5-fold cross-validation grouped by sleeper. A sleeper's
  nights are never in both train and test, like the sealed "unseen" group.
- SEEN score: for sleepers with 2+ recordings, hold out one night each and
  train on everything else (including their other nights), like the sealed
  "seen" group.
- FINAL: the mean of the two, which is how the sealed phase ranks you.

It compares a few models so you can see where the signal comes from:
  constant            best single number (the leaderboard floor)
  elapsed_only        only "how long since the recording started"
  now_only            current window's EEG features, no memory
  now+elapsed         current window + elapsed time
  full                everything (adds running averages, baseline, trend)
"""

import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

# Run from the repo root. The model's single source of truth is the solver
# benchopt uses: tracks/sleep_onset/solvers/physio_gbm.py
sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())  # competition repo root: benchmark_utils
from physio_gbm import (BIN_EDGES, BIN_WEIGHTS, CAP_S,  # noqa: E402
                        context_names, feature_names, make_estimator,
                        metric_weights)

try:
    from benchmark_utils.metrics import binned_mae
except ImportError:  # minimal copy of the official metric
    def binned_mae(y_true, y_pred, bin_edges, bin_weights=None):
        edges = np.asarray(bin_edges, float)
        w_all = np.ones(len(edges) - 1) if bin_weights is None \
            else np.asarray(bin_weights, float)
        err = np.abs(np.asarray(y_pred) - np.asarray(y_true))
        idx = np.digitize(y_true, edges[1:-1])
        ok = [b for b in range(len(w_all)) if np.any(idx == b)]
        m = np.array([err[idx == b].mean() for b in ok])
        return float((w_all[ok] * m).sum() / w_all[ok].sum())


def wbmae(y_true, y_pred, recording):
    """Official warm-up score: W-bMAE per recording, averaged."""
    return float(np.mean([
        binned_mae(y_true[recording == r], y_pred[recording == r],
                   BIN_EDGES, BIN_WEIGHTS)
        for r in np.unique(recording)]))


def column_sets(n_cols):
    n_feat = len(feature_names())
    now = list(range(2, 2 + n_feat))
    return {
        "elapsed_only": [0, 1],
        "now_only": now,
        "now+elapsed": [0, 1] + now,
        "full": list(range(n_cols)),
    }


def fit_predict(name, cols, X, y, rec, tr, te, est_kw):
    w = metric_weights(y[tr], rec[tr])
    if name == "constant":
        # best constant under the weighted absolute loss = weighted median
        o = np.argsort(y[tr])
        c = y[tr][o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]
        return np.full(len(te), c)
    est = make_estimator(**est_kw)
    est.fit(X[np.ix_(tr, cols)], y[tr], sample_weight=w)
    return np.clip(est.predict(X[np.ix_(te, cols)]), 0, CAP_S)


def unseen_splits(subject, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(subject, groups=subject))


def seen_split(subject, rec, seed=0):
    """Hold out one recording from each sleeper who has two or more."""
    rng = np.random.default_rng(seed)
    held = []
    for s in np.unique(subject):
        recs = np.unique(rec[subject == s])
        if len(recs) >= 2:
            held.append(rng.choice(recs))
    te_mask = np.isin(rec, held)
    return np.flatnonzero(~te_mask), np.flatnonzero(te_mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="feature_table.npz")
    ap.add_argument("--quick", action="store_true",
                    help="fewer boosting rounds and 3 folds, for fast checks")
    ap.add_argument("--models", default="constant,elapsed_only,now_only,"
                    "now+elapsed,full")
    args = ap.parse_args()

    t = np.load(args.table)
    X, y, rec, sub = t["X"], t["y"], t["recording"], t["subject"]
    assert X.shape[1] == len(context_names()), "table/feature code mismatch"
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(np.unique(sub))} sleepers")

    est_kw = dict(max_iter=150, learning_rate=0.1) if args.quick else {}
    sets = column_sets(X.shape[1])
    folds = unseen_splits(sub, 3 if args.quick else 5)
    seen_tr, seen_te = seen_split(sub, rec)
    print(f"seen-split: {len(np.unique(rec[seen_te]))} held-out nights\n")

    print(f"{'model':<14}{'unseen':>10}{'seen':>10}{'FINAL':>10}")
    for name in args.models.split(","):
        cols = sets.get(name)
        pred = np.empty(len(y))
        for tr, te in folds:
            pred[te] = fit_predict(name, cols, X, y, rec, tr, te, est_kw)
        unseen = wbmae(y, pred, rec)
        if len(seen_te):
            p = fit_predict(name, cols, X, y, rec, seen_tr, seen_te, est_kw)
            seen = wbmae(y[seen_te], p, rec[seen_te])
        else:
            seen = float("nan")
        print(f"{name:<14}{unseen:>10.1f}{seen:>10.1f}"
              f"{np.nanmean([unseen, seen]):>10.1f}")
    print("\nLower is better (seconds). Published warm-up baselines: "
          "constant 60.7, EEGNet 60.6, REVE 72.9.\nThese CV numbers are not "
          "directly comparable to the leaderboard, but rankings between "
          "models should carry over.")


if __name__ == "__main__":
    main()
