"""Second-level models on the saved out-of-fold predictions (no training of
the members; reads tracks/sleep_onset/outputs/sweeps like blend_oof.py).

    python Track3/stack_oof.py --use dist256,dist256L2,dist384,cnn_hmc,cnn_boas

Compared with the equal-weight mean of the members:
- calib:   a monotone piecewise-linear map of the mean (knots every 50 s);
- bucket:  member weights that depend on the level of the mean prediction
           (soft buckets centred at 0, 100, ..., 600 s);
- elapsed: member weights that depend on the elapsed time (soft buckets);
- gbm:     gradient boosting (absolute error, metric weights) on the member
           predictions, their mean and spread, and the elapsed time.

Every second-level model is scored only on rows it was not fitted on, as in
blend_oof.py: sleeper-grouped folds for the unseen score; for the seen score
it is fitted on the out-of-fold predictions of the nights that are not
seen-test nights. Causal: the inputs are the members' current predictions
and the elapsed time. No snapping.
"""

import argparse

import numpy as np
import torch

from validate import unseen_splits, wbmae  # noqa: E402 (sets sys.path)
from physio_gbm import CAP_S, metric_weights  # noqa: E402
from blend_oof import MEMBERS, TABLE, load_member  # noqa: E402


def _fit(params, fn, y, w, steps=600, lr=0.05):
    y, w = (torch.as_tensor(a, dtype=torch.float32) for a in (y, w))
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        loss = (w * (fn() - y).abs()).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()


def soft_buckets(v, centres):
    """Linear-interpolation weights of v (rows,) on the centres: (rows, K)."""
    v = torch.as_tensor(v, dtype=torch.float32).clamp(centres[0], centres[-1])
    c = torch.as_tensor(centres, dtype=torch.float32)
    step = c[1] - c[0]
    return (1 - (v.unsqueeze(1) - c).abs() / step).clamp(min=0)


class Calib:
    """Monotone piecewise-linear map of the member mean."""
    centres = np.arange(0.0, 601.0, 50.0)

    def fit(self, P, e, y, w):
        m = P.mean(1)
        B = soft_buckets(m, self.centres)
        init = torch.diff(torch.as_tensor(self.centres, dtype=torch.float32),
                          prepend=torch.zeros(1))
        self.d = torch.log(torch.expm1(init.clamp(min=1e-3)))
        self.d[0] = -5.0
        self.d.requires_grad_(True)
        _fit([self.d], lambda: B @ torch.nn.functional.softplus(self.d)
             .cumsum(0), y, w)
        return self

    def predict(self, P, e):
        B = soft_buckets(P.mean(1), self.centres)
        with torch.no_grad():
            return (B @ torch.nn.functional.softplus(self.d).cumsum(0)).numpy()


class Bucket:
    """Member weights depending on a level variable (mean or elapsed)."""

    def __init__(self, by, centres):
        self.by, self.centres = by, centres

    def _level(self, P, e):
        return P.mean(1) if self.by == "mean" else e

    def fit(self, P, e, y, w):
        B = soft_buckets(self._level(P, e), self.centres)
        Pt = torch.as_tensor(P, dtype=torch.float32)
        self.theta = torch.zeros(len(self.centres), P.shape[1],
                                 requires_grad=True)
        _fit([self.theta], lambda: (
            (B @ torch.softmax(self.theta, 1)) * Pt).sum(1), y, w)
        return self

    def predict(self, P, e):
        B = soft_buckets(self._level(P, e), self.centres)
        with torch.no_grad():
            return ((B @ torch.softmax(self.theta, 1))
                    * torch.as_tensor(P, dtype=torch.float32)).sum(1).numpy()


class Gbm:
    def __init__(self, **kw):
        self.kw = kw

    @staticmethod
    def _x(P, e):
        return np.column_stack([P, P.mean(1), P.std(1), P.min(1), P.max(1), e])

    def fit(self, P, e, y, w):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.m = HistGradientBoostingRegressor(
            loss="absolute_error", random_state=33, **self.kw)
        self.m.fit(self._x(P, e), y, sample_weight=w / w.mean())
        return self

    def predict(self, P, e):
        return self.m.predict(self._x(P, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default="dist256,dist256L2,dist384,cnn_hmc,cnn_boas")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)

    t = np.load(TABLE)
    pre = ~t["post"]
    y, rec, sub = (t[k][pre] for k in ("y", "recording", "subject"))
    el = t["X"][pre, 0].astype(np.float32)
    y = np.clip(y.astype(np.float32), 0, CAP_S)
    names = args.use.split(",")
    U, S, seen_te = [], [], None
    for n in names:
        u, s, seen_te, _ = load_member(MEMBERS[n])
        U.append(np.clip(u, 0, CAP_S))
        S.append(np.clip(s, 0, CAP_S))
    U, S = np.stack(U, 1), np.stack(S, 1)
    other = np.ones(len(y), bool)
    other[seen_te] = False
    folds = unseen_splits(sub, 5)

    def report(label, u, s):
        u, s = np.clip(u, 0, CAP_S), np.clip(s, 0, CAP_S)
        a, b = wbmae(y, u, rec), wbmae(y[seen_te], s, rec[seen_te])
        print(f"{label:<28}{a:>8.2f}{b:>8.2f}{(a + b) / 2:>8.2f}", flush=True)

    print(f"{'second level':<28}{'unseen':>8}{'seen':>8}{'FINAL':>8}")
    report("equal mean", U.mean(1), S.mean(1))
    report("median", np.median(U, 1), np.median(S, 1))
    models = {
        "calib": lambda: Calib(),
        "bucket by mean": lambda: Bucket("mean", np.arange(0.0, 601.0, 100.0)),
        "bucket by elapsed": lambda: Bucket(
            "elapsed", np.arange(0.0, 1501.0, 300.0)),
        "gbm (100 x depth 3)": lambda: Gbm(max_iter=100, max_depth=3,
                                           learning_rate=0.05),
        "gbm (300 x depth 4)": lambda: Gbm(max_iter=300, max_depth=4,
                                           learning_rate=0.03,
                                           min_samples_leaf=200),
    }
    for label, make in models.items():
        un = np.zeros(len(y), np.float32)
        for tr, te in folds:
            m = make().fit(U[tr], el[tr], y[tr], metric_weights(y[tr], rec[tr]))
            un[te] = m.predict(U[te], el[te])
        m = make().fit(U[other], el[other], y[other],
                       metric_weights(y[other], rec[other]))
        report(label, un, m.predict(S, el[seen_te]))


if __name__ == "__main__":
    main()
