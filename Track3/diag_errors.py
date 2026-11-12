"""Diagnostic: which nights carry the error of the current best blend?

Run from the repo root (needs the saved out-of-fold predictions of
sweep_gru.py and validate_cnn.py, and full_table_psg.npz):

    python Track3/diag_errors.py

Uses the UNSEEN-sleeper out-of-fold predictions of all 540 public nights.
Prints the per-night W-bMAE grouped by onset latency, label grid, signal
quality and nights per sleeper, how concentrated the error is, and what
the model predicts at fixed elapsed times. Analysis only: latency is
the answer, so none of these groupings can be a model input.
"""

import numpy as np

from validate import BIN_EDGES, BIN_WEIGHTS, binned_mae  # noqa: E402
from physio_gbm import CAP_S  # noqa: E402

SW = "tracks/sleep_onset/outputs/sweeps/"
MODELS = ["h=128,cols=fm+post+sem+blink+psg_p,aux=1.0__full.npz",
          "cnn_cnn_ep20_aux1_deriv_init.npz"]
TABLE = "tracks/sleep_onset/data/full_table_psg.npz"


def table(title, groups, score, extra=None):
    print(f"\n{title}")
    print(f"  {'group':<18}{'nights':>7}{'W-bMAE':>8}{'share of total':>16}"
          + (f"   {extra[0]}" if extra else ""))
    tot = score.sum()
    for name, m in groups:
        if m.any():
            print(f"  {name:<18}{m.sum():>7}{score[m].mean():>8.1f}"
                  f"{100 * score[m].sum() / tot:>15.0f}%"
                  + (f"   {extra[1](m)}" if extra else ""))


def main():
    t = np.load(TABLE)
    pre = ~t["post"]
    X, y, rec, sub = t["X"][pre], t["y"][pre], t["recording"][pre], \
        t["subject"][pre]
    names = list(t["names"])
    el = X[:, 0]
    p = np.mean([np.load(SW + f)["unseen"].mean(0) for f in MODELS], 0)
    p = np.clip(p, 0, CAP_S)
    recs = np.unique(rec)
    idx = [np.flatnonzero(rec == r) for r in recs]
    score = np.array([binned_mae(y[i], p[i], BIN_EDGES, BIN_WEIGHTS)
                      for i in idx])
    lat = np.array([el[i].max() for i in idx])           # onset latency, s
    nsub = np.array([len(np.unique(rec[sub == sub[i[0]]])) for i in idx])
    valid = np.array([X[i, names.index("n_valid_channels")].mean()
                      for i in idx])
    # signed error (prediction - truth) in the last 90 s and at 5 min to go
    late = np.array([(p[i] - y[i])[y[i] < 90].mean() for i in idx])
    print(f"{len(recs)} nights | blend unseen W-bMAE {score.mean():.1f} | "
          f"median night {np.median(score):.1f} | worst 10% of nights carry "
          f"{100 * np.sort(score)[-54:].sum() / score.sum():.0f}% of the "
          f"total, worst 25% carry "
          f"{100 * np.sort(score)[-135:].sum() / score.sum():.0f}%")
    print("per-night score percentiles 10/25/50/75/90:",
          np.percentile(score, [10, 25, 50, 75, 90]).round(1).tolist())

    edges = [0, 150, 300, 450, 600, 900, 1501]
    lat_groups = [(f"{a}-{b} s", (lat >= a) & (lat < b))
                  for a, b in zip(edges[:-1], edges[1:])]
    table("By onset latency", lat_groups, score,
          ("mean signed error in the last 90 s (+ = predicts too late)",
           lambda m: f"{late[m].mean():+.0f} s"))
    grid = np.isclose(lat % 30, 0) | np.isclose(lat % 30, 30)
    table("By label grid (from the last window, approximate)",
          [("on 30-s grid", grid), ("off grid", ~grid)], score)
    table("By mean valid channels", [("< 3", valid < 3),
                                     ("3 - 3.9", (valid >= 3) & (valid < 3.9)),
                                     (">= 3.9", valid >= 3.9)], score)
    table("By public nights of the sleeper",
          [("1", nsub == 1), ("2-3", (nsub >= 2) & (nsub <= 3)),
           ("4+", nsub >= 4)], score)

    # What the model believes at fixed elapsed times, by true latency
    print("\nMean prediction at fixed elapsed time, by true latency "
          "(truth in brackets, capped at 600)")
    for a, b in zip(edges[:-1], edges[1:]):
        g = np.flatnonzero((lat >= a) & (lat < b))
        cells = []
        for e in (30, 120, 300, 600):
            v = [(p[idx[k]][el[idx[k]] == e][0], y[idx[k]][el[idx[k]] == e][0])
                 for k in g if (el[idx[k]] == e).any()]
            cells.append(f"t={e}: {np.mean([c[0] for c in v]):4.0f} "
                         f"[{np.mean([c[1] for c in v]):4.0f}]" if v
                         else f"t={e}:    -      ")
        print(f"  {a:>4}-{b:<5}", "  ".join(cells))

    # Where inside the night the error sits, by latency group
    print("\nMAE inside each true-target bin, by onset latency "
          "([0,40) [40,90) [90,300) [300,600])")
    eb = np.asarray(BIN_EDGES)
    for a, b in zip(edges[:-1], edges[1:]):
        g = np.flatnonzero((lat >= a) & (lat < b))
        row = []
        for k in range(4):
            v = [np.abs(p[idx[j]] - y[idx[j]])[m].mean() for j in g
                 for m in [np.digitize(y[idx[j]], eb[1:-1]) == k] if m.any()]
            row.append(f"{np.mean(v):6.1f}" if v else "     -")
        print(f"  {a:>4}-{b:<5}", " ".join(row))
    # correlation of the prediction with truth inside a night vs across nights
    for lo, hi in ((0, 90), (90, 300), (300, 600)):
        m = (y >= lo) & (y < hi)
        r = np.corrcoef(p[m], y[m])[0, 1]
        print(f"  pooled correlation prediction~truth for truth in "
              f"[{lo},{hi}): {r:.2f}")


if __name__ == "__main__":
    main()
