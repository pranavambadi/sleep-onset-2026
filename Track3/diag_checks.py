"""Workstream A: two quick checks on saved data (no solver uses these).

Run from the repo root:

    python Track3/diag_checks.py

1. Implied-onset smoothing. Each blend prediction r at elapsed time t implies
   an onset time t + r. Smooth that causally (EMA or running median over the
   past windows), convert back, rescore. Tests whether the predictions are
   noisier than a countdown should be.
2. Provenance, INFORMATION ONLY. Can the first 60 s of a night tell long
   nights (onset > 900 s) from short ones, and do off-grid nights carry
   splice traces? Anything found here would exploit how the files were
   curated: same category as snapping, the user decides.
"""

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from validate import BIN_EDGES, BIN_WEIGHTS, binned_mae  # noqa: E402

SW = "tracks/sleep_onset/outputs/sweeps/"
D = "tracks/sleep_onset/data/"
GRU = "h=128,cols=fm+post+sem+blink+psg_p,aux=1.0__full.npz"
CNN = ["cnn_cnn_ep20_aux1_deriv_init.npz", "cnn_cnn_ep20_aux1_deriv_init_s1.npz"]


def night_scores(p, y, rec):
    return np.array([binned_mae(y[rec == r], p[rec == r], BIN_EDGES,
                                BIN_WEIGHTS) for r in np.unique(rec)])


def smooth(p, el, rec, kind, k):
    T = el + p
    out = np.empty_like(p)
    for r in np.unique(rec):
        i = np.flatnonzero(rec == r)
        t = T[i]
        if kind == "ema":
            s, acc = np.empty(len(t)), t[0]
            for j, v in enumerate(t):
                acc = acc + k * (v - acc)
                s[j] = acc
        else:                            # running median of the last k
            s = np.array([np.median(t[max(0, j - k + 1):j + 1])
                          for j in range(len(t))])
        out[i] = s - el[i]
    return np.clip(out, 0, 600)


def main():
    t = np.load(D + "full_table_psg.npz")
    pre = ~t["post"]
    y, rec, sub, el = (t["y"][pre], t["recording"][pre], t["subject"][pre],
                       t["X"][pre, 0])
    g = np.load(SW + GRU)
    c = [np.load(SW + f) for f in CNN]
    te = g["seen_te"]
    pu = np.clip((g["unseen"].mean(0) + np.concatenate(
        [x["unseen"] for x in c]).mean(0)) / 2, 0, 600)
    ps = np.clip((g["seen"].mean(0) + np.concatenate(
        [x["seen"] for x in c]).mean(0)) / 2, 0, 600)
    b0, s0 = night_scores(pu, y, rec), night_scores(ps, y[te], rec[te])
    print("1. Implied-onset smoothing (change in W-bMAE vs the blend "
          f"{(b0.mean() + s0.mean()) / 2:.2f})")
    for kind, k in (("ema", 0.7), ("ema", 0.5), ("ema", 0.3), ("ema", 0.15),
                    ("median", 3), ("median", 6), ("median", 12)):
        b1 = night_scores(smooth(pu, el, rec, kind, k), y, rec)
        s1 = night_scores(smooth(ps, el[te], rec[te], kind, k), y[te], rec[te])
        print(f"   {kind:<7}{k:<5} unseen {b1.mean() - b0.mean():+.2f}  "
              f"seen {s1.mean() - s0.mean():+.2f}")
    d = np.abs(np.diff(pu + el))[np.diff(rec) == 0]
    print(f"   implied onset moves by a median of {np.median(d):.0f} s "
          f"between consecutive windows (90th percentile "
          f"{np.percentile(d, 90):.0f} s)")

    print("\n2. Provenance (information only)")
    full = np.load(D + "full_table_psg.npz")
    raw = np.load(D + "full_raw.npz")["X"]
    frec, fsub = full["recording"], full["subject"]
    starts = np.flatnonzero(np.r_[True, np.diff(frec) != 0])
    ends = np.r_[starts[1:], len(frec)]
    lat = np.array([full["X"][a:b, 0][~full["post"][a:b]].max()
                    for a, b in zip(starts, ends)])
    F, jump = [], []
    for a, b in zip(starts, ends):
        w = raw[a:a + 12]                               # first 60 s
        cont = w.transpose(1, 0, 2).reshape(4, -1)
        f, P = welch(cont, 128.0, nperseg=512)
        line = [np.log(P[:, (f > lo) & (f < hi)].mean(1) /
                       P[:, (f > 35) & (f < 45)].mean(1))
                for lo, hi in ((49, 51), (59, 61))]
        F.append(np.concatenate([
            cont.mean(1), np.log(cont.std(1) + 1e-6),
            np.abs(cont).max(1), cont[:, :640].mean(1) - cont[:, -640:].mean(1),
            np.log(np.abs(np.diff(cont, axis=1)).mean(1) + 1e-6),
            *line, np.nanmean(full["X"][a:a + 12, 2:], 0)]))
        # splice traces: jump across window boundaries vs inside windows
        n_pre = int((~full["post"][a:b]).sum())
        c2 = raw[a:a + n_pre].transpose(1, 0, 2).reshape(4, -1)
        dd = np.abs(np.diff(c2, axis=1))
        jump.append(np.log((dd.max(1) + 1e-6) /
                           (np.median(dd, 1) + 1e-6)).max())
    F, jump = np.array(F), np.array(jump)
    sub_n = fsub[starts]
    long = lat >= 900
    prob = np.zeros(len(lat))
    for tr, te_ in GroupKFold(5).split(F, groups=sub_n):
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05,
                                           random_state=0).fit(F[tr], long[tr])
        prob[te_] = m.predict_proba(F[te_])[:, 1]
    print(f"   {long.sum()} of {len(lat)} nights have onset >= 900 s")
    print(f"   first-60-s signal -> long night, sleeper-grouped CV AUC "
          f"{roc_auc_score(long, prob):.3f} (0.5 = nothing)")
    for name, col in (("DC offset TP9", 0), ("log std AF7", 5),
                      ("50 Hz line (TP9)", 20), ("60 Hz line (TP9)", 24)):
        print(f"   single feature {name:<18} AUC "
              f"{roc_auc_score(long, F[:, col]):.3f}")
    grid = np.isclose(lat % 30, 0)
    lg = long & grid
    print(f"   largest sample jump (log ratio to median), long nights: "
          f"on-grid {np.median(jump[lg]):.2f} vs off-grid "
          f"{np.median(jump[long & ~grid]):.2f}; AUC off-grid vs on-grid "
          f"{roc_auc_score(~grid[long], jump[long]):.3f}")
    line50 = F[:, 20] > F[:, 24]
    print(f"   nights with stronger 50 Hz than 60 Hz: {line50.sum()}; "
          f"median onset {np.median(lat[line50]):.0f} s vs "
          f"{np.median(lat[~line50]):.0f} s for the rest")


if __name__ == "__main__":
    main()
