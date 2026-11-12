"""Diagnostic: how good is time-to-N2 prediction with a PERFECT hypnogram?

Run from the repo root after prep_hmc.py:

    python Track3/diag_ceiling.py

On the HMC nights with a 60-1500 s lights-off -> first-N2 latency (the same
selection as prep_hmc.onset_sequences) it trains the Lullaby GRU on the
expert stage labels seen so far, and scores W-bMAE with 5 folds over nights
(one night per patient, so every fold is "unseen sleeper").

Inputs compared (all + elapsed time):
  elapsed     nothing else: the prior
  stage_lag   label of the last COMPLETED 30-s epoch (strictly causal)
  stage_now   label of the epoch the window lies in (up to 25 s lookahead:
              an upper bound, a scorer needs the whole epoch)
  stage_noisy stage_lag with 30% of epochs replaced by a random stage
              (roughly an automatic stager of moderate accuracy)

If stage_lag is not far below the Muse models (39.3), better staging cannot
reach ~30 s: the remaining error is the unpredictability of when N1 turns
into N2, not our reading of the EEG. Nothing here is used by a solver.
"""

import glob
import os

import numpy as np

from validate import wbmae  # noqa: E402 (sets sys.path)
from sweep_gru import DEFAULTS, bin_mae, train_predict  # noqa: E402
from validate_gru import sequences  # noqa: E402
from physio_gbm import CAP_S, metric_weights  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

SRC = "tracks/sleep_onset/data/external/hmc_npz"
SEEDS = 3


def load():
    rows = []
    for i, f in enumerate(sorted(glob.glob(os.path.join(SRC, "SN*.npz")))):
        d = np.load(f)
        t, stage = d["t"], d["stage"].astype(int)
        start = 30.0 * np.ceil(float(d["lights_off"]) / 30.0)
        n2 = t[(stage == 2) & (t >= start)]
        if not len(n2) or not 60 <= n2[0] - start <= 1500:
            continue
        keep = (t >= start) & (t < n2[0])           # pre-onset only
        if not np.allclose(np.diff(t[keep]), 5.0):
            continue
        end = t[keep] - start + 5.0
        st = stage[keep]
        lag = np.concatenate([np.full(6, -1), st[:-6]])   # previous epoch
        rows.append((np.full(len(end), i), end, n2[0] - start - end, st, lag))
    rec, end, y, st, lag = (np.concatenate(c) for c in zip(*rows))
    return rec, end, np.clip(y, 0, CAP_S), st, lag


def onehot(s):
    out = np.zeros((len(s), 5), np.float32)
    ok = s >= 0
    out[np.flatnonzero(ok), s[ok]] = 1.0
    return out


def main():
    rec, end, y, st, lag = load()
    lat = np.array([end[rec == r].max() for r in np.unique(rec)])
    print(f"{len(lat)} HMC nights, {len(y)} windows | latency median "
          f"{np.median(lat):.0f} s, quartiles {np.percentile(lat, 25):.0f}-"
          f"{np.percentile(lat, 75):.0f} s")
    frac = [(st == k).mean() for k in range(5)]
    print("pre-onset stage mix W N1 N2 N3 REM", np.round(frac, 2).tolist())
    tfeat = np.stack([np.log1p(end / 60.0) / 3.0, end / 1500.0], 1)
    rng = np.random.default_rng(0)
    noisy = lag.copy()                              # corrupt whole epochs
    ep_id = rec * 10000 + ((end - 5.0) // 30).astype(int)
    _, inv = np.unique(ep_id, return_inverse=True)
    flip = rng.random(inv.max() + 1) < 0.3
    rnd = rng.choice(2, inv.max() + 1)              # W or N1, the pre-onset mix
    m = flip[inv] & (lag >= 0)
    noisy[m] = rnd[inv][m]
    variants = {
        "elapsed": tfeat,
        "stage_lag": np.concatenate([onehot(lag), tfeat], 1),
        "stage_now": np.concatenate([onehot(st), tfeat], 1),
        "stage_noisy": np.concatenate([onehot(noisy), tfeat], 1),
    }
    y32 = y.astype(np.float32)
    const = min((wbmae(y, np.full(len(y), c), rec), c)
                for c in np.arange(0, 301, 5.0))
    print(f"\n{'inputs':<14}{'W-bMAE':>8}   bin MAE [0,40) [40,90) [90,300) "
          "[300,600]")
    print(f"{'constant':<14}{const[0]:>8.1f}   (best constant {const[1]:.0f} s)")
    folds = list(GroupKFold(5).split(y, groups=rec))
    cfg = dict(DEFAULTS)
    for name, inp in variants.items():
        inp = inp.astype(np.float32)
        pred = np.zeros((SEEDS, len(y)), np.float32)
        for tr, te in folds:
            w = np.zeros(len(y), np.float32)
            w[tr] = metric_weights(y[tr], rec[tr])
            trs, tes = sequences(tr, rec, end), sequences(te, rec, end)
            for s in range(SEEDS):
                pred[s, te] = train_predict(inp, y32, w, trs, tes, cfg, s)[te]
        p = np.clip(pred.mean(0), 0, CAP_S)
        print(f"{name:<14}{wbmae(y, p, rec):>8.1f}   "
              + " ".join(f"{v:6.1f}" for v in bin_mae(y, p, rec)), flush=True)


if __name__ == "__main__":
    main()
