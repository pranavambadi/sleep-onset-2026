"""Breathing read from the four Muse electrodes, over 30-, 60- and 120-s buffers.

    python Track3/build_breath_table.py            # build (about 15 min)
    python Track3/build_breath_table.py --screen   # information test vs hc10cv

Routes from the literature (no respiration reference exists in this data):
- sway: breathing moves the head and cables and changes electrode contact,
  a 0.1-0.5 Hz component in the raw signal (treated as an artifact in EEG
  work and removed with a chest-belt reference). Four spatial views: TP mean,
  AF mean, AF7 - AF8, TP9 - TP10 (head roll on the pillow).
- emg: respiration-locked amplitude modulation of scalp muscle activity
  (25-45 Hz log RMS, TP pair and AF pair).
- osc: respiration-locked amplitude modulation of brain rhythms, strongest
  in beta (Kluger et al. 2021, PLoS Biol): 15-25 Hz over all channels and
  8-12 Hz over TP9/TP10, log RMS.
- breath-to-breath: on the most rhythmic sway view, breath interval CV,
  amplitude CV and the largest / median amplitude (sighs; ventilation falls
  10-15 % at sleep onset, mainly through tidal volume, and steady NREM
  breathing is regular).

Each 5-s window gives 20 samples (0.25-s blocks, 4 Hz) of the 8 signals,
from that window alone. A buffer of b windows concatenates the last b of the
same recording (b < 4: NaN). Per signal and buffer: log power in 0.12-0.5 Hz,
peak frequency, peak / median spectrum (0.05-1 Hz), and the largest
autocorrelation at 2-8.3 s lags of the 0.1-0.6 Hz band. Plus the breath-to-
breath trio, the best sway peak ratio and frequency, and |best sway peak -
TP EMG-envelope peak| (do two routes agree on a rate?). 38 columns per buffer
length L in {6, 12, 24} windows, named br030_*, br060_*, br120_*.

Head cuts: a stream that starts late has a short buffer for its first L
windows. For every row less than 720 s into its night (cuts are at most
600 s), <table>_brLLL_warm.npy (L, rows, 38) holds the values it would have
as window j (0..L-1) of a stream starting there; sweep_gru.py uses them for
those positions (as full_table_warm.npz does for the event features).
Everything reads only the current and past windows: causal.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

DATA = "tracks/sleep_onset/data"
SRC = os.path.join(DATA, "full_table_psg_cov.npz")
OUT = os.path.join(DATA, "full_table_psg_cov_br.npz")
FS, FB, NB = 128, 4.0, 20          # raw rate, block rate, blocks per window
LENS = (6, 12, 24)
MIN_B = 4
WARM_S = 720.0
NFFT = 1024
SIG = ["sw_tp", "sw_af", "sw_h", "sw_d", "em_tp", "em_af", "osc_beta",
       "osc_alpha"]
PER = ["logpow", "peakf", "peakratio", "acmax"]
NAMES = ([f"{s}_{p}" for s in SIG for p in PER]
         + ["bb_ivcv", "bb_ampcv", "bb_sigh", "bb_bestratio", "bb_bestf",
            "bb_agree"])
SOS_EMG = butter(4, [25, 45], btype="band", fs=FS, output="sos")
SOS_BETA = butter(4, [15, 25], btype="band", fs=FS, output="sos")
SOS_ALPHA = butter(4, [8, 12], btype="band", fs=FS, output="sos")
F = np.fft.rfftfreq(NFFT, 1 / FB)
RB = (F >= 0.12) & (F <= 0.5)
WIDE = (F >= 0.05) & (F <= 1.0)
PASS = ((F >= 0.1) & (F <= 0.6)).astype(float)


def block_signals(x):
    """x (n, 4, 640) [TP9, AF7, AF8, TP10] -> (n, 8, 20) at 4 Hz."""
    x = x.astype(np.float64)
    n = len(x)

    def bmean(s):
        return s.reshape(n, NB, -1).mean(-1)

    def logrms(s):
        return 0.5 * np.log10((s.reshape(*s.shape[:-1], NB, -1) ** 2).mean(-1)
                              + 1e-6)

    tp, af = (x[:, 0] + x[:, 3]) / 2, (x[:, 1] + x[:, 2]) / 2
    emg = logrms(sosfiltfilt(SOS_EMG, x, axis=-1))
    beta = logrms(sosfiltfilt(SOS_BETA, x, axis=-1))
    alpha = logrms(sosfiltfilt(SOS_ALPHA, x[:, [0, 3]], axis=-1))
    out = np.stack([bmean(tp), bmean(af), bmean(x[:, 1] - x[:, 2]),
                    bmean(x[:, 0] - x[:, 3]), emg[:, [0, 3]].mean(1),
                    emg[:, [1, 2]].mean(1), beta.mean(1), alpha.mean(1)], 1)
    out[~np.isfinite(x).all((1, 2))] = np.nan
    return out.astype(np.float32)


def _blocks(args):
    return block_signals(args)


def buffer_features(Z):
    """Z (n, 8, T) 4-Hz buffers -> (n, 38)."""
    n, S, T = Z.shape
    t = np.arange(T) - (T - 1) / 2.0
    Zc = np.nan_to_num(Z.astype(np.float64))
    Zd = (Zc - Zc.mean(-1, keepdims=True)
          - t * ((Zc * t).sum(-1, keepdims=True) / (t ** 2).sum()))
    w = np.hanning(T)
    P = np.abs(np.fft.rfft(Zd * w, NFFT, -1)) ** 2 / (w ** 2).sum()
    out = np.full((n, len(NAMES)), np.nan, np.float32)
    Prb = P[..., RB]
    k = Prb.argmax(-1)
    peakf = F[RB][k]
    ratio = Prb.max(-1) / (np.median(P[..., WIDE], -1) + 1e-12)
    logpow = np.log10(Prb.sum(-1) * (F[1] - F[0]) + 1e-9)
    Y = np.fft.irfft(np.fft.rfft(Zd, NFFT, -1) * PASS, NFFT, -1)[..., :T]
    R = np.fft.irfft(np.abs(np.fft.rfft(Y, NFFT, -1)) ** 2, NFFT, -1)
    lo, hi = int(2.0 * FB), min(int(8.3 * FB), T - 1)
    ac = R[..., lo:hi + 1].max(-1) / (R[..., 0] + 1e-12)
    per = np.stack([logpow, peakf, np.log10(ratio + 1e-9), ac], -1)
    out[:, :S * 4] = per.reshape(n, -1)
    best = ratio[:, :4].argmax(1)
    out[:, 35] = np.log10(ratio[np.arange(n), best] + 1e-9)
    out[:, 36] = peakf[np.arange(n), best]
    out[:, 37] = np.abs(out[:, 36] - peakf[:, 4])
    for i in range(n):
        y = Y[i, best[i]]
        sd = y.std()
        if not np.isfinite(sd) or sd <= 0:
            continue
        pk, _ = find_peaks(y, distance=int(1.6 * FB), prominence=0.3 * sd)
        tr, _ = find_peaks(-y, distance=int(1.6 * FB), prominence=0.3 * sd)
        if len(pk) < 4 or len(tr) < 3:
            continue
        iv = np.diff(pk)
        amp = np.array([y[p] - y[tr[tr < p]].max() if (tr < p).any() else np.nan
                        for p in pk])
        amp = amp[np.isfinite(amp) & (amp > 0)]
        out[i, 32] = iv.std() / iv.mean()
        if len(amp) >= 3:
            out[i, 33] = amp.std() / amp.mean()
            out[i, 34] = np.log10(amp.max() / np.median(amp))
    bad = ~np.isfinite(Z).all((1, 2))
    out[bad] = np.nan
    return out


_S = None


def _init(S):
    global _S
    _S = S


def _feat(args):
    idx, b = args               # idx: rows; buffer = rows idx-b+1 .. idx
    Z = _S[idx[:, None] + np.arange(-b + 1, 1)]         # (n, b, 8, 20)
    Z = Z.transpose(0, 2, 1, 3).reshape(len(idx), 8, b * NB)
    return buffer_features(Z)


def build():
    t0 = time.time()
    t = dict(np.load(SRC))
    rec = t["recording"]
    el = t["X"][:, 0]
    n = len(rec)
    start = np.r_[True, rec[1:] != rec[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    kpos = np.arange(n) - first                 # window index in the night
    assert np.allclose(np.diff(el)[~start[1:]], 5.0), "non-contiguous rows"
    raw = np.load(os.path.join(DATA, "full_raw.npz"))["X"]
    step = 4000
    S = np.zeros((n, 8, NB), np.float32)
    with ProcessPoolExecutor(6) as ex:
        for lo, B in zip(range(0, n, step),
                         ex.map(_blocks, [raw[lo:lo + step]
                                          for lo in range(0, n, step)])):
            S[lo:lo + len(B)] = B
    del raw
    print(f"block signals ({time.time() - t0:.0f} s)", flush=True)
    early = el < WARM_S
    Fb = {}
    jobs = []
    for b in range(MIN_B, max(LENS) + 1):
        need = (kpos + 1 >= b) & (early | np.isin(b, LENS))
        rows = np.flatnonzero(need)
        Fb[b] = np.full((n, len(NAMES)), np.nan, np.float32)
        for lo in range(0, len(rows), 3000):
            jobs.append((b, rows[lo:lo + 3000]))
    with ProcessPoolExecutor(10, initializer=_init, initargs=(S,)) as ex:
        futs = [(b, r, ex.submit(_feat, (r, b))) for b, r in jobs]
        for b, r, f in futs:
            Fb[b][r] = f.result()
    print(f"buffer features ({time.time() - t0:.0f} s)", flush=True)

    def at(bsz):                       # bsz per row (< MIN_B: NaN)
        out = np.full((n, len(NAMES)), np.nan, np.float32)
        for b in range(MIN_B, max(LENS) + 1):
            m = bsz == b
            out[m] = Fb[b][m]
        return out

    cols, names = [], []
    for L in LENS:
        full = at(np.minimum(L, kpos + 1))
        cols.append(full)
        names += [f"br{5 * L:03d}_{c}" for c in NAMES]
        warm = np.stack([np.where(early[:, None], at(np.minimum(j + 1, kpos + 1)),
                                  full) for j in range(L)])
        np.save(OUT.replace(".npz", f"_br{5 * L:03d}_warm.npy"), warm)
    t["X"] = np.concatenate([t["X"], np.concatenate(cols, 1)], 1)
    t["names"] = np.array([str(v) for v in t["names"]] + names)
    np.savez(OUT, **t)
    print(f"wrote {OUT} {t['X'].shape} ({time.time() - t0:.0f} s)")


def screen():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from screen_wake_markers import DIR, MEMBERS, ema
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from validate import unseen_splits
    t = np.load(OUT)
    names = [str(v) for v in t["names"]]
    pre = ~t["post"]
    y, rec, sub = t["y"][pre], t["recording"][pre], t["subject"][pre]
    X = t["X"][pre]
    el = X[:, 0]
    U = np.stack([np.clip(np.load(os.path.join(DIR, f"{f}__cut0.npz"))[
        "unseen"].reshape(-1, len(y)).mean(0), 0, 600) for f in MEMBERS], 1)
    pu, spread = U.mean(1), U.std(1)
    for L in LENS:
        p = f"br{5 * L:03d}_"
        fs = X[:, names.index(p + "bb_bestf")]
        fe = X[:, names.index(p + "em_tp_peakf")]
        r = X[:, names.index(p + "bb_bestratio")]
        hi = np.isfinite(r) & (r > np.nanpercentile(r, 90))
        e = [0.12, 0.2, 0.35, 0.5001]
        h = lambda v: np.histogram(v[np.isfinite(v)], e)[0] / np.isfinite(v).sum()
        print(f"{p} peak share in 0.12-0.2 / 0.2-0.35 / 0.35-0.5 Hz: best sway "
              f"{np.round(h(fs), 2)}, top-10% rhythmic {np.round(h(fs[hi]), 2)}, "
              f"TP EMG envelope {np.round(h(fe), 2)}; agree < 0.03 Hz "
              f"{np.nanmean(X[:, names.index(p + 'bb_agree')] < 0.03):.2f} "
              f"(chance about {0.03 * 2 / 0.38:.2f})")
        for c in ("bb_bestf", "sw_tp_logpow", "em_tp_acmax", "bb_ivcv",
                  "bb_sigh"):
            v = X[:, names.index(p + c)]
            print(f"   {c:<13} median by bin " + " / ".join(
                f"{np.nanmedian(v[(y >= a) & (y < b)]):.3f}"
                for a, b in ((0, 40), (40, 90), (90, 300), (300, 601))))
    splits = unseen_splits(sub, 5)
    base = np.column_stack([pu, el, spread])

    def cv(Z, m, tgt):
        idx = np.flatnonzero(m)
        aucs = []
        for tr, te in splits:
            a, b = np.isin(idx, tr), np.isin(idx, te)
            clf = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                min_samples_leaf=100, random_state=0)
            clf.fit(Z[idx[a]], tgt[idx[a]])
            aucs.append(roc_auc_score(tgt[idx[b]],
                                      clf.predict_proba(Z[idx[b]])[:, 1]))
        return np.array(aucs)

    groups = {}
    for L in LENS:
        p = f"br{5 * L:03d}_"
        for g in ("sw_", "em_", "osc_", "bb_", ""):
            cols = [j for j, v in enumerate(names) if v.startswith(p + g)]
            groups[f"{p}{g or 'all'}".rstrip("_")] = cols
    for task, m, tgt in (
            ("T1 pred < 90: truth >= 90", (pu < 90) & (el >= 60), y >= 90),
            ("T2 pred 90-300: truth >= 300", (pu >= 90) & (pu < 300), y >= 300),
            ("T3 pred < 300: truth >= 300", pu < 300, y >= 300)):
        a0 = cv(base, m, tgt)
        print(f"\n{task} ({m.sum()} windows): base AUC {a0.mean():.4f}",
              flush=True)
        for g, cols in groups.items():
            G = X[:, cols]
            Z = np.column_stack([base, G, ema(G, rec, 120.0)])
            d = cv(Z, m, tgt) - a0
            print(f"  + {g:<12} {d.mean():+.4f} +/- {d.std() / np.sqrt(5):.4f}"
                  f"   ({' '.join(f'{v:+.3f}' for v in d)})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    screen() if a.screen else build()
