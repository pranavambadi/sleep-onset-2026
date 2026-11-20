"""Screen new wakefulness markers: do they add information beyond hc10cv?

    python Track3/screen_wake_markers.py

Markers, per 5-s window, causal (the 30-s ones read the current and 5
previous windows of the same recording):
- blink: on the vertical eye proxy (AF7 + AF8)/2 - (TP9 + TP10)/2 (Fpz
  cancels), deflections with prominence >= 40 uV and half-width 0.08-0.8 s:
  count, mean half-width (s), mean amplitude-velocity ratio (amplitude /
  peak velocity; rises with drowsiness, Johns 2007)
- sacc: AF7 - AF8 low-passed at 15 Hz: log 95th percentile of |velocity| and
  its ratio to the median (fast eye movements of wake)
- resp: 30-s TP9/TP10 mean, 0.12-0.5 Hz: log power, peak frequency, peak /
  mean ratio in 0.05-1 Hz (breathing rate and regularity)
- drift: change of each channel's raw window mean from the previous window
  (log mean abs), and frontal - posterior offset change (sweat / skin
  potential)
- alphacv: coefficient of variation of the 8-12 Hz envelope of the TP9/TP10
  mean inside the window (alpha waxing and waning)

Test (as docs/research_review_nov16/C_scripts/c8_coherence.py): sleeper-
grouped gradient-boosting classifiers on windows where hc10cv's out-of-fold
full-stream prediction is low; base = prediction, elapsed time, member
spread; each group adds its values and their 30-s and 2-min causal EMAs.
- T1: predicted < 90 s; truth >= 90 s?
- T2: predicted 90-300 s; truth >= 300 s?
- T3: predicted < 300 s; truth >= 300 s?  (the far-bin under-prediction)
Reported: fold AUC difference vs the base, mean +/- SE over 5 folds.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate import unseen_splits  # noqa: E402

FS = 128
DATA = "tracks/sleep_onset/data"
DIR = "tracks/sleep_onset/outputs/sweeps"
G = "tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0"
V = "tgt=dist,cols=fm+post+sem+blink+psg_p+cv,aux=1.0,hc=300.0,cm=2"
MEMBERS = [f"h=256,do=0.35,{V}__full", f"h=256,L=2,do=0.35,{V}__full",
           f"h=384,do=0.4,{V}__full",
           f"h=256,do=0.35,{G},nsp=2.0,hc=300.0,cm=2__full",
           f"h=256,L=2,do=0.35,{G},nsp=2.0,hc=300.0,cm=2__full",
           f"h=384,do=0.4,{G},nsp=2.0,hc=300.0,cm=2__full",
           "hc_hmc_600_bn", "hc_boas_600_bn", "hc_hmc_base", "hc_boas_base"]
SOS_LP10 = butter(4, 10, fs=FS, output="sos")
SOS_LP15 = butter(4, 15, fs=FS, output="sos")
SOS_AL = butter(4, [8, 12], btype="band", fs=FS, output="sos")
NAMES = {"blink": ["blink_n", "blink_dur", "blink_avr"],
         "sacc": ["sacc_p95", "sacc_ratio"],
         "resp": ["resp_logpow", "resp_freq", "resp_peak"],
         "drift": ["drift_abs", "drift_fp"],
         "alphacv": ["alpha_cv"]}


def window_markers(x, prev, buf):
    """x (4, 640) [TP9, AF7, AF8, TP10]; prev (4, 640) or None; buf (4, n)
    the last 30 s (or less) including x."""
    out = np.full(11, np.nan)
    if not np.isfinite(x).all():
        return out
    v = sosfiltfilt(SOS_LP10, (x[1] + x[2]) / 2 - (x[0] + x[3]) / 2)
    v = v - np.median(v)
    durs, avrs, n = [], [], 0
    for sgn in (1, -1):
        pk, pr = find_peaks(sgn * v, prominence=40, width=(0.08 * FS, 0.8 * FS))
        vel = np.abs(np.gradient(v)) * FS
        for p, prom, w in zip(pk, pr["prominences"], pr["widths"]):
            a, b = max(0, p - int(0.3 * FS)), min(len(v), p + 1)
            vmax = vel[a:b].max()
            if vmax > 0:
                n += 1
                durs.append(w / FS)
                avrs.append(prom / vmax)
    out[0] = n
    if n:
        out[1], out[2] = np.mean(durs), np.mean(avrs)
    h = sosfiltfilt(SOS_LP15, x[1] - x[2])
    hv = np.abs(np.diff(h)) * FS
    out[3] = np.log10(np.percentile(hv, 95) + 1e-6)
    out[4] = np.percentile(hv, 95) / (np.median(hv) + 1e-6)
    if buf.shape[1] >= 6 * 640 and np.isfinite(buf).all():
        p = (buf[0] + buf[3]) / 2
        p = p - np.polyval(np.polyfit(np.arange(len(p)), p, 1), np.arange(len(p)))
        P = np.abs(np.fft.rfft(p * np.hanning(len(p)))) ** 2
        f = np.fft.rfftfreq(len(p), 1 / FS)
        rb, wide = (f >= 0.12) & (f < 0.5), (f >= 0.05) & (f < 1.0)
        out[5] = np.log10(P[rb].sum() + 1e-6)
        out[6] = f[rb][np.argmax(P[rb])]
        out[7] = P[rb].max() / (P[wide].mean() + 1e-6)
    if prev is not None and np.isfinite(prev).all():
        d = x.mean(1) - prev.mean(1)
        out[8] = np.log10(np.abs(d).mean() + 1e-3)
        out[9] = (d[1] + d[2]) / 2 - (d[0] + d[3]) / 2
    env = np.abs(hilbert(sosfiltfilt(SOS_AL, (x[0] + x[3]) / 2)))
    out[10] = env.std() / (env.mean() + 1e-6)
    return out


def _chunk(args):
    raw, rec, lo = args
    out = np.full((len(raw), 11), np.nan)
    for i in range(len(raw)):
        same = [j for j in range(max(0, i - 5), i) if rec[j] == rec[i]]
        prev = raw[i - 1] if same and same[-1] == i - 1 else None
        buf = np.concatenate([raw[j] for j in same] + [raw[i]], 1)
        out[i] = window_markers(raw[i].astype(np.float64), prev,
                                buf.astype(np.float64))
    return lo, out


def markers(raw, rec):
    """Chunks overlap by 5 windows so the 30-s buffers are complete."""
    step, out = 4000, np.full((len(raw), 11), np.nan)
    jobs = []
    for lo in range(0, len(raw), step):
        a = max(0, lo - 5)
        jobs.append((raw[a:lo + step], rec[a:lo + step], lo - a))
    with ProcessPoolExecutor(10) as ex:
        for k, (skip, M) in enumerate(ex.map(_chunk, jobs)):
            lo = k * step
            out[lo:lo + len(M) - skip] = M[skip:]
    return out


def ema(Gm, rec, tau):
    a = 1 - np.exp(-5.0 / tau)
    out = np.empty_like(Gm)
    prev = None
    for i in range(len(Gm)):
        g = Gm[i]
        if i == 0 or rec[i] != rec[i - 1]:
            prev = np.nan_to_num(g)
        else:
            prev = prev + a * (np.where(np.isfinite(g), g, prev) - prev)
        out[i] = prev
    return out


def main():
    t0 = time.time()
    t = np.load(os.path.join(DATA, "full_table_psg.npz"))
    rec_all = t["recording"]
    cache = os.path.join(DATA, "wake_markers.npy")
    if os.path.exists(cache):
        M = np.load(cache)
    else:
        raw = np.load(os.path.join(DATA, "full_raw.npz"))["X"]
        M = markers(raw, rec_all)
        np.save(cache, M)
    print(f"markers {M.shape} ({time.time() - t0:.0f} s)", flush=True)
    pre = ~t["post"]
    y, rec, sub = t["y"][pre], t["recording"][pre], t["subject"][pre]
    el = t["X"][pre][:, 0]
    M = M[pre]
    U = np.stack([np.clip(np.load(os.path.join(DIR, f"{f}__cut0.npz"))[
        "unseen"].reshape(-1, len(y)).mean(0), 0, 600) for f in MEMBERS], 1)
    pu, spread = U.mean(1), U.std(1)
    names = [n for g in NAMES.values() for n in g]
    for j, n in enumerate(names):
        near, far = M[y < 40, j], M[y >= 300, j]
        print(f"  {n:<12} median near {np.nanmedian(near):9.3f}  far "
              f"{np.nanmedian(far):9.3f}  finite {np.isfinite(M[:, j]).mean():.2f}")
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

    groups = dict(NAMES, all=names)
    for task, m, tgt in (
            ("T1 pred < 90: truth >= 90", (pu < 90) & (el >= 60), y >= 90),
            ("T2 pred 90-300: truth >= 300", (pu >= 90) & (pu < 300), y >= 300),
            ("T3 pred < 300: truth >= 300", pu < 300, y >= 300)):
        a0 = cv(base, m, tgt)
        print(f"\n{task} ({m.sum()} windows, {tgt[m].mean():.2f} positive): "
              f"base AUC {a0.mean():.4f}", flush=True)
        for g, cols in groups.items():
            Gm = M[:, [names.index(c) for c in cols]]
            Z = np.column_stack([base, Gm, ema(Gm, rec, 30.0),
                                 ema(Gm, rec, 120.0)])
            d = cv(Z, m, tgt) - a0
            print(f"  + {g:<8} {d.mean():+.4f} +/- {d.std() / np.sqrt(5):.4f}"
                  f"   ({' '.join(f'{v:+.3f}' for v in d)})", flush=True)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
