"""Window features with lower-variance, artifact-robust estimates (SNR tests).

    python Track3/build_snr_table.py --variant mt      # or med, mtq

Recomputes the 40 per-window features of physio_gbm.window_features from
the raw windows (full_raw.npz) with a different estimator and writes
full_table_psg_cov_<variant>.npz: full_table_psg_cov.npz with those 40
columns replaced (same names, so every sweep_gru.py config runs unchanged
with --table pointing at it).

- mt:  multitaper PSD over the whole 5-s window (DPSS NW = 2.5, 4 tapers,
       1 Hz resolution) instead of Welch on 2-s segments; about twice the
       degrees of freedom, so lower variance in every band power.
- med: Welch on 1-s segments (50 % overlap, 9 segments) averaged with the
       median, robust to a transient artifact inside the window.
- mtq: mt, and each pair (posterior TP9/TP10, frontal AF7/AF8) averaged with
       weights 1 / noise power instead of a plain mean; noise = power at
       45-60 Hz (muscle, line noise and poor contact, above the EEG bands).
       Adds snr_post_noise and snr_front_noise (log10 weighted noise power
       of each pair; select with cols=...+snr).
Stateless and per window, so causal; copy into the solver only if a
variant is adopted.
"""

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import detrend, welch
from scipy.signal.windows import dpss

sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())
from physio_gbm import (BANDS, BIG_DEFLECTION_UV, EPS, FLAT_UV,  # noqa: E402
                        SATURATE_UV, TOTAL_BAND, _band_mask, _channel_groups,
                        _low_freq_power, feature_names)

DATA = "tracks/sleep_onset/data"
FS = 128.0
NOISE_BAND = (45.0, 60.0)
_TAPERS = dpss(640, 2.5, 4)                     # (4, 640)


def psd(Xd, variant):
    if variant in ("mt", "mtq"):
        T = Xd.shape[-1]
        tap = _TAPERS if T == 640 else dpss(T, 2.5, 4)
        S = np.abs(np.fft.rfft(Xd[..., None, :] * tap, axis=-1)) ** 2
        P = S.mean(-2) * 2.0 / FS
        return np.fft.rfftfreq(T, 1.0 / FS), P
    n = int(FS)
    return welch(Xd, fs=FS, nperseg=n, noverlap=n // 2, axis=-1,
                 average="median")


def features(X, variant):
    """physio_gbm.window_features with another PSD estimate (and, for mtq,
    noise-weighted pair means)."""
    X = np.asarray(X, dtype=np.float64)
    B, C, T = X.shape
    post, front = _channel_groups(None)
    finite = np.isfinite(X).all(-1)
    Xd = detrend(np.where(np.isfinite(X), X, 0.0), axis=-1)
    sd = Xd.std(-1)
    ptp = Xd.max(-1) - Xd.min(-1)
    valid = finite & (sd > FLAT_UV) & (ptp < SATURATE_UV)
    freqs, P = psd(Xd, variant)
    df = freqs[1] - freqs[0]
    bp = np.stack([P[..., _band_mask(freqs, b)].sum(-1) * df
                   for b in BANDS.values()], axis=-1)
    tmask = _band_mask(freqs, TOTAL_BAND)
    tot = P[..., tmask].sum(-1) * df
    log_bp = np.log10(bp + EPS)
    rel = log_bp - np.log10(tot + EPS)[..., None]
    p = P[..., tmask]
    pn = p / (p.sum(-1, keepdims=True) + EPS)
    entropy = -(pn * np.log(pn + EPS)).sum(-1) / np.log(pn.shape[-1])
    sef95 = freqs[tmask][np.argmax(np.cumsum(pn, -1) >= 0.95, axis=-1)]
    k = list(BANDS)
    d, th, a, be = (k.index(n) for n in ("delta", "theta", "alpha", "beta"))
    theta_alpha = log_bp[..., th] - log_bp[..., a]
    slow_fast = (np.log10(bp[..., d] + bp[..., th] + EPS)
                 - np.log10(bp[..., a] + bp[..., be] + EPS))
    linelength = np.log10(np.abs(np.diff(Xd, axis=-1)).mean(-1) + EPS)
    log_sd = np.log10(sd + EPS)
    per_ch = np.concatenate(
        [log_bp, rel, np.stack([entropy, sef95, theta_alpha, slow_fast,
                                linelength, log_sd], axis=-1)], axis=-1)
    per_ch[~valid] = np.nan
    noise = P[..., _band_mask(freqs, NOISE_BAND)].sum(-1) * df     # (B, C)

    def pair(idx):
        if variant != "mtq":
            return np.nanmean(per_ch[:, idx], axis=1), None
        w = np.where(valid[:, idx], 1.0 / (noise[:, idx] + 1e-3), 0.0)
        ws = w.sum(1, keepdims=True)
        f = np.nansum(per_ch[:, idx] * w[..., None], 1) / np.where(
            ws > 0, ws, np.nan)
        nz = np.log10((noise[:, idx] * w).sum(1) / np.where(
            ws[:, 0] > 0, ws[:, 0], np.nan) + EPS)
        return f, nz

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        post_f, post_n = pair(post)
        front_f, front_n = pair(front)
        both = valid[:, front[0]] & valid[:, front[1]]
        heog = _low_freq_power(Xd[:, front[0]] - Xd[:, front[1]], FS)
        heog[~both] = np.nan
        fv = np.where(valid[:, front, None], Xd[:, front], np.nan)
        fmean = np.nanmean(fv, axis=1)
        any_front = np.isfinite(fmean).all(-1)
        f_low = _low_freq_power(np.nan_to_num(fmean), FS)
        f_big = (np.abs(np.nan_to_num(fmean)) > BIG_DEFLECTION_UV).mean(-1)
        f_low[~any_front] = np.nan
        f_big[~any_front] = np.nan
    extra = np.stack([heog, f_low, f_big, valid.sum(-1).astype(float)], -1)
    out = np.concatenate([post_f, front_f, extra], axis=-1)
    if variant == "mtq":
        out = np.concatenate([out, post_n[:, None], front_n[:, None]], -1)
    return out.astype(np.float32)


def _chunk(args):
    lo, x, variant = args
    return lo, features(x, variant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["mt", "med", "mtq"], required=True)
    args = ap.parse_args()
    t0 = time.time()
    t = dict(np.load(os.path.join(DATA, "full_table_psg_cov.npz")))
    names = [str(n) for n in t["names"]]
    fn = feature_names()
    j0 = names.index(fn[0])
    assert names[j0:j0 + len(fn)] == fn
    n = len(t["y"])
    step = 4000
    raw = np.load(os.path.join(DATA, "full_raw.npz"))["X"]   # loaded once
    jobs = [(lo, raw[lo:lo + step], args.variant) for lo in range(0, n, step)]
    F = None
    with ProcessPoolExecutor(6) as ex:
        for lo, f in ex.map(_chunk, jobs):
            if F is None:
                F = np.zeros((n, f.shape[1]), np.float32)
            F[lo:lo + len(f)] = f
    old = t["X"][:, j0:j0 + len(fn)]
    ok = np.isfinite(old) & np.isfinite(F[:, :len(fn)])
    r = [np.corrcoef(old[ok[:, i], i], F[ok[:, i], i])[0, 1]
         for i in range(len(fn))]
    print("correlation with the Welch features: median "
          f"{np.median(r):.3f}, min {np.min(r):.3f} ({fn[int(np.argmin(r))]})")
    t["X"] = t["X"].copy()
    t["X"][:, j0:j0 + len(fn)] = F[:, :len(fn)]
    if F.shape[1] > len(fn):
        t["X"] = np.concatenate([t["X"], F[:, len(fn):]], 1)
        t["names"] = np.array(names + ["snr_post_noise", "snr_front_noise"])
    out = os.path.join(DATA, f"full_table_psg_cov_{args.variant}.npz")
    np.savez(out, **t)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
