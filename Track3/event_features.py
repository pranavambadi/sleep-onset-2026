"""Causal sleep-onset "event" features from a rolling buffer of raw Muse EEG.

Workstream 3 + 4.1. The band-power features in physio_gbm.py describe one
5-s window on its own and are nearly flat over the last 2 min before N2.
These add what a scorer looks for at the wake -> N1 -> N2 transition:

  fm_*    features on the fronto-mastoid derivations AF8-TP9 and AF7-TP10
          (close to the PSG derivations F4-M1 / F3-M2), averaged over the
          valid ones:
            band powers and ratios (same definitions as physio_gbm)
            spindle proxies: sigma (11-16 Hz) power relative to broadband in
              0.5-s sliding windows, burst count and duration, envelope
            theta-burst proxy (4-7 Hz relative power, sliding)
            K-complex / vertex-wave proxies: largest 1-s peak-to-peak and
              negative peak of the 0.5-4 Hz signal, sharpest broadband slope
  ap_*    aperiodic (1/f) slope and offset, fitted on 2-30 Hz without the
          alpha range, and the 30-45 Hz slope; for fm and posterior channels
  al_*    alpha peak above the aperiodic fit: height, frequency, centre of
          gravity; for fm and posterior channels
  sem_*   slow eye movements: AF7-AF8 power at 0.1-0.5 Hz from up to 30 s of
          buffered signal, its ratio to 0.5-2 Hz, slow peak-to-peak
  blink_* blink-like frontal peaks per window

Everything is computed from `buf`: the current 5-s window plus up to 25 s of
PAST signal of the same recording, so it is causal. `EventTracker` keeps that
buffer and is the single code path for training tables and inference.
numpy + scipy only.
"""

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, detrend, find_peaks, hilbert, sosfiltfilt, welch

FS = 128.0
WIN = 640                     # samples per 5-s window
BUF_WINDOWS = 6               # 30 s of signal kept
CTX = 2 * WIN                 # 10 s used for filtering and spectra
SEM_MIN = 4 * WIN             # slow-eye-movement features need >= 20 s
FLAT_UV, SATURATE_UV, EPS = 0.5, 1500.0, 1e-12

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
         "sigma": (11.0, 16.0), "beta": (16.0, 30.0), "high": (30.0, 45.0)}


def _sos(lo, hi):
    return butter(3, [lo, hi], btype="band", fs=FS, output="sos")


SOS_SIGMA, SOS_BROAD = _sos(11.0, 16.0), _sos(4.5, 30.0)
SOS_THETA, SOS_DELTA = _sos(4.0, 7.0), _sos(0.5, 4.0)
SOS_BLINK = _sos(1.0, 10.0)
SOS_SLOW = butter(3, 1.0, btype="low", fs=FS, output="sos")

FM_BAND_NAMES = ([f"logpow_{b}" for b in BANDS] + [f"relpow_{b}" for b in BANDS]
                 + ["theta_alpha", "slow_fast"])
FM_EVENT_NAMES = ["sp_relmax", "sp_relp90", "sp_count", "sp_dur", "sp_logenv",
                  "th_relmax", "kc_logptp", "kc_logneg", "kc_logslope"]
SPEC_NAMES = ["ap_slope", "ap_offset", "ap_hislope",
              "al_height", "al_freq", "al_cog"]
NAMES = ([f"fm_{n}" for n in FM_BAND_NAMES] + [f"fm_{n}" for n in FM_EVENT_NAMES]
         + [f"fm_{n}" for n in SPEC_NAMES] + [f"post_{n}" for n in SPEC_NAMES]
         + ["sem_logslow", "sem_slowfast", "sem_logptp", "sem_vert_logslow",
            "blink_count", "blink_logmax"])


def _band_feats(x):
    """14 band features of one (640,) signal (2-s Welch, as physio_gbm)."""
    f, P = welch(x, fs=FS, nperseg=256, noverlap=128)
    df = f[1] - f[0]
    bp = np.array([P[(f >= lo) & (f < hi)].sum() * df
                   for lo, hi in BANDS.values()])
    tot = P[(f >= 0.5) & (f < 45.0)].sum() * df
    lb = np.log10(bp + EPS)
    return np.concatenate([lb, lb - np.log10(tot + EPS), [
        lb[1] - lb[2],
        np.log10(bp[0] + bp[1] + EPS) - np.log10(bp[2] + bp[4] + EPS)]])


def _event_feats(x):
    """Spindle / theta-burst / K-complex proxies. x: detrended (<=1280,)."""
    sig, broad = sosfiltfilt(SOS_SIGMA, x), sosfiltfilt(SOS_BROAD, x)
    theta, delta = sosfiltfilt(SOS_THETA, x), sosfiltfilt(SOS_DELTA, x)
    k = int(0.5 * FS)
    bp = uniform_filter1d(broad ** 2, k) + EPS
    r_sig = (uniform_filter1d(sig ** 2, k) / bp)[-WIN:]
    r_th = (uniform_filter1d(theta ** 2, k) / bp)[-WIN:]
    env_all = uniform_filter1d(np.abs(hilbert(sig)), int(0.25 * FS))
    env = env_all[-WIN:]
    # burst: envelope well above the buffer's own typical level AND sigma
    # dominating the broadband signal, for 0.4-2.5 s
    above = (env > 2.0 * np.median(env_all)) & (r_sig > 0.3)
    edges = np.diff(np.concatenate([[0], above.astype(np.int8), [0]]))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    good = runs[(runs >= 0.4 * FS) & (runs <= 2.5 * FS)]
    d = delta[-WIN:]
    n1 = int(FS)
    ptp = (maximum_filter1d(d, n1) - minimum_filter1d(d, n1)).max()
    return np.array([
        r_sig.max(), np.percentile(r_sig, 90), float(len(good)),
        good.sum() / FS, np.log10(env.max() + EPS),
        r_th.max(), np.log10(ptp + EPS), np.log10(max(-d.min(), 0) + EPS),
        np.log10(np.abs(np.diff(broad[-WIN:])).max() + EPS)])


def _spec_feats(x):
    """Aperiodic fit and alpha peak from a detrended (<=1280,) signal."""
    nper = min(len(x), 512)
    f, P = welch(x, fs=FS, nperseg=nper, noverlap=nper // 2)
    lf, lp = np.log10(f[1:]), np.log10(P[1:] + EPS)
    f = f[1:]
    fit = (f >= 2) & (f <= 30) & ~((f >= 7) & (f <= 14))
    slope, off = np.polyfit(lf[fit], lp[fit], 1)
    hi = (f >= 30) & (f <= 45)
    hislope = np.polyfit(lf[hi], lp[hi], 1)[0]
    a = (f >= 7) & (f <= 13)
    resid = lp[a] - (slope * lf[a] + off)
    pos = np.clip(resid, 0, None)
    cog = (f[a] * pos).sum() / pos.sum() if pos.sum() > 1e-6 else np.nan
    return np.array([slope, off, hislope, resid.max(),
                     f[a][np.argmax(resid)], cog])


def _logpow(x, lo, hi):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 / len(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return np.log10(spec[(f >= lo) & (f < hi)].sum() + EPS)


def _nanmean(rows):
    rows = [r for r in rows if r is not None]
    return np.mean(rows, 0) if rows else None


def event_features(buf):
    """buf: (4, n) raw microvolts, TP9 AF7 AF8 TP10; the LAST 640 samples are
    the current window, anything before is past signal. Returns (len(NAMES),)
    with NaN where channels are invalid or the buffer is still too short."""
    buf = np.asarray(buf, np.float64)
    cur = buf[:, -WIN:]
    finite = np.isfinite(cur).all(-1)
    c = np.where(np.isfinite(cur), cur, 0.0)
    c = c - c.mean(-1, keepdims=True)
    valid = finite & (c.std(-1) > FLAT_UV) & (np.ptp(c, -1) < SATURATE_UV)
    b = np.nan_to_num(buf)
    tp9, af7, af8, tp10 = b
    out = {}

    def block(names, vec, prefix):
        for n, v in zip(names, vec if vec is not None
                        else [np.nan] * len(names)):
            out[prefix + n] = v

    fm = [(af8 - tp9, valid[2] & valid[0]), (af7 - tp10, valid[1] & valid[3])]
    fm = [detrend(x[-CTX:]) for x, ok in fm if ok]
    block(FM_BAND_NAMES, _nanmean([_band_feats(x[-WIN:]) for x in fm]), "fm_")
    block(FM_EVENT_NAMES, _nanmean([_event_feats(x) for x in fm]), "fm_")
    block(SPEC_NAMES, _nanmean([_spec_feats(x) for x in fm]), "fm_")
    post = [detrend(x[-CTX:]) for x, ok in ((tp9, valid[0]), (tp10, valid[3]))
            if ok]
    block(SPEC_NAMES, _nanmean([_spec_feats(x) for x in post]), "post_")

    if valid[1] and valid[2]:
        he, ve = af7 - af8, 0.5 * (af7 + af8)
        if buf.shape[1] >= SEM_MIN:
            h, v = detrend(he), detrend(ve)
            slow = _logpow(h, 0.1, 0.5)
            out["sem_logslow"] = slow
            out["sem_slowfast"] = slow - _logpow(h, 0.5, 2.0)
            out["sem_vert_logslow"] = _logpow(v, 0.1, 0.5)
        lowp = sosfiltfilt(SOS_SLOW, detrend(he[-CTX:]))[-WIN:]
        out["sem_logptp"] = np.log10(np.ptp(lowp) + EPS)
        bl = sosfiltfilt(SOS_BLINK, detrend(ve[-CTX:]))[-WIN:]
        pk, _ = find_peaks(np.abs(bl), height=60.0, distance=int(0.25 * FS))
        out["blink_count"] = float(len(pk))
        out["blink_logmax"] = np.log10(np.abs(bl).max() + EPS)
    return np.array([out.get(n, np.nan) for n in NAMES])


class EventTracker:
    """Keeps the last 30 s of one recording; update() per 5-s window."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.buf = []

    def update(self, x):
        """x: (4, 640) raw window -> (len(NAMES),) features."""
        self.buf.append(np.asarray(x, np.float64))
        self.buf = self.buf[-BUF_WINDOWS:]
        return event_features(np.concatenate(self.buf, -1))
