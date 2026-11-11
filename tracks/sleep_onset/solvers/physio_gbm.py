"""Track 03 (Sleep Onset) starter: physiology-informed features + gradient boosting.

How it works, in one paragraph
------------------------------
Every 5-s Muse window (4 channels x 640 samples, raw microvolts) is turned
into ~40 interpretable numbers: band powers (delta, theta, alpha, sigma,
beta, high/EMG), spectral entropy and edge frequency, theta/alpha and
slow/fast ratios, line length, eye-movement proxies from the frontal pair,
and signal-quality flags. Features are summarised per *pair* (posterior =
TP9/TP10, frontal = AF7/AF8) using only the channels that look valid, so a
dropped channel degrades the estimate instead of breaking it. A small
"context tracker" then adds memory across windows: elapsed time, running
averages over ~30 s, 2 min and 10 min, and each feature's change relative to
the first 3 minutes of the same recording (per-recording normalisation, the
ML version of a within-subject baseline). A scikit-learn
HistGradientBoostingRegressor maps all of that to seconds-to-N2. It is
trained with an absolute-error loss and per-window weights that make the
training objective equal to the competition's W-bMAE.

Everything the model needs at inference lives in this one file plus
``weights.joblib``. Only numpy, scipy and scikit-learn are used, all of which
ship in the Codabench image (nothing is installed during evaluation).

Contract (see the competition repo, tracks/sleep_onset/README.md)
-----------------------------------------------------------------
- ``predict(X)`` gets a torch tensor ``(B, C, T)``; during streaming ``B = 1``.
- Return one latency in seconds per window, shape ``(B,)``, within [0, 600].
- Each recording runs on a ``copy.deepcopy`` of the model whose
  ``reset_state()`` is called first, so state never leaks between nights.
"""

import copy
import os
import warnings

import joblib
import numpy as np
from scipy.signal import detrend, welch
from sklearn.ensemble import HistGradientBoostingRegressor

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.data import subject_ids, to_numpy

# ---------------------------------------------------------------------------
# Constants (all in seconds / Hz / microvolts)
# ---------------------------------------------------------------------------
CAP_S = 600.0                 # targets are clipped to [0, 600]
WIN_S = 5.0                   # one window = 5 s
FALLBACK_S = 35.0             # constant used if no weights are shipped
BIN_EDGES = (0.0, 40.0, 90.0, 300.0, 600.0)
BIN_WEIGHTS = (10.0, 5.0, 3.0, 1.0)

MUSE_CHANNELS = ("TP9", "AF7", "AF8", "TP10")
POSTERIOR = ("TP9", "TP10")   # behind the ears: alpha dropout, theta, spindles
FRONTAL = ("AF7", "AF8")      # forehead: eye movements, blinks, frontal EMG

BANDS = {                     # 30-45 Hz avoids 50/60 Hz mains noise
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (11.0, 16.0),    # spindle band, overlaps alpha on purpose
    "beta": (16.0, 30.0),
    "high": (30.0, 45.0),     # mostly muscle (EMG) on scalp/forehead EEG
}
TOTAL_BAND = (0.5, 45.0)
EOG_BAND = (0.3, 2.0)         # slow + saccadic eye movements, blinks

FLAT_UV = 0.5                 # channel std below this = flat / disconnected
SATURATE_UV = 1500.0          # peak-to-peak above this = saturated / motion
BIG_DEFLECTION_UV = 100.0     # frontal excursions this large ~ blinks/motion
EPS = 1e-12

# Context tracker settings
EMA_TAUS_S = (30.0, 120.0, 600.0)   # running-average time constants
BASELINE_S = 180.0                  # "first 3 minutes" reference period
# False = train on elapsed time + current-window features only ("now+elapsed").
# True = also the EMA / vs-baseline / trend context columns ("full"). Local CV
# (Nov 11): now+elapsed 50.9 vs full 52.7 FINAL; full was 4 s worse on unseen.
USE_CONTEXT = False

PER_CHANNEL_NAMES = (
    [f"logpow_{b}" for b in BANDS]
    + [f"relpow_{b}" for b in BANDS]
    + ["spec_entropy", "sef95", "theta_alpha", "slow_fast",
       "log_linelength", "log_std"]
)


# ---------------------------------------------------------------------------
# 1. Per-window features (stateless): (B, C, T) -> (B, F)
# ---------------------------------------------------------------------------
def _channel_groups(ch_names):
    """Indices of the posterior and frontal channels."""
    names = [str(c).upper() for c in (ch_names or MUSE_CHANNELS)]
    post = [i for i, c in enumerate(names) if c in POSTERIOR]
    front = [i for i, c in enumerate(names) if c in FRONTAL]
    if not post or not front:            # unknown montage: split in half
        half = max(1, len(names) // 2)
        post, front = list(range(half, len(names))), list(range(half))
    return post, front


def _band_mask(freqs, band):
    return (freqs >= band[0]) & (freqs < band[1])


def _low_freq_power(sig, sfreq):
    """log10 power in EOG_BAND of a (B, T) signal, from a Hann periodogram."""
    n = sig.shape[-1]
    spec = np.abs(np.fft.rfft(sig * np.hanning(n), axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    return np.log10(spec[:, _band_mask(freqs, EOG_BAND)].sum(-1) + EPS)


def feature_names(ch_names=None):
    names = ([f"post_{n}" for n in PER_CHANNEL_NAMES]
             + [f"front_{n}" for n in PER_CHANNEL_NAMES]
             + ["heog_lowpow", "frontal_lowpow", "frontal_big_frac",
                "n_valid_channels"])
    return names


def window_features(X, sfreq, ch_names=None):
    """Interpretable features for a batch of windows.

    Parameters
    ----------
    X : array (B, C, T), raw microvolts.
    sfreq : sampling rate in Hz.

    Returns
    -------
    feats : array (B, F). NaN where a feature can't be computed (e.g. both
        channels of a pair invalid); the gradient-boosting model handles NaN.
    """
    X = np.asarray(X, dtype=np.float64)
    B, C, T = X.shape
    post, front = _channel_groups(ch_names)

    finite = np.isfinite(X).all(-1)                          # (B, C)
    Xd = detrend(np.where(np.isfinite(X), X, 0.0), axis=-1)  # remove drift
    sd = Xd.std(-1)
    ptp = Xd.max(-1) - Xd.min(-1)
    valid = finite & (sd > FLAT_UV) & (ptp < SATURATE_UV)    # (B, C)

    # Welch PSD: 2-s segments, 50% overlap -> 0.5 Hz resolution at 128 Hz
    nper = min(T, int(round(2 * sfreq)))
    freqs, P = welch(Xd, fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=-1)
    df = freqs[1] - freqs[0]

    bp = np.stack([P[..., _band_mask(freqs, b)].sum(-1) * df
                   for b in BANDS.values()], axis=-1)        # (B, C, 6)
    tmask = _band_mask(freqs, TOTAL_BAND)
    tot = P[..., tmask].sum(-1) * df                         # (B, C)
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
        [log_bp, rel,
         np.stack([entropy, sef95, theta_alpha, slow_fast,
                   linelength, log_sd], axis=-1)], axis=-1)  # (B, C, 18)
    per_ch[~valid] = np.nan

    with warnings.catch_warnings():                          # all-NaN pairs
        warnings.simplefilter("ignore", RuntimeWarning)
        post_f = np.nanmean(per_ch[:, post], axis=1)
        front_f = np.nanmean(per_ch[:, front], axis=1)

        # Eye-movement proxies from the frontal pair
        if len(front) >= 2:
            both = valid[:, front[0]] & valid[:, front[1]]
            heog = _low_freq_power(Xd[:, front[0]] - Xd[:, front[1]], sfreq)
            heog[~both] = np.nan
        else:
            heog = np.full(B, np.nan)
        fv = np.where(valid[:, front, None], Xd[:, front], np.nan)
        fmean = np.nanmean(fv, axis=1)                       # (B, T)
        any_front = np.isfinite(fmean).all(-1)
        f_low = _low_freq_power(np.nan_to_num(fmean), sfreq)
        f_big = (np.abs(np.nan_to_num(fmean)) > BIG_DEFLECTION_UV).mean(-1)
        f_low[~any_front] = np.nan
        f_big[~any_front] = np.nan

    extra = np.stack([heog, f_low, f_big, valid.sum(-1).astype(float)], -1)
    return np.concatenate([post_f, front_f, extra], axis=-1)


# ---------------------------------------------------------------------------
# 2. Causal context: memory across the windows of one recording
# ---------------------------------------------------------------------------
class ContextTracker:
    """Turns the stream of per-window features into context features.

    Used *identically* when building the training table and at inference,
    so the model never sees a feature at training time that it couldn't
    compute live. Everything here only looks backwards in time.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.ema = {tau: None for tau in EMA_TAUS_S}
        self.base_sum = None
        self.base_cnt = None

    @staticmethod
    def _ema_step(prev, f, alpha):
        if prev is None:
            return f.copy()
        out = prev.copy()
        both = np.isfinite(prev) & np.isfinite(f)
        out[both] = prev[both] + alpha * (f[both] - prev[both])
        fill = ~np.isfinite(prev) & np.isfinite(f)   # first valid value
        out[fill] = f[fill]
        return out                                   # NaN f: hold last value

    def update(self, f):
        """Ingest one window's features (F,), return its context row."""
        self.n += 1
        elapsed = self.n * WIN_S          # end time of this window

        for tau in EMA_TAUS_S:
            alpha = 1.0 - np.exp(-WIN_S / tau)
            self.ema[tau] = self._ema_step(self.ema[tau], f, alpha)

        if self.base_sum is None:
            self.base_sum = np.zeros_like(f)
            self.base_cnt = np.zeros_like(f)
        if elapsed <= BASELINE_S:
            ok = np.isfinite(f)
            self.base_sum[ok] += f[ok]
            self.base_cnt[ok] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            base = np.where(self.base_cnt > 0,
                            self.base_sum / self.base_cnt, np.nan)

        e_short, e_mid, e_long = (self.ema[t] for t in EMA_TAUS_S)
        return np.concatenate([
            [elapsed, np.log1p(elapsed)],
            f,                    # right now
            e_short, e_mid, e_long,  # recent history at three time scales
            e_mid - base,         # change vs. this night's own first 3 min
            e_short - e_long,     # short-vs-long trend (is it moving now?)
        ])


def context_names(ch_names=None):
    base = feature_names(ch_names)
    names = ["elapsed_s", "log_elapsed"] + base
    for tag in ("ema30", "ema120", "ema600"):
        names += [f"{n}__{tag}" for n in base]
    names += [f"{n}__vs_baseline" for n in base]
    names += [f"{n}__trend" for n in base]
    return names


# ---------------------------------------------------------------------------
# 3. Metric-matched training weights
# ---------------------------------------------------------------------------
def metric_weights(y, recording):
    """Per-window weights so that weighted MAE == W-bMAE on the training set.

    W-bMAE averages, per recording, the MAE inside each latency bin weighted
    by 10/5/3/1, then averages recordings equally. Giving each window
    w_bin / (n_windows_in_that_bin * sum_of_nonempty_bin_weights) inside its
    recording reproduces exactly that average.
    """
    y = np.asarray(y, dtype=float)
    recording = np.asarray(recording)
    edges = np.asarray(BIN_EDGES)
    bw = np.asarray(BIN_WEIGHTS)
    b = np.clip(np.digitize(y, edges[1:-1], right=False), 0, len(bw) - 1)
    w = np.zeros_like(y)
    for r in np.unique(recording):
        m = recording == r
        counts = np.bincount(b[m], minlength=len(bw))
        total = bw[counts > 0].sum()
        w[m] = bw[b[m]] / (counts[b[m]] * total)
    return w * (len(y) / w.sum())     # rescale to mean 1 (numerical comfort)


def make_estimator(**overrides):
    params = dict(
        loss="absolute_error",
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=31,
        min_samples_leaf=200,     # large leaves: robust across sleepers
        l2_regularization=1.0,
        max_features=0.5,         # feature subsampling per split
        early_stopping=False,     # its random split would leak recordings
        random_state=33,          # fixed seed for the reproducibility audit
    )
    params.update(overrides)
    return HistGradientBoostingRegressor(**params)


# ---------------------------------------------------------------------------
# 4. Building the training table from the competition loader
# ---------------------------------------------------------------------------
def _sequential(loader):
    """Iterate every training window once, in dataset order.

    The official train loader uses a bin-balancing sampler that may skip or
    repeat windows; a causal model needs every window of each recording to
    replay its history, so we re-read the underlying dataset sequentially.
    """
    ds = getattr(loader, "dataset", None)
    if ds is None:
        return loader
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=getattr(loader, "batch_size", 64) or 64,
                      shuffle=False,
                      collate_fn=getattr(loader, "collate_fn", None),
                      num_workers=0)


def build_training_table(loader, sfreq, ch_names, log=print):
    """Return dict(X, y, recording, subject, onset) of context features."""
    feats, ys, recs, subs, onsets = [], [], [], [], []
    for i, (X, y, info) in enumerate(_sequential(loader)):
        Xn = to_numpy(X)
        n = len(Xn)
        feats.append(window_features(Xn, sfreq, ch_names))
        ys.append(to_numpy(y).reshape(-1))
        recs.append(np.asarray(to_numpy(info["record_id"])).reshape(-1))
        onsets.append(np.asarray(to_numpy(info["onset"]),
                                 dtype=float).reshape(-1))
        subs.append(np.asarray(subject_ids(info, n)).reshape(-1))
        if i % 200 == 0:
            log(f"[features] batch {i}")
    F = np.concatenate(feats)
    y = np.concatenate(ys).astype(float)
    rec = np.concatenate(recs)
    onset = np.concatenate(onsets)
    sub = np.concatenate(subs)

    # De-duplicate and put each recording in time order
    _, keep = np.unique(np.stack([rec, onset], 1), axis=0, return_index=True)
    order = keep[np.lexsort((onset[keep], rec[keep]))]
    F, y, rec, onset, sub = F[order], y[order], rec[order], onset[order], sub[order]

    rows = np.empty((len(F), 2 + 6 * F.shape[1]))
    tracker = ContextTracker()
    n_gappy = 0
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        steps = np.diff(onset[idx])
        if onset[idx[0]] > 1e-6 or np.any(np.abs(steps - WIN_S) > 1e-3):
            n_gappy += 1          # elapsed-time features may be off here
        tracker.reset()
        for j in idx:
            rows[j] = tracker.update(F[j])
    if n_gappy:
        log(f"[features] warning: {n_gappy} recordings don't tile 0, 5, 10 s"
            " ... ; check onset units/coverage before trusting elapsed time")
    log(f"[features] {len(rows)} windows, {len(np.unique(rec))} recordings, "
        f"{len(np.unique(sub))} sleepers, {rows.shape[1]} features")
    return dict(X=rows, y=np.clip(y, 0, CAP_S), recording=rec,
                subject=sub, onset=onset)


# ---------------------------------------------------------------------------
# 5. The model object the evaluator talks to
# ---------------------------------------------------------------------------
class SleepOnsetModel:
    def __init__(self, estimator=None, sfreq=128.0, ch_names=None):
        self.estimator = estimator
        self.sfreq = float(sfreq)
        self.ch_names = list(ch_names or MUSE_CHANNELS)
        self.tracker = ContextTracker()

    def reset_state(self):
        """Called by the evaluator at the start of every recording."""
        self.tracker.reset()

    def __deepcopy__(self, memo):
        # The fitted estimator is read-only at inference: share it instead of
        # copying it for every recording. Only the tracker state is copied.
        new = SleepOnsetModel(self.estimator, self.sfreq, self.ch_names)
        new.tracker = copy.deepcopy(self.tracker, memo)
        return new

    def predict(self, X):
        Xn = to_numpy(X)
        F = window_features(Xn, self.sfreq, self.ch_names)
        rows = np.stack([self.tracker.update(f) for f in F])  # in order
        if self.estimator is None:
            return np.full(len(rows), FALLBACK_S)
        # The estimator was fit on the first n_features_in_ columns (the
        # context columns come last), so this works for either USE_CONTEXT.
        rows = rows[:, :self.estimator.n_features_in_]
        return np.clip(self.estimator.predict(rows), 0.0, CAP_S)


# ---------------------------------------------------------------------------
# 6. Competition Solver (what Codabench / benchopt loads)
# ---------------------------------------------------------------------------
class Solver(CompetSolver):

    name = "Physio-GBM"

    def load_model(self, meta):
        path = meta["submission_dir"] / "weights.joblib"
        est = joblib.load(path) if path.exists() else None
        return SleepOnsetModel(est, meta.get("sfreq", 128.0),
                               meta.get("ch_names"))

    def fit(self, model, train_loader):
        table = build_training_table(train_loader, model.sfreq,
                                     model.ch_names)
        # Cache the table so validate.py can run experiments without
        # recomputing features. Keep it OUT of the submission ZIP.
        cache = os.environ.get("SLEEP_FEATURE_CACHE", "feature_table.npz")
        np.savez_compressed(cache, **table)
        print(f"[fit] feature table cached at {os.path.abspath(cache)}")

        X = table["X"]
        if not USE_CONTEXT:   # elapsed + current-window features only
            X = X[:, :2 + len(feature_names(model.ch_names))]
        est = make_estimator()
        est.fit(X, table["y"],
                sample_weight=metric_weights(table["y"], table["recording"]))
        model.estimator = est

    def save_model(self, model, path):
        joblib.dump(model.estimator, path / "weights.joblib")
