"""Track 03 (Sleep Onset): blend of three feature GRUs and two raw-signal CNNs.

How it works
------------
Every 5-s Muse window (TP9, AF7, AF8, TP10; 640 samples; raw microvolts) is
turned into three kinds of causal inputs:

1. window features: band powers, ratios, spectral entropy and edge, line
   length, eye-movement proxies (the same code as the Physio-GBM starter);
2. event features from the last 30 s of the recording: spindle, theta-burst
   and K-complex proxies on the fronto-mastoid derivations, aperiodic slope,
   alpha peak, slow eye movements, blinks;
3. sleep-stage log-probabilities of the current window from a small CNN
   pretrained on public PSG (HMC, CC BY 4.0), applied to the derivations
   [AF8-TP9, AF7-TP10].

Five members read them, each carrying a GRU state through the recording:

- three feature GRUs (hidden 256; hidden 256 with 2 layers; hidden 384) that
  output a distribution over the remaining time in 5-s steps and take the
  prediction that minimises the expected competition metric under it;
- two CNN + GRU models on raw derivations: [AF8-TP9, AF7-TP10] with an
  encoder pretrained on HMC, and [AF7-TP9, AF8-TP9] with an encoder
  pretrained on BOAS headband nights (CC0).

Each member is the mean of 3 seeds; the output is the plain mean of the five
members, clipped to [0, 600] s. Besides the signal, the only input is the
time elapsed since the first window of the recording (windows seen x 5 s).
Nothing is snapped to a grid and no recording-level statistic is used.

Training
--------
The members are trained outside benchopt by ``Track3/train_final.py`` on all
540 public nights (configs, seeds and epoch counts fixed in that file), and
``Track3/package_final.py`` gathers them into ``weights.pt`` (plain tensors
and config values, loaded with ``weights_only=True``). ``fit`` is therefore
left as the default no-op. See ``Track3/README.md`` for the full sequence.

Local cross-validation (Nov 13, sleeper-grouped folds, Track3/blend_oof.py):
38.1 (unseen sleepers 38.8, seen 37.5).

Inference uses numpy, scipy and torch only.
"""

import warnings

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import (butter, detrend, find_peaks, hilbert, sosfiltfilt,
                          welch)
from torch import nn

from benchmark_utils.base_solver import CompetSolver
from benchmark_utils.data import to_numpy

CAP_S = 600.0                 # targets are clipped to [0, 600]
WIN_S = 5.0                   # one window = 5 s
FALLBACK_S = 35.0             # constant used if no weights are shipped
FS = 128.0
WIN = 640                     # samples per window
MUSE_CHANNELS = ("TP9", "AF7", "AF8", "TP10")
EPS = 1e-12
FLAT_UV = 0.5                 # channel std below this = flat / disconnected
SATURATE_UV = 1500.0          # peak-to-peak above this = saturated / motion
BIG_DEFLECTION_UV = 100.0     # frontal excursions this large ~ blinks/motion
Z_CLIP = 5.0

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0),
         "sigma": (11.0, 16.0), "beta": (16.0, 30.0), "high": (30.0, 45.0)}
TOTAL_BAND = (0.5, 45.0)
EOG_BAND = (0.3, 2.0)


# ---------------------------------------------------------------------------
# 1. Window features (copied from physio_gbm.py; keep the two in step)
# ---------------------------------------------------------------------------
PER_CHANNEL_NAMES = (
    [f"logpow_{b}" for b in BANDS] + [f"relpow_{b}" for b in BANDS]
    + ["spec_entropy", "sef95", "theta_alpha", "slow_fast",
       "log_linelength", "log_std"])
BASE_NAMES = ([f"post_{n}" for n in PER_CHANNEL_NAMES]
              + [f"front_{n}" for n in PER_CHANNEL_NAMES]
              + ["heog_lowpow", "frontal_lowpow", "frontal_big_frac",
                 "n_valid_channels"])
POST_IDX, FRONT_IDX = [0, 3], [1, 2]


def _band_mask(freqs, band):
    return (freqs >= band[0]) & (freqs < band[1])


def _low_freq_power(sig, sfreq):
    n = sig.shape[-1]
    spec = np.abs(np.fft.rfft(sig * np.hanning(n), axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sfreq)
    return np.log10(spec[:, _band_mask(freqs, EOG_BAND)].sum(-1) + EPS)


def window_features(X, sfreq=FS):
    """(B, 4, T) raw microvolts -> (B, 40); NaN where channels are invalid."""
    X = np.asarray(X, dtype=np.float64)
    B, C, T = X.shape
    post, front = POST_IDX, FRONT_IDX

    finite = np.isfinite(X).all(-1)
    Xd = detrend(np.where(np.isfinite(X), X, 0.0), axis=-1)
    sd = Xd.std(-1)
    ptp = Xd.max(-1) - Xd.min(-1)
    valid = finite & (sd > FLAT_UV) & (ptp < SATURATE_UV)

    nper = min(T, int(round(2 * sfreq)))
    freqs, P = welch(Xd, fs=sfreq, nperseg=nper, noverlap=nper // 2, axis=-1)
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
        [log_bp, rel,
         np.stack([entropy, sef95, theta_alpha, slow_fast,
                   linelength, log_sd], axis=-1)], axis=-1)
    per_ch[~valid] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        post_f = np.nanmean(per_ch[:, post], axis=1)
        front_f = np.nanmean(per_ch[:, front], axis=1)
        both = valid[:, front[0]] & valid[:, front[1]]
        heog = _low_freq_power(Xd[:, front[0]] - Xd[:, front[1]], sfreq)
        heog[~both] = np.nan
        fv = np.where(valid[:, front, None], Xd[:, front], np.nan)
        fmean = np.nanmean(fv, axis=1)
        any_front = np.isfinite(fmean).all(-1)
        f_low = _low_freq_power(np.nan_to_num(fmean), sfreq)
        f_big = (np.abs(np.nan_to_num(fmean)) > BIG_DEFLECTION_UV).mean(-1)
        f_low[~any_front] = np.nan
        f_big[~any_front] = np.nan

    extra = np.stack([heog, f_low, f_big, valid.sum(-1).astype(float)], -1)
    return np.concatenate([post_f, front_f, extra], axis=-1)


# ---------------------------------------------------------------------------
# 2. Event features from the last 30 s (copied from Track3/event_features.py)
# ---------------------------------------------------------------------------
BUF_WINDOWS = 6               # 30 s of signal kept
CTX = 2 * WIN                 # 10 s used for filtering and spectra
SEM_MIN = 4 * WIN             # slow-eye-movement features need >= 20 s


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
EVENT_NAMES = ([f"fm_{n}" for n in FM_BAND_NAMES]
               + [f"fm_{n}" for n in FM_EVENT_NAMES]
               + [f"fm_{n}" for n in SPEC_NAMES]
               + [f"post_{n}" for n in SPEC_NAMES]
               + ["sem_logslow", "sem_slowfast", "sem_logptp",
                  "sem_vert_logslow", "blink_count", "blink_logmax"])
STAGE_NAMES = [f"psg_p{s}" for s in "W N1 N2 N3 R".split()]
ALL_NAMES = BASE_NAMES + EVENT_NAMES + STAGE_NAMES
# Riemannian tangent-space features of the 4-channel covariance in 7 bands
# (Track3/build_cov_table.py, `cv` block); only computed when weights.pt
# carries the fixed whitening matrices `cov_W`
COV_BANDS = [(0.5, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45)]
COV_NAMES = [f"cv{i:03d}" for i in range(10 * len(COV_BANDS))]
_IU = np.triu_indices(4)
_COEF = np.where(_IU[0] == _IU[1], 1.0, np.sqrt(2.0))


def _spd(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(np.clip(w, 1e-12, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


def cov_features(x, W):
    """x (4, 640) raw microvolts [TP9, AF7, AF8, TP10], W (7, 4, 4) -> (70,)."""
    x = np.nan_to_num(np.asarray(x, np.float64))
    x = x - x.mean(-1, keepdims=True)
    n = x.shape[-1]
    F = np.fft.rfft(x * np.hanning(n), axis=-1)
    fr = np.fft.rfftfreq(n, 1 / FS)
    out = []
    for b, (lo, hi) in enumerate(COV_BANDS):
        k = (fr >= lo) & (fr < hi)
        Fb = F[:, k]
        C = np.real(Fb @ np.conj(Fb).T) / k.sum()
        C = 0.95 * C + 0.05 * np.trace(C) / 4 * np.eye(4) + 1e-6 * np.eye(4)
        T = _spd(W[b] @ C @ W[b], np.log)
        out.append(T[_IU] * _COEF)
    return np.concatenate(out)


def _band_feats(x):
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
    sig, broad = sosfiltfilt(SOS_SIGMA, x), sosfiltfilt(SOS_BROAD, x)
    theta, delta = sosfiltfilt(SOS_THETA, x), sosfiltfilt(SOS_DELTA, x)
    k = int(0.5 * FS)
    bp = uniform_filter1d(broad ** 2, k) + EPS
    r_sig = (uniform_filter1d(sig ** 2, k) / bp)[-WIN:]
    r_th = (uniform_filter1d(theta ** 2, k) / bp)[-WIN:]
    env_all = uniform_filter1d(np.abs(hilbert(sig)), int(0.25 * FS))
    env = env_all[-WIN:]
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
    """buf (4, n): the last 640 samples are the current window, the rest is
    past signal of the same recording. Returns (len(EVENT_NAMES),)."""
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
    return np.array([out.get(n, np.nan) for n in EVENT_NAMES])


# ---------------------------------------------------------------------------
# 3. Networks (same parameter names as Track3/sweep_gru.py, validate_cnn.py)
# ---------------------------------------------------------------------------
N_DIST = 121                  # remaining time 0, 5, ..., 595 s and ">= 600"
DIST_STEP = 5.0


def dist_decision(prob, elapsed):
    """Prediction minimising the expected W-bMAE under P(remaining time).

    prob (..., 121), elapsed (...) seconds. If the remaining time is r, the
    onset is T = elapsed + r, which fixes how many windows of that night
    fall in each metric bin; the cost of an error on this window is then
    bin weight / (windows in the bin * sum of non-empty bin weights). The
    minimiser of a weighted absolute error is the weighted median.
    """
    r = DIST_STEP * torch.arange(N_DIST, dtype=prob.dtype, device=prob.device)
    T = elapsed.unsqueeze(-1) + r
    T[..., -1] += 150.0                              # ">= 600": typical excess
    n = T / DIST_STEP                                # windows before onset
    cnt = torch.stack([n.clamp(max=8.0), (n - 8).clamp(0, 10),
                       (n - 18).clamp(0, 42), (n - 60).clamp(min=0)], -1)
    bw = torch.tensor([10.0, 5.0, 3.0, 1.0], dtype=prob.dtype)
    tot = ((cnt > 0).to(prob.dtype) * bw).sum(-1)
    b = torch.bucketize(r, torch.tensor([40.0, 90.0, 300.0]), right=True)
    b = b.expand(T.shape).unsqueeze(-1)
    cost = bw[b.squeeze(-1)] / (cnt.gather(-1, b).squeeze(-1).clamp(min=1.0)
                                * tot)
    v = prob * cost
    c = v.cumsum(-1)
    k = (c >= 0.5 * c[..., -1:]).to(torch.int64).argmax(-1)
    return DIST_STEP * k.to(prob.dtype)


class FeatureGRU(nn.Module):
    """Scaled features + elapsed time -> distribution over remaining time."""

    def __init__(self, n_in, hidden, layers, dropout, cm=0):
        super().__init__()
        # cm: the scaled features are also given as contrasts with this
        # stream so far (1: running mean, 2: EMA of 24 windows, 3: both),
        # computed by SleepOnsetModel._contrast
        n_net = n_in + (n_in - 2) * bin(int(cm)).count("1")
        self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_net, hidden),
                                 nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(hidden, N_DIST))
        self.aux = nn.Linear(hidden, 1)  # "already asleep" (training only)

    def step(self, x, h):
        """x (1, 1, n_in) -> seconds (float), new state."""
        out, h = self.gru(self.inp(x), h)
        prob = torch.softmax(self.head(out), -1)
        return float(dist_decision(prob, x[..., -1] * 1500.0)), h


class Encoder(nn.Module):
    """(N, C, 640) raw microvolts -> (N, 64)."""

    def __init__(self, n_chans=2, width=32, out=64, dropout=0.1):
        super().__init__()

        def block(i, o, k, s):
            return [nn.Conv1d(i, o, k, stride=s, padding=k // 2, bias=False),
                    nn.BatchNorm1d(o), nn.GELU()]
        self.net = nn.Sequential(
            *block(n_chans, width, 33, 4),
            *block(width, width, 9, 2),
            *block(width, 2 * width, 9, 2),
            *block(2 * width, 2 * width, 5, 2), nn.Dropout(dropout))
        self.proj = nn.Sequential(nn.Linear(4 * width, out), nn.GELU())

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = torch.asinh(torch.nan_to_num(x) / 25.0)
        h = self.net(x)
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))


class CnnGRU(nn.Module):
    """Two raw derivations + elapsed time -> seconds to onset."""

    def __init__(self, hidden=64, dropout=0.2, bnmask=False):
        super().__init__()
        # bnmask: the member was trained with all-zero (padding) windows
        # kept out of the encoder; an all-zero window gets a zero embedding
        self.bnmask = bnmask
        self.enc = Encoder(2)
        self.inp = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(64 + 2, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.aux = nn.Linear(hidden, 1)  # "already asleep" (training only)

    def step(self, raw, tfeat, h):
        """raw (1, 2, 640), tfeat (1, 2) -> seconds (float), new state."""
        if self.bnmask and not bool(
                torch.nan_to_num(raw, nan=1.0).abs().amax() > 0):
            emb = raw.new_zeros(1, 64)
        else:
            emb = self.enc(raw)
        e = torch.cat([emb, tfeat], -1).unsqueeze(1)
        out, h = self.gru(self.inp(e), h)
        return float(CAP_S * torch.sigmoid(self.head(out))), h


# ---------------------------------------------------------------------------
# 4. The model object the evaluator talks to
# ---------------------------------------------------------------------------
class SleepOnsetModel:
    """Holds the trained networks (shared, read-only) and the state of one
    recording: windows seen, the 30-s signal buffer and the GRU states."""

    def __init__(self, parts=None, ch_names=None):
        self.parts = parts
        names = [str(c).upper() for c in (ch_names or MUSE_CHANNELS)]
        self.order = ([names.index(c) for c in MUSE_CHANNELS]
                      if all(c in names for c in MUSE_CHANNELS)
                      else [0, 1, 2, 3])
        self.reset_state()

    def reset_state(self):
        """Called by the evaluator at the start of every recording."""
        self.n = 0
        self.buf = []
        self.h = {}

    def __deepcopy__(self, memo):
        new = SleepOnsetModel.__new__(SleepOnsetModel)
        new.parts, new.order = self.parts, self.order
        new.n, new.buf = self.n, list(self.buf)
        new.h = {k: v.clone() for k, v in self.h.items()}
        return new

    def _contrast(self, name, z, cm):
        """Scaled features z (n,) -> z and its contrasts with the stream so
        far, as in training (sweep_gru.Net.contrast); state per recording."""
        z = torch.from_numpy(z).double()
        st = self.h.get((name, "cm"))
        if st is None:
            st = torch.zeros(3, len(z), dtype=torch.float64)
        a = float(np.exp(-1.0 / 24.0))
        st = torch.stack([st[0] + z, a * st[1] + z, a * st[2] + 1.0])
        self.h[name, "cm"] = st
        parts = [z]
        if cm & 1:
            parts.append(z - st[0] / self.n)
        if cm & 2:
            parts.append(z - st[1] / st[2])
        return torch.cat(parts).float().numpy()

    def _one(self, x):
        """x (4, 640) float32, TP9 AF7 AF8 TP10 -> seconds."""
        p = self.parts
        self.n += 1
        elapsed = self.n * WIN_S
        self.buf.append(np.asarray(x, np.float64))
        self.buf = self.buf[-BUF_WINDOWS:]
        xt = torch.from_numpy(x)
        cross = torch.stack([xt[2] - xt[0], xt[1] - xt[3]])[None]
        left = torch.stack([xt[1] - xt[0], xt[2] - xt[0]])[None]
        # sleep-stage log-probabilities, mean over the two channel orders
        emb = 0.5 * (p["stage_enc"](cross) + p["stage_enc"](cross.flip(1)))
        stage = torch.log_softmax(p["stage_head"](emb), 1)[0].numpy()
        F = np.concatenate([window_features(x[None])[0],
                            event_features(np.concatenate(self.buf, -1)),
                            stage.astype(np.float64)]
                           + ([cov_features(x, p["cov_W"])]
                              if p.get("cov_W") is not None else []))
        tf = np.array([[np.log1p(elapsed / 60.0) / 3.0, elapsed / 1500.0]]
                      ).astype(np.float32)
        tft = torch.from_numpy(tf)
        members = []
        for name, m in p["members"].items():
            preds = []
            if m["kind"] == "gru":
                Z = np.clip((F[m["use"]] - m["med"]) / m["scale"],
                            -Z_CLIP, Z_CLIP)
                Z = np.nan_to_num(Z, nan=0.0).astype(np.float32)
                if m["cm"]:
                    Z = self._contrast(name, Z, m["cm"])
                inp = torch.from_numpy(np.concatenate([Z, tf[0]])
                                       ).view(1, 1, -1)
                for k, net in enumerate(m["nets"]):
                    s, self.h[name, k] = net.step(inp, self.h.get((name, k)))
                    preds.append(s)
            else:
                raw = left if m["ref"] == "left" else cross
                for k, net in enumerate(m["nets"]):
                    s, self.h[name, k] = net.step(raw, tft,
                                                  self.h.get((name, k)))
                    preds.append(s)
            members.append(np.mean(preds))
        return float(np.mean(members))

    def predict(self, X):
        X = np.asarray(to_numpy(X), np.float32)
        if self.parts is None:
            return np.full(len(X), FALLBACK_S)
        out = np.empty(len(X))
        with torch.no_grad():
            for i, x in enumerate(X):    # windows arrive in time order
                out[i] = self._one(np.ascontiguousarray(x[self.order]))
        return np.clip(out, 0.0, CAP_S)


def load_parts(path):
    """weights.pt -> networks and scalers, all on the CPU, in eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    enc, head = Encoder(2), nn.Linear(64, 5)
    enc.load_state_dict(ck["stage_enc"])
    head.load_state_dict(ck["stage_head"])
    members = {}
    for name in ck["order"]:
        d = ck["members"][name]
        if d["kind"] == "gru":
            cfg = d["cfg"]
            cm = int(cfg.get("cm", 0))
            nets = [FeatureGRU(len(d["cols"]) + 2, int(cfg["h"]),
                               int(cfg["L"]), float(cfg["do"]), cm)
                    for _ in d["seeds"]]
            m = dict(kind="gru", cm=cm,
                     use=[(ALL_NAMES + COV_NAMES).index(c)
                          for c in d["cols"]],
                     med=d["med"].numpy(), scale=d["scale"].numpy())
        else:
            nets = [CnnGRU(int(d["hidden"]),
                           bnmask=bool(d.get("bnmask", False)))
                    for _ in d["seeds"]]
            m = dict(kind="cnn", ref=d["ref"])
        for net, state in zip(nets, d["seeds"]):
            net.load_state_dict(state)
            net.eval()
        m["nets"] = nets
        members[name] = m
    cov_W = ck.get("cov_W")
    return dict(stage_enc=enc.eval(), stage_head=head.eval(), members=members,
                cov_W=None if cov_W is None else cov_W.numpy())


# ---------------------------------------------------------------------------
# 5. Competition Solver (what Codabench / benchopt loads)
# ---------------------------------------------------------------------------
class Solver(CompetSolver):

    name = "Nocturne"

    def load_model(self, meta):
        # One window at a time through small networks: one thread is faster
        # than many (15 vs 22 ms per window locally) and reproducible.
        torch.set_num_threads(1)
        path = meta["submission_dir"] / "weights.pt"
        parts = load_parts(path) if path.exists() else None
        return SleepOnsetModel(parts, meta.get("ch_names"))
