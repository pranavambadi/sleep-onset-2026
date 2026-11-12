"""Track 03 (Sleep Onset): physiology features + a small GRU ensemble.

How it works
------------
Every 5-s Muse window (4 channels x 640 samples, raw microvolts) becomes the
same ~40 interpretable features as the gradient-boosting starter (band
powers, relative powers, spectral entropy/edge, theta/alpha and slow/fast
ratios, line length, eye-movement proxies, signal-quality count), averaged
over the valid channels of each pair (posterior TP9/TP10, frontal AF7/AF8).
Each feature is robust-scaled with a median/IQR fitted on the training
windows; elapsed time (window count x 5 s) is appended.

A 1-layer GRU reads that vector once per window and carries its hidden state
through the recording, so it learns its own temporal context (how the night
is evolving) instead of hand-built running averages. Three GRUs trained with
different seeds are averaged. Training uses an absolute-error loss with
per-window weights that make it equal to the competition's W-bMAE.

Local cross-validation (Nov 11, Track3/validate_gru.py, 5 folds): GRU after
20 epochs 42.3 FINAL (unseen 45.5, seen 39.1) vs 50.4 for the GBM
(sealed-1 = 50.64). More epochs overfit unseen sleepers.

Everything inference needs is this file plus ``weights.pt`` (plain tensors,
loaded with ``weights_only=True``; no scikit-learn pickle to break across
versions). Uses numpy, scipy and torch, all in the Codabench image.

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

import numpy as np
import torch
from scipy.signal import detrend, welch
from torch import nn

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

# GRU settings (chosen with Track3/validate_gru.py, Nov 11)
GRU_HIDDEN = 64
GRU_DROPOUT = 0.2
GRU_EPOCHS = 20               # 40 and 80 overfit unseen sleepers in CV
GRU_LR = 2e-3
GRU_BATCH = 32
GRU_SEEDS = (0, 1, 2)         # ensemble: steadier scores (+/-2 sigma audit)
Z_CLIP = 5.0                  # robust z-scores are clipped to +/- this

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
# 2. Network inputs: robust z-scores of the window features + elapsed time
# ---------------------------------------------------------------------------
def fit_scaler(F):
    """Median and IQR-based scale per feature, from TRAINING windows only."""
    med = np.nanmedian(F, 0)
    q75, q25 = np.nanpercentile(F, [75, 25], 0)
    scale = (q75 - q25) / 1.349
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    med[~np.isfinite(med)] = 0.0
    return med.astype(np.float64), scale.astype(np.float64)


def gru_inputs(F, elapsed, med, scale):
    """(N, F) features + (N,) elapsed seconds -> (N, F + 2) float32.

    NaN (both channels of a pair invalid) becomes 0 = a typical value; the
    n_valid_channels feature tells the network that it happened.
    """
    Z = np.clip((F - med) / scale, -Z_CLIP, Z_CLIP)
    Z = np.nan_to_num(Z, nan=0.0)
    e = np.asarray(elapsed, dtype=np.float64).reshape(-1, 1)
    t = np.concatenate([np.log1p(e / 60.0) / 3.0, e / 1500.0], 1)
    return np.concatenate([Z, t], 1).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. The network
# ---------------------------------------------------------------------------
class SleepGRU(nn.Module):
    def __init__(self, n_in, hidden=GRU_HIDDEN, dropout=GRU_DROPOUT):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(n_in, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, h=None):
        """x: (B, T, n_in) -> seconds to onset (B, T), new hidden state.

        A forward GRU is causal: the output at step t depends only on steps
        <= t, so one pass over a whole recording equals streaming it.
        """
        out, h = self.gru(self.inp(x), h)
        return CAP_S * torch.sigmoid(self.head(out).squeeze(-1)), h


# ---------------------------------------------------------------------------
# 4. Metric-matched training weights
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




# ---------------------------------------------------------------------------
# 5. Training data and training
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




def build_window_table(loader, sfreq, ch_names, log=print):
    """Return dict(F, elapsed, y, recording, subject, onset), time-ordered."""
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

    # Elapsed time exactly as inference computes it: windows seen x 5 s
    elapsed = np.empty(len(rec))
    n_gappy = 0
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        elapsed[idx] = (np.arange(len(idx)) + 1) * WIN_S
        steps = np.diff(onset[idx])
        if onset[idx[0]] > 1e-6 or np.any(np.abs(steps - WIN_S) > 1e-3):
            n_gappy += 1
    if n_gappy:
        log(f"[features] warning: {n_gappy} recordings don't tile 0, 5, 10 s"
            " ... ; check onset units/coverage before trusting elapsed time")
    log(f"[features] {len(F)} windows, {len(np.unique(rec))} recordings, "
        f"{len(np.unique(sub))} sleepers, {F.shape[1]} features")
    return dict(F=F, elapsed=elapsed, y=np.clip(y, 0, CAP_S), recording=rec,
                subject=sub, onset=onset)


def table_from_gbm_cache(path, ch_names=None):
    """Reuse the GBM run's feature_table.npz (same feature code) to skip
    feature extraction: its columns are [elapsed, log_elapsed, F..., ...]."""
    t = np.load(path)
    nf = len(feature_names(ch_names))
    order = np.lexsort((t["onset"], t["recording"]))
    return dict(F=t["X"][order, 2:2 + nf], elapsed=t["X"][order, 0],
                y=t["y"][order], recording=t["recording"][order],
                subject=t["subject"][order], onset=t["onset"][order])


def _sequences(rec):
    """Row indices per recording (rows already grouped and time-ordered)."""
    cuts = np.flatnonzero(np.diff(rec)) + 1
    return np.split(np.arange(len(rec)), cuts)


def _pad(seqs, arrays, device):
    """Stack ragged sequences, zero-padded at the END. Padding never feeds
    into earlier steps of a forward GRU, and padded steps get weight 0."""
    T = max(len(s) for s in seqs)
    out = []
    for a in arrays:
        buf = np.zeros((len(seqs), T) + a.shape[1:], np.float32)
        for i, s in enumerate(seqs):
            buf[i, :len(s)] = a[s]
        out.append(torch.from_numpy(buf).to(device))
    return out


def train_gru(inp, y, w, seqs, seed, epochs=GRU_EPOCHS, device="cpu",
              log=print):
    """Weighted L1 (== W-bMAE on the training set), AdamW, cosine LR."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SleepGRU(inp.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=GRU_LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = y.astype(np.float32)
    w = w.astype(np.float32)
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(seqs))
        tot = 0.0
        for b in range(0, len(order), GRU_BATCH):
            chunk = [seqs[i] for i in order[b:b + GRU_BATCH]]
            x, yt, wt = _pad(chunk, [inp, y, w], device)
            p, _ = net(x)
            loss = (wt * (p - yt).abs()).sum() / wt.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(chunk)
        sched.step()
        if ep % 5 == 0 or ep == epochs:
            log(f"[gru seed {seed}] epoch {ep}/{epochs} "
                f"train loss {tot / len(seqs):.1f}")
    return net.cpu().eval()


# ---------------------------------------------------------------------------
# 6. The model object the evaluator talks to
# ---------------------------------------------------------------------------
class SleepOnsetModel:
    def __init__(self, nets=None, med=None, scale=None, sfreq=128.0,
                 ch_names=None):
        self.nets = list(nets or [])
        self.med, self.scale = med, scale
        self.sfreq = float(sfreq)
        self.ch_names = list(ch_names or MUSE_CHANNELS)
        self.reset_state()

    def reset_state(self):
        """Called by the evaluator at the start of every recording."""
        self.n = 0
        self.h = [None] * len(self.nets)

    def __deepcopy__(self, memo):
        # The trained networks are read-only at inference: share them; copy
        # only the per-recording state.
        new = SleepOnsetModel(self.nets, self.med, self.scale, self.sfreq,
                              self.ch_names)
        new.n = self.n
        new.h = [None if h is None else h.clone() for h in self.h]
        return new

    def predict(self, X):
        F = window_features(to_numpy(X), self.sfreq, self.ch_names)
        if not self.nets:
            return np.full(len(F), FALLBACK_S)
        out = np.empty(len(F))
        with torch.no_grad():
            for i, f in enumerate(F):        # windows arrive in time order
                self.n += 1
                x = gru_inputs(f[None], [self.n * WIN_S], self.med,
                               self.scale)
                x = torch.from_numpy(x).view(1, 1, -1)
                ps = []
                for k, net in enumerate(self.nets):
                    p, self.h[k] = net(x, self.h[k])
                    ps.append(float(p))
                out[i] = np.mean(ps)
        return np.clip(out, 0.0, CAP_S)


# ---------------------------------------------------------------------------
# 7. Competition Solver (what Codabench / benchopt loads)
# ---------------------------------------------------------------------------
class Solver(CompetSolver):

    name = "Lullaby"

    def load_model(self, meta):
        sfreq = meta.get("sfreq", 128.0)
        ch_names = meta.get("ch_names")
        path = meta["submission_dir"] / "weights.pt"
        if not path.exists():
            return SleepOnsetModel(None, sfreq=sfreq, ch_names=ch_names)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        nets = []
        for state in ck["nets"]:
            net = SleepGRU(int(ck["n_in"]), int(ck["hidden"]),
                           float(ck["dropout"]))
            net.load_state_dict(state)
            nets.append(net.eval())
        return SleepOnsetModel(nets, ck["med"].numpy(), ck["scale"].numpy(),
                               sfreq, ch_names)

    def fit(self, model, train_loader):
        reuse = os.environ.get("SLEEP_REUSE_TABLE")
        if reuse:   # the GBM run's feature_table.npz: skips feature extraction
            print(f"[fit] reusing features from {reuse}")
            tab = table_from_gbm_cache(reuse, model.ch_names)
        else:
            tab = build_window_table(train_loader, model.sfreq, model.ch_names)
            cache = os.environ.get("SLEEP_GRU_CACHE", "gru_feature_table.npz")
            np.savez_compressed(cache, **tab)        # keep OUT of the ZIP
            print(f"[fit] window table cached at {os.path.abspath(cache)}")

        med, scale = fit_scaler(tab["F"])
        inp = gru_inputs(tab["F"], tab["elapsed"], med, scale)
        w = metric_weights(tab["y"], tab["recording"])
        seqs = _sequences(tab["recording"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.nets = [train_gru(inp, tab["y"], w, seqs, seed, device=device)
                      for seed in GRU_SEEDS]
        model.med, model.scale = med, scale
        model.reset_state()

    def save_model(self, model, path):
        n_in = model.nets[0].inp[1].in_features
        torch.save(dict(nets=[n.state_dict() for n in model.nets],
                        n_in=n_in, hidden=GRU_HIDDEN, dropout=GRU_DROPOUT,
                        med=torch.from_numpy(model.med),
                        scale=torch.from_numpy(model.scale)),
                   path / "weights.pt")
