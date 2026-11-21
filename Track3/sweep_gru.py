"""Workstream 1: GRU variants on the cached feature table, with per-bin errors.

Run from the repo root:

    python Track3/sweep_gru.py --grid epochs          # 10/15/20/25/30, 3 seeds
    python Track3/sweep_gru.py --grid arch            # hidden, layers, dropout, wd
    python Track3/sweep_gru.py --grid inputs          # + context columns
    python Track3/sweep_gru.py --grid target          # log1p / ordinal targets
    python Track3/sweep_gru.py --configs "h=128,ep=15;h=32,ep=15"

Differences from validate_gru.py:
- every epoch budget is its OWN run with its own cosine schedule (in
  validate_gru.py "gru@20" is epoch 20 of the longest schedule, which is not
  what physio_gru.py trains);
- reports the 3-seed ensemble AND the mean +/- sd of single seeds, so we know
  how big a difference has to be before it means anything;
- reports the mean absolute error inside each true-target bin.

Same splits as validate.py (5 unseen folds grouped by sleeper + the seen
split). Scalers are fit on the training rows of each split only. Out-of-fold
predictions are saved to --out (default: outputs dir, git-ignored) so later
analyses don't need to retrain.

Config keys (defaults = the Lullaby solver):
  h=64 hidden | L=1 GRU layers | do=0.2 dropout | wd=0.01 weight decay
  ep=20 epochs | lr=0.002 | inp=now (or ctx: + EMA/baseline/trend columns)
  tgt=lin (sigmoid x 600, weighted L1) | log (weighted L1 on log1p seconds)
      | ord (120 ordinal thresholds every 5 s, weighted BCE, median readout)
      | dist (121-class distribution over remaining time in 5-s steps, the
        last class = 600 s or more; UNWEIGHTED cross-entropy, then the
        prediction that minimises the expected W-bMAE under it)
  cols="" extra column groups, "+"-separated name prefixes, for tables that
      carry a `names` array (build_event_table.py), e.g. cols=fm_sp+fm_kc+sem
      or cols=all for every extra column
  aux=0.0 weight of an auxiliary "already asleep" output trained on the
      post-onset windows of a full table (build_full_table.py). Training-time
      only: test sequences never contain post-onset windows
  nz=0.0 fraction of TRAINING nights treated as noisy; nzm=drop removes
      them from training, nzm=down keeps them at weight 0.3 (needs aux>0),
      nzm=rand removes the same number of random nights (control). Noise
      score: see night_noise(). Test nights are never removed or reweighted
  frac=1.0 fraction of TRAINING sleepers kept (learning curve: how much
      would more labelled nights help?)
"""

import argparse
import copy
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch import nn

from validate import seen_split, unseen_splits, wbmae  # noqa: E402 (sets sys.path)
from validate_gru import Standardizer, _pad, sequences  # noqa: E402
from physio_gbm import (BIN_EDGES, CAP_S, feature_names,  # noqa: E402
                        metric_weights)

DEFAULTS = dict(h=64, L=1, do=0.2, wd=1e-2, ep=20, lr=2e-3, inp="now",
                tgt="lin", frac=1.0, cols="", aux=0.0, nz=0.0, nzm="drop",
                gam=0.0, sp=0, tw=0.0, twm="far", wide=0, lam=1.0,
                nsp=0.0, nk=6, sm=0.0, hc=0.0, hl=0.0, hev=0, noel=0,
                sid=0, cm=0, cmt=24.0, ext="", arch="gru")
ORD_STEP = 5.0
ORD_THR = np.arange(ORD_STEP / 2, CAP_S, ORD_STEP, dtype=np.float32)  # 120
LOG_CAP = float(np.log1p(CAP_S))

N_DIST = 121                 # remaining time 0, 5, ..., 595 s and ">= 600"
N_POST = 60                  # sp=1: 5, 10, ..., 300 s AFTER onset (training)
N_WIDE = 301                 # wide=1: remaining time 0, 5, ..., 1500 s
TD_WARMUP, TD_DECAY = 5, 0.97    # lam < 1: epochs on hard labels; target EMA
# Sealed streams lose their opening minutes (organizers, Nov 16; the length
# is not published). hc > 0 trains on nights whose first U(0, hc) seconds are
# removed (U(hl, hc) with hl > 0), elapsed time counted from the first
# window kept; hc > 0 or
# hev=1 also scores the test nights with these fixed cuts (seconds).
EVAL_CUTS = (0, 120, 300, 600)
MIN_KEEP = 2                     # training: windows left before onset
EVAL_KEEP = 1                    # test: nights with nothing left drop out
# Event features of a stream that starts late: the 30-s buffer is short for
# the first 5 windows (build_warm_table.py); used for every head-cut night
WARM = "tracks/sleep_onset/data/full_table_warm.npz"
N_WARM = 5


def dist_decision(prob, elapsed, power=1.0, excess=150.0):
    """Prediction minimising the expected W-bMAE under P(remaining time).

    prob (..., 121), elapsed (...) seconds. If the remaining time is r, the
    onset is T = elapsed + r, which fixes how many windows of that night
    fall in each metric bin; the cost of an error on this window is then
    bin weight / (windows in the bin * sum of non-empty bin weights). The
    minimiser of a weighted absolute error is the weighted median.
    """
    n_cls = prob.shape[-1]           # 121, or 301 (wide: exact up to 1500 s)
    r = ORD_STEP * torch.arange(n_cls, dtype=prob.dtype, device=prob.device)
    T = elapsed.unsqueeze(-1) + r
    if n_cls == N_DIST:
        T[..., -1] += excess                         # ">= 600": typical excess
    n = T / ORD_STEP                                 # windows before onset
    cnt = torch.stack([n.clamp(max=8.0), (n - 8).clamp(0, 10),
                       (n - 18).clamp(0, 42), (n - 60).clamp(min=0)], -1)
    bw = torch.tensor([10.0, 5.0, 3.0, 1.0], dtype=prob.dtype)
    tot = ((cnt > 0).to(prob.dtype) * bw).sum(-1)
    b = torch.bucketize(r, torch.tensor([40.0, 90.0, 300.0]), right=True)
    b = b.expand(T.shape).unsqueeze(-1)
    cost = bw[b.squeeze(-1)] / (cnt.gather(-1, b).squeeze(-1).clamp(min=1.0)
                                * tot)
    if power != 1.0:                 # gam: part of the weight is in the loss
        cost = cost ** power
    v = prob * cost
    c = v.cumsum(-1)
    k = (c >= 0.5 * c[..., -1:]).to(torch.int64).argmax(-1)
    return (ORD_STEP * k.to(prob.dtype)).clamp(max=CAP_S)


GRIDS = {
    "epochs": "ep=10;ep=15;ep=20;ep=25;ep=30",
    "arch": ("h=32;h=128;L=2;do=0.1;do=0.3;do=0.4;wd=0.0;wd=0.1;"
             "h=128,do=0.4;h=32,do=0.1"),
    "inputs": "inp=ctx;inp=ctx,do=0.4;inp=ctx,h=128,do=0.4",
    "target": "tgt=log;tgt=ord;tgt=ord,h=128",
    "data": "frac=0.25;frac=0.5;frac=0.75",
    # needs --table tracks/sleep_onset/data/full_table.npz
    "aux": "cols=all;cols=all,aux=0.3;cols=all,aux=1.0;cols=all,aux=3.0",
    # needs --table tracks/sleep_onset/data/event_table.npz
    "events": ("cols=;cols=all;cols=fm_logpow+fm_relpow+fm_theta+fm_slow;"
               "cols=fm_sp+fm_th+fm_kc;cols=fm_ap+fm_al+post_ap+post_al;"
               "cols=sem+blink"),
}


def parse_config(s):
    cfg = dict(DEFAULTS)
    for kv in filter(None, s.split(",")):
        k, v = kv.split("=")
        cfg[k] = type(DEFAULTS[k])(v)
    return cfg


def config_name(cfg):
    diff = [f"{k}={cfg[k]}" for k in DEFAULTS if cfg[k] != DEFAULTS[k]]
    return ",".join(diff) or "default"


# ---------------------------------------------------------------------------
# Inputs and model
# ---------------------------------------------------------------------------
def make_inputs(X, tr, kind, cols="", names=None, fit_X=None):
    """Network inputs; the scaler sees training rows only (of fit_X if
    given: the full-stream table, when X holds late-start features)."""
    n_feat = len(feature_names())
    if names is None:                    # feature_table.npz (GBM cache)
        use = np.arange(2, 2 + n_feat if kind == "now" else X.shape[1])
    else:                                # event table: now + chosen groups
        only = cols.startswith("!")      # "!a+b": these groups only, no
        pre = tuple(p for p in cols.lstrip("!").split("+") if p)  # window
        use = [j for j in range(2, len(names))  # features (power-free)
               if (j < 2 + n_feat and not only) or cols == "all"
               or (pre and str(names[j]).startswith(pre))]
    F = X[:, use]
    std = Standardizer().fit(F[tr] if fit_X is None else fit_X[tr][:, use])
    elapsed = X[:, 0:1]
    t = np.concatenate([np.log1p(elapsed / 60.0) / 3.0, elapsed / 1500.0], 1)
    return np.concatenate([std.transform(F), t.astype(np.float32)], 1)


class CausalTCN(nn.Module):
    """arch=tcn: residual blocks of a causal dilated convolution (kernel 3,
    dilations 1, 2, ..., 64: receptive field 255 windows = 21 min) and a
    1x1 convolution, pre-LayerNorm. Left padding only, so the output at
    window t depends on windows <= t; the right padding of a batch never
    reaches earlier windows. Streaming needs a buffer of the last 254
    windows' inputs."""

    def __init__(self, h, do, dil=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.dil = dil
        self.norm = nn.ModuleList(nn.LayerNorm(h) for _ in dil)
        self.conv = nn.ModuleList(nn.Conv1d(h, h, 3, dilation=d) for d in dil)
        self.mix = nn.ModuleList(nn.Conv1d(h, h, 1) for _ in dil)
        self.drop = nn.Dropout(do)
        self.out = nn.LayerNorm(h)

    def forward(self, x):                            # (B, T, h)
        for d, nm, cv, mx in zip(self.dil, self.norm, self.conv, self.mix):
            z = nm(x).transpose(1, 2)
            z = cv(nn.functional.pad(z, (2 * d, 0)))
            z = mx(self.drop(nn.functional.gelu(z)))
            x = x + self.drop(z.transpose(1, 2))
        return self.out(x)


class CausalTF(nn.Module):
    """arch=tf: Transformer encoder with a causal mask over the windows of
    the stream so far (no position encoding: order comes from the mask and
    the elapsed-time inputs, so a head cut needs nothing special)."""

    def __init__(self, h, do, layers):
        super().__init__()
        layer = nn.TransformerEncoderLayer(h, 4, 2 * h, do, batch_first=True,
                                           norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers,
                                         enable_nested_tensor=False)
        self.out = nn.LayerNorm(h)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        return self.out(self.enc(x, mask=mask))


class Net(nn.Module):
    def __init__(self, n_in, cfg):
        super().__init__()
        h, do = cfg["h"], cfg["do"]
        self.tgt = cfg["tgt"]
        self.gam, self.sp = cfg.get("gam", 0.0), cfg.get("sp", 0)
        self.nm = N_WIDE if cfg.get("wide", 0) else N_DIST   # classes r >= 0
        # cm: contrast of every input feature with this stream so far
        # (1: running mean since the first window, 2: 2-min EMA, 3: both),
        # computed inside the network, so it restarts at a head cut
        self.cm = cfg.get("cm", 0)
        self.cmt = cfg.get("cmt", 24.0)     # EMA time constant, windows
        n_net = n_in + (n_in - 2) * (bin(self.cm).count("1"))
        self.inp = nn.Sequential(nn.Dropout(do), nn.Linear(n_net, h), nn.GELU())
        self.arch = cfg.get("arch", "gru")
        if self.arch == "gru":
            self.gru = nn.GRU(h, h, num_layers=cfg["L"], batch_first=True,
                              dropout=do if cfg["L"] > 1 else 0.0)
        elif self.arch == "tcn":
            self.seq = CausalTCN(h, do)
        elif self.arch == "tf":
            self.seq = CausalTF(h, do, cfg["L"])
        else:
            raise ValueError(self.arch)
        n_out = {"ord": len(ORD_THR),
                 "dist": self.nm + N_POST * self.sp}.get(self.tgt, 1)
        self.head = nn.Sequential(nn.Dropout(do), nn.Linear(h, n_out))
        self.aux = nn.Linear(h, 1) if cfg["aux"] > 0 else None
        # nsp > 0 (training only): predict the mean input features of the
        # next nk windows from the state, as a self-supervised extra loss
        self.fut = (nn.Linear(h, n_in - 2) if cfg.get("nsp", 0.0) > 0
                    else None)
        self.sm = cfg.get("sm", 0.0)     # label smoothing: sd in classes
        self.noel = cfg.get("noel", 0)   # 1: no elapsed-time inputs
        self.last = None

    def future_loss(self, x, lens, k):
        """Smooth-L1 between fut(state at t) and the mean of the inputs of
        windows t+1 .. t+k, where all k exist in the training sequence."""
        f = x[..., :-2]
        c = torch.cat([torch.zeros_like(f[:, :1]), f.cumsum(1)], 1)
        T = f.shape[1]
        if T <= k:
            return f.sum() * 0.0
        tgt = (c[:, k + 1:] - c[:, 1:T - k + 1]) / k        # t = 0 .. T-k-1
        ok = (torch.arange(T - k).unsqueeze(0)
              < (torch.as_tensor(lens).unsqueeze(1) - k)).float()
        e = nn.functional.smooth_l1_loss(self.fut(self.last[:, :T - k]), tgt,
                                         reduction="none").mean(-1)
        return (ok * e).sum() / ok.sum().clamp(min=1.0)

    def contrast(self, x):
        f, t = x[..., :-2], x[..., -2:]
        T = f.shape[1]
        parts = [f]
        if self.cm & 1:                  # f - mean of windows 1..t
            n = torch.arange(1, T + 1, dtype=f.dtype).view(1, T, 1)
            parts.append(f - f.cumsum(1) / n)
        if self.cm & 2:                  # f - EMA (time constant 24 windows)
            a = float(np.exp(-1.0 / self.cmt))
            k = torch.arange(T, dtype=torch.float64).view(1, T, 1)
            num = (f.double() * a ** (-k)).cumsum(1) * a ** k
            den = (a ** (-k)).cumsum(1) * a ** k
            parts.append(f - (num / den).to(f.dtype))
        return torch.cat(parts + [t], -1)

    def forward(self, x, with_aux=False):
        if self.noel:
            x = torch.cat([x[..., :-2], torch.zeros_like(x[..., -2:])], -1)
        if self.cm:
            x = self.contrast(x)
        if self.arch == "gru":
            out, _ = self.gru(self.inp(x))
        else:
            out = self.seq(self.inp(x))
        self.last = out
        z = self.head(out)                          # raw outputs (B, T, n_out)
        return (z, self.aux(out).squeeze(-1)) if with_aux else z

    def loss(self, z, y, w, q=None, g=None):
        """g: soft targets (B, T, classes) for tgt=dist (lam < 1)."""
        if self.tgt == "lin":
            e = (CAP_S * torch.sigmoid(z.squeeze(-1)) - y).abs()
        elif self.tgt == "log":
            e = (LOG_CAP * torch.sigmoid(z.squeeze(-1)) - torch.log1p(y)).abs()
            e = e * 100.0                           # comparable loss scale
        elif self.tgt == "dist":
            lab = torch.clamp(torch.round(y / ORD_STEP), 0, self.nm - 1)
            if self.sp:          # post-onset rows carry -(seconds since onset)
                since = torch.clamp(torch.ceil(-y / ORD_STEP) - 1, 0,
                                    N_POST - 1)
                lab = torch.where(y < 0, self.nm + since, lab)
            if g is None and self.sm > 0 and self.training:
                # soft labels: a Gaussian of sd `sm` classes (5 s each)
                # around the label (the onset label itself is only good to
                # about +/-30 s). The mass below 0 s goes to class 0 and the
                # mass beyond the grid to the last class, as clipping the
                # noisy remaining time would do (no renormalising, which
                # would push the last 40 s late). The last class (">= 600")
                # and post-onset classes stay hard
                pad = int(np.ceil(4 * self.sm))
                k = torch.arange(-pad, self.nm + pad, dtype=z.dtype)
                ge = torch.exp(-0.5 * ((k - lab.unsqueeze(-1)) / self.sm) ** 2)
                ge = ge / ge.sum(-1, keepdim=True)
                g = ge[..., pad:pad + self.nm].clone()
                g[..., 0] += ge[..., :pad].sum(-1)
                g[..., -1] += ge[..., pad + self.nm:].sum(-1)
                hard = (lab >= self.nm - 1).unsqueeze(-1)
                g = torch.where(hard, nn.functional.one_hot(
                    lab.long().clamp(max=self.nm - 1), self.nm).to(z.dtype),
                    g)
                if z.shape[-1] > self.nm:
                    g = torch.cat([g, torch.zeros_like(z[..., self.nm:])], -1)
            if g is not None:
                e = -(g * torch.log_softmax(z, -1)).sum(-1) * 20.0
            else:
                e = nn.functional.cross_entropy(
                    z.flatten(0, 1), lab.long().flatten(),
                    reduction="none").view_as(y) * 20.0
            if self.gam > 0:     # metric weight ** gam here, the rest in the
                w = torch.where(w > 0, w.clamp(min=1e-8) ** self.gam,  # decision
                                torch.zeros_like(w))
            else:                # every window counts once
                w = ((w > 0) | (y < 0)).float()
        else:
            thr = torch.as_tensor(ORD_THR, device=y.device)
            lab = (y.unsqueeze(-1) > thr).float()
            e = nn.functional.binary_cross_entropy_with_logits(
                z, lab, reduction="none").mean(-1) * 100.0
        if q is not None:                           # per-night weights
            w = w * q
        return (w * e).sum() / w.sum()

    def seconds(self, z, elapsed=None):
        if self.tgt == "dist":   # the stream stops at onset: condition on r >= 0
            return dist_decision(torch.softmax(z[..., :self.nm], -1), elapsed,
                                 1.0 - self.gam)
        if self.tgt == "lin":
            return CAP_S * torch.sigmoid(z.squeeze(-1))
        if self.tgt == "log":
            return torch.expm1(LOG_CAP * torch.sigmoid(z.squeeze(-1)))
        return ORD_STEP * (z > 0).float().sum(-1)   # median of the ordinal CDF


def warp_night(s, y, asleep, rng, tw, mode):
    """tw > 0: stretch or shorten one training night by exp(U(-tw, tw)).

    mode "far" resamples only the windows more than 300 s before onset (the
    last 5 min keep their own time course); "all" every pre-onset window.
    Windows are repeated or skipped. Returns the row indices, the targets
    and the elapsed-time inputs of the new, longer or shorter night.
    """
    ys = y[s]
    pre = np.ones(len(s), bool) if asleep is None else asleep[s] == 0
    n_pre = int(pre.sum())
    k = int((pre & (ys >= 300.0)).sum()) if mode == "far" else n_pre
    k2 = max(1, int(round(k * np.exp(rng.uniform(-tw, tw)))))
    if k < 2 or not 12 <= n_pre + k2 - k <= 300:     # onset stays 60-1500 s
        k2 = k
    idx = np.concatenate([s[np.floor(np.linspace(0, max(k - 1, 0), k2))
                            .astype(int)] if k else s[:0], s[k:]])
    yn = y[idx].copy()
    if k:
        base = ys[k] if k < n_pre else ys[k - 1] - 5.0
        yn[:k2] = np.clip(base + 5.0 * (k2 - np.arange(k2)), 0, CAP_S)
    e = 5.0 * np.arange(1, len(idx) + 1)
    t = np.stack([np.log1p(e / 60.0) / 3.0, e / 1500.0], 1)
    return idx, yn.astype(np.float32), t.astype(np.float32)


def time_inputs(n):
    e = 5.0 * np.arange(1, n + 1)
    return np.stack([np.log1p(e / 60.0) / 3.0, e / 1500.0],
                    1).astype(np.float32)


def cut_night(s, y, asleep, rng, hc, hl=0.0):
    """hc > 0: drop the first U(0, hc) seconds of one training night (at
    least MIN_KEEP pre-onset windows stay). Returns the rows kept, their
    targets (unchanged) and elapsed-time inputs counted from the cut."""
    n_pre = len(s) if asleep is None else int((asleep[s] == 0).sum())
    k = min(int(rng.uniform(hl, hc) // 5), max(n_pre - MIN_KEEP, 0))
    idx = s[k:]
    return idx, y[idx], time_inputs(len(idx)), k


def head_cut(seqs, cut):
    """Test nights without their first `cut` seconds; nights with no window
    left before onset drop out."""
    k = int(cut // 5)
    return [q[k:] for q in seqs if len(q) - k >= EVAL_KEEP]


def set_warm(x, i, idx, warm):
    """Row i of a padded batch holds a night that starts late: its first
    windows get the short-buffer event features."""
    if warm is not None:
        n = min(len(warm), len(idx))
        x[i, :n, :-2] = warm[torch.arange(n), torch.as_tensor(idx[:n]),
                             :-2].float()


def warm_inputs(X, tr, cfg, names, table=None):
    """(N_WARM, rows, n_in) network inputs with the late-start event
    features (build_warm_table.py), scaled like the full-stream inputs.
    Breathing groups (cols=...+br060, build_breath_table.py) bring their own
    late-start values for their first L windows; the inputs then cover
    max(N_WARM, L) positions and are stored as float16."""
    if names is None or not os.path.exists(WARM):
        return None
    wt = np.load(WARM)
    sn = [str(n) for n in names]
    ev = [sn.index(str(n)) for n in wt["names"]]
    longw = []
    for p in cfg["cols"].lstrip("!").split("+"):
        if p.startswith("br") and table is not None:
            a = np.load(table.replace(".npz", f"_{p}_warm.npy"), mmap_mode="r")
            longw.append(([j for j, n in enumerate(sn)
                           if n.startswith(p + "_")], a))
    n_w = max([N_WARM] + [a.shape[0] for _, a in longw])
    warm = []
    for j in range(n_w):
        Xw = X.copy()
        if j < N_WARM:
            Xw[:, ev] = wt["warm"][j]
        for cols, a in longw:
            if j < a.shape[0]:
                Xw[:, cols] = a[j]
        warm.append(make_inputs(Xw, tr, cfg["inp"], cfg["cols"], names,
                                fit_X=X).astype(
                                    np.float16 if longw else np.float32))
    return torch.from_numpy(np.stack(warm))


def sleeper_prior(rec, sub, post, tr):
    """sid=1, an ORACLE test (the sleeper's identity is given): for every
    night, the mean log onset time of the same sleeper's OTHER TRAINING
    nights, whether there is any, and how many (capped at 4). Three columns
    per row. Sleepers without another training night get zeros, as every
    test night of an unseen sleeper does."""
    pre = np.ones(len(rec), bool) if post is None else ~post
    nights, first = np.unique(rec, return_index=True)
    T = np.array([5.0 * np.sum(pre & (rec == r)) for r in nights])
    S = sub[first]
    in_tr = np.isin(nights, np.unique(rec[tr]))
    out = np.zeros((len(rec), 3), np.float32)
    for i, r in enumerate(nights):
        o = in_tr & (S == S[i])
        o[i] = False
        if o.any():
            out[rec == r] = (np.log(T[o] / 690.0).mean(), 1.0,
                             min(int(o.sum()), 4) / 4.0)
    return out


def add_cols(a, extra):
    """Extra input columns, placed before the two elapsed-time columns."""
    return np.concatenate([a[:, :-2], extra, a[:, -2:]], 1)


def td_targets(pbar, lab, n_pre, lam):
    """lam < 1: lambda-return targets, built backwards over each night.

    pbar (B, T, C): the target network's P(remaining time) at every window.
    The last pre-onset window keeps its label; before it, the target is the
    next window's (lam * target + (1 - lam) * prediction) moved one class
    later, since 5 s more remain. lam = 1 gives back the one-hot labels.
    """
    B, T, C = pbar.shape
    G = torch.zeros_like(pbar)
    onehot = nn.functional.one_hot(lab.long(), C).to(pbar.dtype)
    for t in range(T - 1, -1, -1):
        last = (n_pre - 1 == t).unsqueeze(-1)
        G[:, t] = torch.where(last, onehot[:, t], G[:, t])
        if t + 1 < T:
            boot = (1 - lam) * pbar[:, t + 1] + lam * G[:, t + 1]
            sh = torch.cat([torch.zeros(B, 1), boot[:, :-1]], 1)
            sh[:, -1] += boot[:, -1]
            G[:, t] = torch.where((t < n_pre - 1).unsqueeze(-1), sh, G[:, t])
    return G


def train_predict(inp, y, w, tr_seqs, te_seqs, cfg, seed, asleep=None,
                  real=None, keep=None, prob=None, cuts=None, warm=None):
    """keep: a list that receives the trained state_dict (train_final.py).
    prob: (len(y), N_DIST) float16 array filled with the test rows' P(r).
    cuts: also return predictions for head-cut test nights (EVAL_CUTS):
    (pred, array (len(cuts), len(y)) with NaN on rows cut away)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(inp.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["ep"])
    tw, lam = cfg.get("tw", 0.0), cfg.get("lam", 1.0)
    hc = cfg.get("hc", 0.0)
    wrng = np.random.default_rng(seed + 1000)        # warps only
    target = copy.deepcopy(model).eval() if lam < 1 else None
    for ep in range(cfg["ep"]):
        model.train()
        order = rng.permutation(len(tr_seqs))
        for b in range(0, len(order), 32):
            chunk = [tr_seqs[i] for i in order[b:b + 32]]
            if tw > 0:
                warped = [warp_night(q, y, asleep, wrng, tw, cfg["twm"])
                          for q in chunk]
                chunk = [v[0] for v in warped]
            elif hc > 0:
                warped = [cut_night(q, y, asleep, wrng, hc, cfg.get("hl", 0.0))
                          for q in chunk]
                chunk = [v[0] for v in warped]
            if cfg["aux"] > 0:
                x, yt, wt, at, rt = _pad(chunk, [inp, y, w, asleep, real],
                                         "cpu")
            else:
                x, yt, wt = _pad(chunk, [inp, y, w], "cpu")
                at = rt = None
            if tw > 0 or hc > 0:
                for i, v in enumerate(warped):
                    yn, tn = v[1], v[2]
                    if hc > 0 and v[3] > 0:
                        set_warm(x, i, v[0], warm)
                    yt[i, :len(yn)] = torch.from_numpy(yn)
                    x[i, :len(tn), -2:] = torch.from_numpy(tn)
            g = None
            if target is not None and ep >= TD_WARMUP:
                with torch.no_grad():
                    pbar = torch.softmax(target(x)[..., :model.nm], -1)
                    lab = torch.clamp(torch.round(yt / ORD_STEP), 0,
                                      model.nm - 1)
                    g = td_targets(pbar, lab, (wt > 0).sum(1), lam)
            if cfg["aux"] > 0:
                z, a = model(x, with_aux=True)
                bce = nn.functional.binary_cross_entropy_with_logits(
                    a, at, reduction="none")
                loss = (model.loss(z, yt, wt, rt, g)
                        + cfg["aux"] * 100.0 * (rt * bce).sum() / rt.sum())
            else:
                loss = model.loss(model(x), yt, wt, g=g)
            if model.fut is not None:
                loss = loss + cfg["nsp"] * 20.0 * model.future_loss(
                    x, [len(q) for q in chunk], cfg["nk"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if target is not None:
                with torch.no_grad():
                    for pt, pm in zip(target.parameters(), model.parameters()):
                        pt.mul_(TD_DECAY).add_(pm, alpha=1 - TD_DECAY)
        sched.step()
    model.eval()
    if keep is not None:
        keep.append({k: v.detach().clone()
                     for k, v in model.state_dict().items()})
    pred = np.zeros(len(y), np.float32)
    with torch.no_grad():
        for b in range(0, len(te_seqs), 64):
            chunk = te_seqs[b:b + 64]
            (x,) = _pad(chunk, [inp], "cpu")
            z = model(x)
            p = model.seconds(z, x[..., -1] * 1500.0).numpy()
            if prob is not None:
                q = torch.softmax(z[..., :N_DIST], -1).numpy()
            for i, s in enumerate(chunk):
                pred[s] = p[i, :len(s)]
                if prob is not None:
                    prob[s] = q[i, :len(s)]
    if cuts is None:
        return pred
    out = np.full((len(cuts), len(y)), np.nan, np.float32)
    with torch.no_grad():
        for j, c in enumerate(cuts):
            seqs = head_cut(te_seqs, c)
            for b in range(0, len(seqs), 64):
                chunk = seqs[b:b + 64]
                (x,) = _pad(chunk, [inp], "cpu")
                for i, q in enumerate(chunk):
                    x[i, :len(q), -2:] = torch.from_numpy(time_inputs(len(q)))
                    if c > 0:
                        set_warm(x, i, q, warm)
                p = model.seconds(model(x), x[..., -1] * 1500.0).numpy()
                for i, q in enumerate(chunk):
                    out[j, q] = p[i, :len(q)]
    return pred, out


# ---------------------------------------------------------------------------
# One (config, split) job; runs in a worker process
# ---------------------------------------------------------------------------
_TABLE = {}


def _load(path, rows="all"):
    """rows="train" keeps the harness training split of an event table (the
    412 nights of feature_table.npz); "all" keeps every public night."""
    if (path, rows) not in _TABLE:
        t = np.load(path)
        keep = slice(None)
        if rows == "train" and "split" in t.files:
            keep = t["split"] == 0
        names = t["names"] if "names" in t.files else None
        post = t["post"][keep] if "post" in t.files else None
        _TABLE[path, rows] = tuple(
            t[k][keep] for k in ("X", "y", "recording", "subject", "onset")
        ) + (names, post)
        _PHASE[path] = t["phase"] if "phase" in t.files else None
    return _TABLE[path, rows]


_PHASE = {}


def _splits(path, sub, rec, split):
    """Train / test rows. With a phase table (build_phase_tables.py) the
    split is made on the original nights, the test rows are original
    windows only, and the shifted copies (recording + 1000 * offset) of
    the TRAINING nights are added to training."""
    ph = _PHASE.get(path)
    base = np.arange(len(sub)) if ph is None else np.flatnonzero(ph == 0)
    if split == "seen":
        tr, te = seen_split(sub[base], rec[base])
    else:
        tr, te = unseen_splits(sub[base], 5)[split]
    tr, te = base[tr], base[te]
    if ph is not None:
        tr = np.flatnonzero(np.isin(rec % 1000, np.unique(rec[tr])))
        assert not np.isin(rec[tr] % 1000, np.unique(rec[te])).any()
    return tr, te


def night_noise(X, rec, nights):
    """Noise score of each night (higher = noisier): mean rank of (a) the
    fraction of windows with a flat / saturated / non-finite channel and
    (b, c) the night's median 30-45 Hz log power, frontal and posterior
    (poor contact and muscle). A whole-night statistic: used ONLY to choose
    or weight TRAINING nights, never as a model input and never at test."""
    fn = feature_names()
    col = {n: X[:, 2 + fn.index(n)] for n in
           ("n_valid_channels", "front_logpow_high", "post_logpow_high")}
    parts = np.array([[np.mean(col["n_valid_channels"][m] < 4),
                       np.nanmedian(col["front_logpow_high"][m]),
                       np.nanmedian(col["post_logpow_high"][m])]
                      for m in (rec == r for r in nights)])
    parts = np.nan_to_num(parts, nan=np.nanmax(parts))
    return parts.argsort(0).argsort(0).mean(1)


def night_targets(y, elapsed, rec, post, signed, wide):
    """Training targets from the night's own onset time T (window end +
    remaining time of its pre-onset rows). signed (sp=1): post-onset rows get
    -(seconds since onset). wide: pre-onset rows get the remaining time
    without the 600-s cap."""
    out = y.copy()
    for r in np.unique(rec):
        m = rec == r
        k = m & ~post & (y < CAP_S)
        T = float(np.median(y[k] + elapsed[k]))
        if signed:
            j = m & post
            out[j] = -np.maximum(elapsed[j] - T, 1e-3)
        if wide:
            j = m & ~post
            out[j] = np.maximum(T - elapsed[j], 0.0)
    return out


def job(args):
    table, cfg, split, n_seeds, rows, save_prob = args
    torch.set_num_threads(1)
    X, y, rec, sub, onset, names, post = _load(table, rows)
    tr, te = _splits(table, sub, rec, split)
    for e in filter(None, cfg["ext"].split("+")):  # per-split columns of
        z = np.load(os.path.join(os.path.dirname(table),  # stagers fitted
                                 f"muse_stager_{e}.npz"))  # on this split's
        X = np.concatenate([X, z["cols"][5 if split == "seen" else split]],
                           1)                      # training nights only
        names = np.concatenate([names, z["names"]])  # (build_muse_stager.py)
    if post is not None:                 # full table: never TEST on post rows
        te = te[~post[te]]
        if cfg["aux"] <= 0 and not cfg["sp"]:
            tr = tr[~post[tr]]
    if cfg["frac"] < 1.0:                # drop whole sleepers from training
        subs = np.unique(sub[tr])
        keep = np.random.default_rng(0).permutation(subs)[
            :int(round(cfg["frac"] * len(subs)))]
        tr = tr[np.isin(sub[tr], keep)]
    real = np.ones(len(y), np.float32)
    if cfg["nz"] > 0:                    # noisy TRAINING nights: drop / weight
        nights = np.unique(rec[tr])
        k = int(round(cfg["nz"] * len(nights)))
        if cfg["nzm"] == "rand":
            pick = np.random.default_rng(0).permutation(nights)[:k]
        else:
            pick = nights[np.argsort(-night_noise(X, rec, nights))[:k]]
        hit = np.isin(rec, pick)
        if cfg["nzm"] == "down":
            assert cfg["aux"] > 0
            real[hit] = 0.3
        else:
            tr = tr[~hit[tr]]
    inp = make_inputs(X, tr, cfg["inp"], cfg["cols"], names)
    w = np.zeros(len(y), np.float32)
    pre = tr if post is None else tr[~post[tr]]
    w[pre] = metric_weights(y[pre], rec[pre])    # post rows: no regression
    y32 = y.astype(np.float32)
    if cfg["sp"] or cfg["wide"]:
        assert cfg["tgt"] == "dist" and cfg["gam"] == 0 and post is not None
        assert not (cfg["tw"] and cfg["wide"]) and not (cfg["sp"] and
                                                        cfg["lam"] < 1)
        y32 = night_targets(y32, X[:, 0].astype(np.float32), rec, post,
                            cfg["sp"], cfg["wide"])
    asleep = None if post is None else post.astype(np.float32)
    tr_seqs, te_seqs = sequences(tr, rec, onset), sequences(te, rec, onset)
    preds, probs, cutp = [], [], []
    cuts = EVAL_CUTS if cfg["hc"] > 0 or cfg["hev"] else None
    assert not (cfg["tw"] and cfg["hc"])
    warm = (warm_inputs(X, tr, cfg, names, table) if cuts is not None
            else None)
    if cfg["sid"]:
        extra = sleeper_prior(rec, sub, post, tr)
        inp = add_cols(inp, extra)
        if warm is not None:
            warm = torch.from_numpy(np.stack(
                [add_cols(wj, extra) for wj in warm.numpy()]))
    for s in range(n_seeds):
        q = (np.zeros((len(y), N_DIST), np.float16)
             if save_prob and cfg["tgt"] == "dist" and not cfg["wide"]
             else None)
        r = train_predict(inp, y32, w, tr_seqs, te_seqs, cfg, s,
                          asleep, real, prob=q, cuts=cuts, warm=warm)
        if cuts is not None:
            cutp.append(r[1][:, te])
            r = r[0]
        preds.append(r[te])
        if q is not None:
            probs.append(q[te])
    return (split, te, np.stack(preds), (np.stack(probs) if probs else None),
            (np.stack(cutp, 1) if cutp else None))    # (cuts, seeds, rows)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def bin_mae(y, p, rec):
    """Mean over recordings of the MAE inside each true-target bin."""
    edges = np.asarray(BIN_EDGES)
    b = np.digitize(y, edges[1:-1])
    out = []
    for k in range(len(edges) - 1):
        per_rec = [np.abs(p[m] - y[m]).mean()
                   for r in np.unique(rec)
                   for m in [(rec == r) & (b == k)] if m.any()]
        out.append(float(np.mean(per_rec)))
    return out


def score(y, rec, unseen_pred, seen_te, seen_pred):
    u = wbmae(y, np.clip(unseen_pred, 0, CAP_S), rec)
    s = wbmae(y[seen_te], np.clip(seen_pred, 0, CAP_S), rec[seen_te])
    return u, s, (u + s) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="feature_table.npz")
    ap.add_argument("--grid", default=None, choices=sorted(GRIDS))
    ap.add_argument("--configs", default=None,
                    help='";"-separated configs, e.g. "h=128,ep=15;tgt=log"')
    ap.add_argument("--rows", default="all", choices=["all", "train"],
                    help="event tables only: all 540 public nights, or the "
                         "412 of the harness training split")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--out", default="tracks/sleep_onset/outputs/sweeps")
    ap.add_argument("--save-prob", action="store_true",
                    help="tgt=dist: also save the out-of-fold distributions "
                         "(float16) as <name>__prob.npz, for blend_dist.py")
    args = ap.parse_args()
    spec = args.configs if args.configs is not None else GRIDS[args.grid or "epochs"]
    cfgs = [parse_config(s) for s in spec.split(";")]

    X, y, rec, sub, onset, _, post = _load(args.table, args.rows)
    seen_te = _splits(args.table, sub, rec, "seen")[1]
    if post is not None:
        seen_te = seen_te[~post[seen_te]]
    pre = np.ones(len(y), bool) if post is None else ~post
    if _PHASE.get(args.table) is not None:       # score original nights only
        pre &= _PHASE[args.table] == 0
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(np.unique(sub))} sleepers | {args.seeds} seeds | "
          f"{len(cfgs)} configs")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    splits = list(range(5)) + ["seen"]
    jobs = [(args.table, c, s, args.seeds, args.rows, args.save_prob)
            for c in cfgs for s in splits]
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):   # progress: a stall
            f.result()                                  # or crash shows early
            print(f"  job {n}/{len(jobs)} done ({time.time() - t0:.0f} s)",
                  flush=True)
        results = [f.result() for f in futs]

    hdr = (f"{'config':<42}{'unseen':>8}{'seen':>8}{'FINAL':>8}"
           f"{'1-seed FINAL':>16}   bin MAE unseen | seen "
           "([0,40) [40,90) [90,300) [300,600])")
    print("\n" + hdr)
    for i, cfg in enumerate(cfgs):
        un = np.zeros((args.seeds, len(y)), np.float32)
        keep_prob = results[i * 6][3] is not None
        if keep_prob:
            unq = np.zeros((args.seeds, len(y), N_DIST), np.float16)
        has_cuts = results[i * 6][4] is not None
        if has_cuts:
            unc = np.full((len(EVAL_CUTS), args.seeds, len(y)), np.nan,
                          np.float32)
        for split, te, preds, probs, cutp in results[i * 6:(i + 1) * 6]:
            if split == "seen":
                sn, snq, snc = preds, probs, cutp
            else:
                un[:, te] = preds
                if keep_prob:
                    unq[:, te] = probs
                if has_cuts:
                    unc[:, :, te] = cutp
        yp, rp, unp = y[pre], rec[pre], un[:, pre]
        pos = np.cumsum(pre) - 1                 # row -> index among pre rows
        u, s, f = score(yp, rp, unp.mean(0), pos[seen_te], sn.mean(0))
        singles = [score(yp, rp, unp[k], pos[seen_te], sn[k])[2]
                   for k in range(args.seeds)]
        bu = bin_mae(yp, np.clip(unp.mean(0), 0, CAP_S), rp)
        bs = bin_mae(y[seen_te], np.clip(sn.mean(0), 0, CAP_S), rec[seen_te])
        name = config_name(cfg)
        print(f"{name[:40]:<42}{u:>8.1f}{s:>8.1f}{f:>8.1f}"
              f"{np.mean(singles):>10.1f} +/-{np.std(singles):>3.1f}   "
              + " ".join(f"{v:5.1f}" for v in bu) + " | "
              + " ".join(f"{v:5.1f}" for v in bs))
        tag = "" if args.rows == "all" and "event" not in args.table else \
            f"__{args.rows}"
        if post is not None:
            tag = "__full"
        if _PHASE.get(args.table) is not None:
            tag = "__phase"
        np.savez_compressed(os.path.join(args.out, f"{name}{tag}.npz"),
                            unseen=un[:, pre], seen=sn, seen_te=pos[seen_te])
        if keep_prob:
            np.savez(os.path.join(args.out, f"{name}{tag}__prob.npz"),
                     unseen=unq[:, pre], seen=snq, seen_te=pos[seen_te])
        if has_cuts:                     # same nights without their first c s
            for j, c in enumerate(EVAL_CUTS):
                uc, sc = unc[j][:, pre].mean(0), snc[j].mean(0)
                mu, ms = np.isfinite(uc), np.isfinite(sc)
                a = wbmae(yp[mu], np.clip(uc[mu], 0, CAP_S), rp[mu])
                ys, rs = y[seen_te], rec[seen_te]
                b = wbmae(ys[ms], np.clip(sc[ms], 0, CAP_S), rs[ms])
                print(f"    head cut {c:>4} s{'':<25}{a:>8.1f}{b:>8.1f}"
                      f"{(a + b) / 2:>8.1f}")
                np.savez_compressed(
                    os.path.join(args.out, f"{name}{tag}__cut{c}.npz"),
                    unseen=unc[j][:, pre], seen=snc[j], seen_te=pos[seen_te])
    print(f"\n({time.time() - t0:.0f} s) W-bMAE seconds, lower is better. "
          "FINAL uses the seed-averaged prediction; '1-seed' is the mean "
          "+/- sd of single-seed FINALs.")


if __name__ == "__main__":
    main()
