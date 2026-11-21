"""Workstream 2: raw-signal CNN encoder per 5-s window + GRU, end to end.

Run from the repo root (needs `python Track3/build_full_table.py --raw`):

    python Track3/validate_cnn.py --mode cnn        # raw signal + elapsed time
    python Track3/validate_cnn.py --mode hybrid     # + hand-built features
    python Track3/validate_cnn.py --mode hybrid --aux 1.0 --seeds 3

Model: each window (4 x 640 raw microvolts) is de-meaned, compressed with
asinh(x / 25) so amplitude survives but artefacts don't dominate, and passed
through a small 1-D CNN -> 64-d embedding. A GRU reads [embedding, elapsed
time (, scaled features)] in time order and outputs seconds to onset. Same
loss (metric-weighted L1), splits and scoring as sweep_gru.py, so the numbers
are comparable. Causal: the CNN sees one window, the GRU only the past.

--deriv feeds the two fronto-mastoid derivations instead of 4 raw channels;
--init loads encoder weights (e.g. pretrained on PSG by pretrain_psg.py);
--freeze keeps them fixed.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch import nn

from validate import seen_split, unseen_splits  # noqa: E402 (sets sys.path)
from validate_gru import Standardizer, sequences  # noqa: E402
from sweep_gru import (EVAL_CUTS, MIN_KEEP, N_DIST, ORD_STEP,  # noqa: E402
                       bin_mae, dist_decision, head_cut, make_inputs, score,
                       time_inputs)
from validate import wbmae  # noqa: E402
from physio_gbm import (BIN_EDGES, BIN_WEIGHTS, CAP_S,  # noqa: E402
                        metric_weights)

BIN_EDGES_A, BIN_WEIGHTS_A = np.asarray(BIN_EDGES), np.asarray(BIN_WEIGHTS)

RAW = "tracks/sleep_onset/data/full_raw.npz"       # build_full_table.py --raw
TABLE = "tracks/sleep_onset/data/full_table.npz"


class Encoder(nn.Module):
    """(N, C, 640) raw microvolts -> (N, 64). ~60k parameters."""

    def __init__(self, n_chans=4, width=32, out=64, dropout=0.1):
        super().__init__()

        def block(i, o, k, s):
            return [nn.Conv1d(i, o, k, stride=s, padding=k // 2, bias=False),
                    nn.BatchNorm1d(o), nn.GELU()]
        self.net = nn.Sequential(
            *block(n_chans, width, 33, 4),          # ~0.25 s kernels, 32 Hz
            *block(width, width, 9, 2),
            *block(width, 2 * width, 9, 2),
            *block(2 * width, 2 * width, 5, 2), nn.Dropout(dropout))
        self.proj = nn.Sequential(nn.Linear(4 * width, out), nn.GELU())

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = torch.asinh(torch.nan_to_num(x) / 25.0)
        h = self.net(x)
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))


class SpecEnc(nn.Module):
    """--enc spec: log-power spectrogram of each window -> 2-D CNN -> 64.
    (N, 4, 640) raw microvolts [TP9, AF7, AF8, TP10]; the four channels plus
    AF7 - AF8 and TP9 - TP10 give 6 images of 48 frequencies (1-48 Hz, 1-s
    Hann windows) x 17 frames (0.25-s steps). Group norm, so zero-padded
    windows do not disturb training."""

    def __init__(self, width=32, out=64, dropout=0.1):
        super().__init__()
        self.register_buffer("win", torch.hann_window(128), persistent=False)

        def block(i, o, stride):
            return [nn.Conv2d(i, o, 3, stride=stride, padding=1, bias=False),
                    nn.GroupNorm(8, o), nn.GELU()]
        self.net = nn.Sequential(
            *block(6, width, 1), *block(width, width, (2, 1)),
            *block(width, 2 * width, 1), *block(2 * width, 2 * width, 2),
            *block(2 * width, 4 * width, 1), *block(4 * width, 4 * width, 2),
            nn.Dropout(dropout))
        self.proj = nn.Sequential(nn.Linear(8 * width, out), nn.GELU())

    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.cat([x, x[:, 1:2] - x[:, 2:3], x[:, 0:1] - x[:, 3:4]], 1)
        x = x - x.mean(-1, keepdim=True)
        n, c, t = x.shape
        s = torch.stft(x.reshape(n * c, t), 128, hop_length=32,
                       window=self.win, center=False, return_complex=True)
        p = torch.log1p(s.abs()[:, 1:49] ** 2 / 128.0)       # 1-48 Hz
        h = self.net(p.view(n, c, 48, -1) / 4.0 - 1.0)
        return self.proj(torch.cat([h.mean((-1, -2)), h.amax((-1, -2))], 1))


class ReveEnc(nn.Module):
    """--enc reve: the pretrained REVE transformer (braindecode,
    brain-bzh/reve-base, 69 M parameters) as the window encoder, fine-tuned.
    (N, 4, 640) raw microvolts [TP9, AF7, AF8, TP10] -> (N, 64). Each window
    is resampled to 200 Hz and z-scored per channel (REVE's input
    convention); the log amplitude of each channel, which the z-score
    removes, is appended to the pooled token features. `last` > 0 trains
    only the last `last` transformer blocks."""

    def __init__(self, out=64, dropout=0.1, last=0):
        super().__init__()
        from braindecode.models import REVE
        m = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=1,
                                 n_chans=4, n_times=1000, sfreq=200,
                                 chs_info=None)
        m.default_pos = m.get_positions(["TP9", "AF7", "AF8", "TP10"])
        self.fm = m
        self.proj = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(512 + 4, out), nn.GELU())
        if last:
            blocks = None
            for mod in m.modules():      # the longest ModuleList = the blocks
                if isinstance(mod, nn.ModuleList) and (
                        blocks is None or len(mod) > len(blocks)):
                    blocks = mod
            for p in m.parameters():
                p.requires_grad = False
            for p in blocks[-last:].parameters():
                p.requires_grad = True

    def _feats(self, x):
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=x.is_cuda):
            f = self.fm(x, return_features=True)
            f = f["features"] if isinstance(f, dict) else f
        return f.float().mean((1, 2))

    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x - x.mean(-1, keepdim=True)
        sd = x.std(-1, keepdim=True, unbiased=False)
        amp = torch.log1p(sd.squeeze(-1)) / 5.0
        x = nn.functional.interpolate(x / sd.clamp_min(1e-6), size=1000,
                                      mode="linear", align_corners=False)
        x = x.clamp(-15.0, 15.0)
        if self.training:
            f = self._feats(x)
        else:                            # bounded memory at test time
            f = torch.cat([self._feats(x[a:a + 1024])
                           for a in range(0, len(x), 1024)])
        return self.proj(torch.cat([f, amp], -1))


class TokEnc(nn.Module):
    """--enc tok: window encoder over cached frozen foundation-model tokens
    (--raw tracks/sleep_onset/data/tok_pwt.npy, (N, 40, 513): the PhysioWave-T
    tokens of 4 channels x 10 patches, last feature the channel's log
    amplitude; Track3/pwt_encoder.py --tokens). LayerNorm + Linear to 128
    with a learned token embedding, one transformer layer, attention pooling
    with 4 queries, plus the token mean -> (N, 64). Needs --noflip (the
    tokens carry channel identity)."""

    def __init__(self, out=64, d=128, dropout=0.1, layers=1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(513), nn.Linear(513, d))
        self.pos = nn.Parameter(torch.zeros(40, d))
        self.layer = (nn.TransformerEncoderLayer(
            d, 4, 2 * d, dropout, batch_first=True, norm_first=True)
            if layers else nn.GELU())         # --tok-layers 0: token MLP only
        self.q = nn.Parameter(torch.randn(4, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.proj = nn.Sequential(nn.LayerNorm(5 * d), nn.Dropout(dropout),
                                  nn.Linear(5 * d, out), nn.GELU())

    def forward(self, x):
        h = self.layer(self.inp(x.float()) + self.pos)
        p, _ = self.attn(self.q.expand(len(h), -1, -1), h, h)
        return self.proj(torch.cat([p.flatten(1), h.mean(1)], 1))


class CnnGru(nn.Module):
    def __init__(self, n_extra, hidden=64, dropout=0.2, n_chans=4,
                 dist=False, adapt="", bnmask=False, enc="cnn", last=0,
                 tok_layers=1):
        super().__init__()
        self.dist = dist
        self.bnmask = bnmask             # encode real windows only (no pad)
        self.adapt = adapt               # causal per-night adaptation (B.5)
        self.enc = (ReveEnc(last=last) if enc == "reve" else
                    TokEnc(layers=tok_layers) if enc == "tok" else
                    SpecEnc() if enc == "spec" else Encoder(n_chans))
        n_emb = 128 if "emb" in adapt else 64
        self.inp = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(n_emb + n_extra, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout),
                                  nn.Linear(hidden, N_DIST if dist else 1))
        self.aux = nn.Linear(hidden, 1)          # "already asleep" logit

    def forward(self, raw, extra, with_aux=False):
        """raw (B, T, C, 640), extra (B, T, n_extra) -> seconds (B, T)."""
        B, T = raw.shape[:2]
        n = torch.arange(1, T + 1, device=raw.device).view(1, T, 1)
        if "raw" in self.adapt:          # amplitude of the night so far -> 20 uV
            raw = torch.nan_to_num(raw)
            raw = raw - raw.mean(-1, keepdim=True)
            run = torch.log(raw.std(-1) + 1.0).cumsum(1) / n
            raw = raw * (20.0 / torch.exp(run)).unsqueeze(-1)
        if self.bnmask:                  # padded windows are all zero: keep
            flat = raw.flatten(0, 1)     # them out of the batch-norm batch
            real = torch.nan_to_num(flat, nan=1.0).abs().amax((-1, -2)) > 0
            e = flat.new_zeros(B * T, 64)
            if real.any():
                e[real] = self.enc(flat[real]).to(e.dtype)
            e = e.view(B, T, -1)
        else:
            e = self.enc(raw.flatten(0, 1)).view(B, T, -1)
        if "emb" in self.adapt:          # embedding vs the night's mean so far
            e = torch.cat([e, e - e.cumsum(1) / n], -1)
        out, _ = self.gru(self.inp(torch.cat([e, extra], -1)))
        p = self.head(out)               # dist: logits over remaining time
        if not self.dist:
            p = CAP_S * torch.sigmoid(p.squeeze(-1))
        return (p, self.aux(out).squeeze(-1)) if with_aux else p


def phase_shift(s, raw, extra, y, w, post, o):
    """Re-cut one recording `o` seconds later (training augmentation).

    The windows of a recording are contiguous, so shifting the cut points
    gives new 5-s windows of the same signal. Targets, elapsed-time inputs,
    post-onset flags and metric weights are recomputed for the shifted
    window ends. Uses the onset label only as the training target does.
    """
    n, C = len(s), raw.shape[1]
    cont = raw[s].transpose(1, 0, 2).reshape(C, -1)
    r = cont[:, o * 128:o * 128 + (n - 1) * 640].reshape(C, n - 1, 640)
    end = 5.0 * np.arange(1, n) + o
    pre0 = np.flatnonzero((post[s] == 0) & (y[s] < CAP_S))
    T = float(np.median(y[s][pre0] + 5.0 * (pre0 + 1)))     # onset, seconds
    yy = np.clip(T - end, 0, CAP_S).astype(np.float32)
    pp = end > T + 1e-6
    ww = np.zeros(n - 1, np.float32)
    b = np.digitize(yy, BIN_EDGES_A[1:-1])
    cnt = np.bincount(b[~pp], minlength=4)
    ww[~pp] = (w[s].sum() * BIN_WEIGHTS_A[b[~pp]]
               / (cnt[b[~pp]] * BIN_WEIGHTS_A[cnt > 0].sum()))
    e = np.stack([np.log1p(end / 60.0) / 3.0, end / 1500.0], 1)
    return r.transpose(1, 0, 2), e, yy, ww, pp.astype(np.float32)


def cut_parts(s, raw, extra, y, w, post, hc):
    """Training night without its first U(0, hc) seconds (the sealed streams
    lose their opening minutes): elapsed-time inputs counted from the first
    window kept, metric weights recomputed for the windows that remain."""
    n_pre = int((post[s] == 0).sum())
    k = min(int(np.random.uniform(0, hc) // 5), max(n_pre - MIN_KEEP, 0))
    q = s[k:]
    e = extra[q].copy()
    e[:, -2:] = time_inputs(len(q))
    yy, pp = y[q], post[q].astype(np.float32)
    ww = np.zeros(len(q), np.float32)
    pre = pp == 0
    b = np.digitize(yy, BIN_EDGES_A[1:-1])
    cnt = np.bincount(b[pre], minlength=4)
    ww[pre] = (w[s].sum() * BIN_WEIGHTS_A[b[pre]]
               / (cnt[b[pre]] * BIN_WEIGHTS_A[cnt > 0].sum()))
    return raw[q], e, yy, ww, pp


def augment(r):
    """--aug (training only), one draw per night: gain x U(0.7, 1.4) per
    channel; with p = 0.1 one channel flat for the whole night (lost
    contact); with p = 0.3 a 50 or 60 Hz sinusoid of 2-20 uV added."""
    r = r * np.random.uniform(0.7, 1.4, (1, r.shape[1], 1)).astype(np.float32)
    if np.random.rand() < 0.1:
        r = r.copy()
        r[:, np.random.randint(r.shape[1])] = 0.0
    if np.random.rand() < 0.3:
        f = np.random.choice([50.0, 60.0])
        t = np.arange(r.shape[0] * r.shape[2]) / 128.0
        s = np.random.uniform(2, 20) * np.sin(2 * np.pi * f * t
                                              + np.random.uniform(0, 6.3))
        r = r + s.reshape(r.shape[0], 1, r.shape[2]).astype(np.float32)
    return r


def batch(seqs, raw, extra, y, w, device, flip=False, post=None, phase=False,
          hc=0.0, aug=False):
    """Padded tensors: raw, extra, target, weight, asleep label, real mask."""
    if phase or hc > 0:                  # training only
        parts = []
        for s in seqs:
            if hc > 0:
                parts.append(cut_parts(s, raw, extra, y, w, post, hc))
                continue
            o = np.random.randint(5)
            parts.append(phase_shift(s, raw, extra, y, w, post, o) if o else
                         (raw[s], extra[s], y[s], w[s], post[s]))
        T = max(len(q[2]) for q in parts)
        R = np.zeros((len(seqs), T) + raw.shape[1:], np.float32)
        E = np.zeros((len(seqs), T, extra.shape[1]), np.float32)
        Y, W, A, M = (np.zeros((len(seqs), T), np.float32) for _ in range(4))
        for i, (r, e, yy, ww, pp) in enumerate(parts):
            if flip and np.random.rand() < 0.5:
                r = r[:, ::-1]
            if aug:
                r = augment(r)
            k = len(yy)
            R[i, :k], E[i, :k], Y[i, :k], W[i, :k] = r, e, yy, ww
            A[i, :k], M[i, :k] = pp, 1.0
        return [torch.from_numpy(a).to(device) for a in (R, E, Y, W, A, M)]
    T = max(len(s) for s in seqs)
    R = np.zeros((len(seqs), T) + raw.shape[1:], np.float32)
    E = np.zeros((len(seqs), T, extra.shape[1]), np.float32)
    Y, W, A, M = (np.zeros((len(seqs), T), np.float32) for _ in range(4))
    for i, s in enumerate(seqs):
        r = raw[s]
        if flip and np.random.rand() < 0.5:      # mirror left/right montage
            r = r[:, ::-1]
        R[i, :len(s)], E[i, :len(s)] = r, extra[s]
        Y[i, :len(s)], W[i, :len(s)], M[i, :len(s)] = y[s], w[s], 1.0
        if post is not None:
            A[i, :len(s)] = post[s]
    return [torch.from_numpy(a).to(device) for a in (R, E, Y, W, A, M)]


def tta_predict(model, s, raw, extra, y, w, post, device):
    """Test-time views of one night (B.2): rows plain, flip, phase, both.

    flip: mean with the left/right mirrored copy. phase: the night is also
    re-cut 1-4 s later and run as four more streams; at a window ending at t
    the newest window of stream o ended 5 - o seconds earlier, so its
    prediction minus that delay is averaged in. Only past signal is used.
    """
    n = len(s)
    R = np.zeros((5, n) + raw.shape[1:], np.float32)
    E = np.zeros((5, n, extra.shape[1]), np.float32)
    R[0], E[0] = raw[s], extra[s]
    for o in range(1, 5):
        if n > 1:
            r, e = phase_shift(s, raw, extra, y, w, post, o)[:2]
            R[o, :n - 1], E[o, :n - 1] = r, e
    R, E = torch.from_numpy(R).to(device), torch.from_numpy(E).to(device)
    p = model(R, E).cpu().numpy()
    pf = 0.5 * (p + model(R.flip(2), E).cpu().numpy())

    def phase(q):
        out = q[0].copy()
        if n > 1:
            late = np.stack([q[o, :n - 1] - (5 - o) for o in range(1, 5)])
            out[1:] = (q[0, 1:] + late.sum(0)) / 5.0
        return np.clip(out, 0, CAP_S)
    return np.stack([p[0], pf[0], phase(p), phase(pf)])


def run_split(raw, extra, y, rec, onset, post, tr, te, args, seed, device,
              keep=None):
    """keep: a list that receives the trained state_dict (train_final.py).

    With args.tta the result has 4 rows: plain, flip, phase, both.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    te = te[~post[te]]                   # never test on post-onset windows
    pre = tr[~post[tr]]
    if args.aux <= 0:
        tr = pre
    w = np.zeros(len(y), np.float32)
    w[pre] = metric_weights(y[pre], rec[pre])
    tr_seqs = sequences(tr, rec, onset)
    te_seqs = sequences(te, rec, onset) if len(te) else []
    model = CnnGru(extra.shape[1], args.hidden,
                   n_chans=raw.shape[1], dist=args.tgt == "dist",
                   adapt=getattr(args, "adapt", ""),
                   bnmask=getattr(args, "bnmask", False),
                   enc=getattr(args, "enc", "cnn"),
                   last=getattr(args, "fm_last", 0),
                   tok_layers=getattr(args, "tok_layers", 1)).to(device)
    fm = getattr(args, "enc", "cnn") == "reve"
    accum = getattr(args, "accum", 1)
    scaler = torch.amp.GradScaler(enabled=fm and device != "cpu")
    if args.init:
        sd = torch.load(args.init, map_location=device, weights_only=True)
        w0 = sd.get("net.0.weight")
        if w0 is not None and w0.shape[1] != raw.shape[1]:
            # --ref quad: the 2-derivation encoder [AF8-TP9, AF7-TP10] on
            # [AF8-TP9, AF7-TP9, AF8-TP10, AF7-TP10]; the new inputs start
            # at zero, so training starts from the pretrained model
            assert w0.shape[1] == 2 and raw.shape[1] == 4
            w4 = w0.new_zeros(w0.shape[0], 4, w0.shape[2])
            w4[:, 0], w4[:, 3] = w0[:, 0], w0[:, 1]
            sd["net.0.weight"] = w4
        model.enc.load_state_dict(sd)
    if getattr(args, "init_all", None):  # whole model, e.g. --pretrain-out
        model.load_state_dict(torch.load(args.init_all, map_location=device,
                                         weights_only=True))
    if args.freeze:
        for p in model.enc.parameters():
            p.requires_grad = False
    enc_lr = args.lr * (args.enc_lr_scale if args.init
                        or getattr(args, "init_all", None) else 1.0)
    groups = [
        {"params": [p for n, p in model.enc.named_parameters()
                    if p.requires_grad and not (fm and n.startswith("fm."))],
         "lr": enc_lr},
        {"params": [p for n, p in model.named_parameters()
                    if not n.startswith("enc.")], "lr": args.lr}]
    if fm:                               # the pretrained transformer
        groups.append({"params": [p for p in model.enc.fm.parameters()
                                  if p.requires_grad], "lr": args.fm_lr})
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(args.epochs):
        model.train()
        if args.freeze:
            model.enc.eval()
        order = np.random.permutation(len(tr_seqs))
        tot = 0.0
        for b in range(0, len(order), args.batch):
            chunk = [tr_seqs[i] for i in order[b:b + args.batch]]
            R, E, Y, W, A, M = batch(chunk, raw, extra, y, w, device,
                                     flip=not getattr(args, "noflip", False),
                                     post=post, phase=args.phase,
                                     hc=getattr(args, "hc", 0.0),
                                     aug=getattr(args, "aug", False))
            p, a = model(R, E, with_aux=True)
            if args.tgt == "dist":       # unweighted likelihood, pre-onset
                lab = torch.clamp(torch.round(Y / ORD_STEP), 0, N_DIST - 1)
                ce = nn.functional.cross_entropy(
                    p.flatten(0, 1), lab.long().flatten(),
                    reduction="none").view_as(Y)
                m = (W > 0).float()
                loss = 20.0 * (m * ce).sum() / m.sum()
            else:
                loss = (W * (p - Y).abs()).sum() / W.sum()
            if args.aux > 0:
                bce = nn.functional.binary_cross_entropy_with_logits(
                    a, A, reduction="none")
                loss = loss + args.aux * 100.0 * (M * bce).sum() / M.sum()
            step = b // args.batch
            if step % accum == 0:
                opt.zero_grad()
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or b + args.batch >= len(order):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            tot += loss.item() * len(chunk)
        sched.step()
        if fm or getattr(args, "enc", "cnn") == "tok":
            print(f"      epoch {ep + 1} train loss {tot / len(tr_seqs):.1f}",
                  flush=True)
    print(f"      seed {seed} final train loss {tot / len(tr_seqs):.1f}",
          flush=True)
    model.eval()
    if keep is not None:
        keep.append({k: v.detach().cpu().clone()
                     for k, v in model.state_dict().items()})
    pred = np.zeros(len(y), np.float32)
    if getattr(args, "tta", False):
        views = np.zeros((4, len(y)), np.float32)
        with torch.no_grad():
            for s in te_seqs:
                views[:, s] = tta_predict(model, s, raw, extra, y, w, post,
                                          device)
        return views[:, te]
    def run(seqs, out, recount):
        with torch.no_grad():
            for b in range(0, len(seqs), 16):
                chunk = seqs[b:b + 16]
                R, E = batch(chunk, raw, extra, y, w, device)[:2]
                if recount:              # elapsed time from the first window
                    for i, s in enumerate(chunk):
                        E[i, :len(s), -2:] = torch.from_numpy(
                            time_inputs(len(s))).to(device)
                p = model(R, E)
                if args.tgt == "dist":   # metric-optimal decision, on CPU
                    p = dist_decision(torch.softmax(p.cpu().float(), -1),
                                      E[..., -1].cpu() * 1500.0)
                p = p.cpu().numpy()
                for i, s in enumerate(chunk):
                    out[s] = p[i, :len(s)]

    run(te_seqs, pred, False)
    if getattr(args, "hev", False) and len(te):
        cuts = np.full((len(EVAL_CUTS), len(y)), np.nan, np.float32)
        for j, c in enumerate(EVAL_CUTS):
            run(head_cut(te_seqs, c), cuts[j], True)
        return np.concatenate([pred[te][None], cuts[:, te]])
    return pred[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["cnn", "hybrid"])
    ap.add_argument("--aux", type=float, default=0.0,
                    help='weight of the auxiliary "already asleep" loss on '
                         "post-onset training windows (try 1.0)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None, help="encoder state_dict (.pt)")
    ap.add_argument("--enc-lr-scale", type=float, default=0.3,
                    help="encoder LR multiplier when --init is given")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--psg", default=None,
                    help="extra TRAINING streams from PSG (prep_hmc.py's "
                         "hmc_onset.npz); needs --mode cnn --deriv")
    ap.add_argument("--deriv", action="store_true",
                    help="feed the 2 fronto-mastoid derivations [AF8-TP9, "
                         "AF7-TP10] instead of the 4 raw channels (needed "
                         "for the PSG-pretrained encoder)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ref", default="cross", choices=["cross", "left", "quad"],
                    help="with --deriv: cross = [AF8-TP9, AF7-TP10] (matches "
                         "the HMC encoder); left = [AF7-TP9, AF8-TP9], both "
                         "frontal sites against the left mastoid (matches "
                         "the BOAS headband encoder); quad = all four "
                         "fronto-mastoid derivations [AF8-TP9, AF7-TP9, "
                         "AF8-TP10, AF7-TP10] (reversed order = left/right "
                         "mirror; a 2-derivation --init is widened)")
    ap.add_argument("--tgt", default="lin", choices=["lin", "dist"],
                    help="dist: distribution over remaining time + "
                         "metric-optimal decision (see sweep_gru.py)")
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed (to add seeds to an earlier run)")
    ap.add_argument("--phase", action="store_true",
                    help="training augmentation: re-cut each night at a "
                         "random 0-4 s offset every time it is drawn "
                         "(--mode cnn, no --psg)")
    ap.add_argument("--adapt", default="", choices=["", "raw", "emb", "rawemb"],
                    help="causal per-night adaptation: raw = scale the signal "
                         "by the night's amplitude so far; emb = also feed "
                         "each embedding minus the night's mean embedding "
                         "so far")
    ap.add_argument("--tta", action="store_true",
                    help="test-time views (--mode cnn, --tgt lin): also score "
                         "the mean with the mirrored copy, with four streams "
                         "re-cut 1-4 s later, and both")
    ap.add_argument("--hc", type=float, default=0.0,
                    help="train on nights without their first U(0, hc) "
                         "seconds (sealed streams lose their opening minutes)")
    ap.add_argument("--hev", action="store_true",
                    help="also score the test nights without their first "
                         "120 / 300 / 600 s (saved as <tag>__cutN.npz)")
    ap.add_argument("--bnmask", action="store_true",
                    help="encode real windows only (padding stays out of the "
                         "encoder's batch norm)")
    ap.add_argument("--noflip", action="store_true",
                    help="no left/right mirror augmentation")
    ap.add_argument("--table", default=TABLE,
                    help="feature table (hybrid inputs, labels, splits); "
                         "full_table_psg.npz with --cols for the event and "
                         "stage-probability columns")
    ap.add_argument("--cols", default="",
                    help="--mode hybrid: extra column groups by name prefix, "
                         "as in sweep_gru.py (e.g. fm+post+sem+blink+psg_p)")
    ap.add_argument("--raw", default=RAW,
                    help="window array in place of full_raw.npz (a .npy is "
                         "memory-mapped), e.g. tok_pwt.npy with --enc tok")
    ap.add_argument("--enc", default="cnn",
                    choices=["cnn", "reve", "spec", "tok"],
                    help="reve: fine-tune the pretrained REVE transformer as "
                         "the window encoder (4 raw channels, no --deriv; "
                         "use --bnmask --batch 4 --accum 4)")
    ap.add_argument("--tok-layers", type=int, default=1,
                    help="--enc tok: transformer layers over the tokens "
                         "(0: per-token MLP and pooling only)")
    ap.add_argument("--aug", action="store_true",
                    help="signal augmentation in training (needs --hc > 0)")
    ap.add_argument("--fm-lr", type=float, default=3e-5)
    ap.add_argument("--fm-last", type=int, default=0,
                    help="train only the last N transformer blocks (0: all)")
    ap.add_argument("--accum", type=int, default=1,
                    help="optimizer step every N batches")
    ap.add_argument("--pretrain-out", default=None,
                    help="with --psg: train on the external streams only, "
                         "save the whole model here and stop")
    ap.add_argument("--init-all", default=None,
                    help="start every split from this whole-model state "
                         "(--pretrain-out); the encoder then uses "
                         "--enc-lr-scale")
    ap.add_argument("--folds", default="",
                    help="run only these splits, e.g. 0 or 0,5 (5 = seen); "
                         "the others stay at zero")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="tracks/sleep_onset/outputs/sweeps")
    args = ap.parse_args()

    t = np.load(args.table)
    names = t["names"] if "names" in t.files else None
    raw = (np.load(args.raw, mmap_mode="r") if args.raw.endswith(".npy")
           else np.load(args.raw)["X"])
    assert args.enc != "tok" or (args.noflip and not args.deriv
                                 and raw.shape[1:] == (40, 513))
    y, rec, sub, onset, post = (t[k] for k in ("y", "recording", "subject",
                                               "onset", "post"))
    if args.deriv and args.ref == "quad":
        raw = np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 0],
                        raw[:, 2] - raw[:, 3], raw[:, 1] - raw[:, 3]], 1)
    elif args.deriv and args.ref == "left":  # [AF7-TP9, AF8-TP9], as BOAS
        raw = np.stack([raw[:, 1] - raw[:, 0], raw[:, 2] - raw[:, 0]], 1)
    elif args.deriv:                         # [AF8-TP9, AF7-TP10], as HMC
        raw = np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 3]], 1)
    X = t["X"]
    n_muse = len(y)
    extra_tr = np.zeros(0, int)
    if args.psg:                         # appended rows, used for training only
        assert args.deriv and args.mode == "cnn" and not args.phase
        e = np.load(args.psg)
        raw = np.concatenate([raw, e["X"].astype(np.float32)])
        y, rec, onset, post = (np.concatenate([a, e[k]]) for a, k in (
            (y, "y"), (rec, "recording"), (onset, "onset"), (post, "post")))
        sub = np.concatenate([sub, -e["recording"]])
        X = np.concatenate([X, np.zeros((len(e["y"]), X.shape[1]))])
        X[n_muse:, 0] = e["onset"] + 5.0
        extra_tr = np.arange(n_muse, len(y))
        print(f"+ {len(np.unique(e['recording']))} PSG streams for training")
    assert not args.phase or args.mode == "cnn"
    assert not args.tta or (args.mode == "cnn" and args.tgt == "lin")
    y = y.astype(np.float32)
    elapsed = X[:, 0:1]
    tfeat = np.concatenate([np.log1p(elapsed / 60.0) / 3.0, elapsed / 1500.0],
                           1).astype(np.float32)
    folds = [(np.concatenate([a, extra_tr]), b)
             for a, b in unseen_splits(sub[:n_muse], 5)]
    seen_tr, seen_te = seen_split(sub[:n_muse], rec[:n_muse])
    seen_tr = np.concatenate([seen_tr, extra_tr])
    pre = ~post
    pre[n_muse:] = False                 # PSG rows are never scored
    pos = np.cumsum(pre) - 1             # row -> index among pre-onset rows
    seen_te_pre = seen_te[pre[seen_te]]
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(np.unique(sub))} sleepers | mode {args.mode} | "
          f"{args.epochs} epochs | {args.seeds} seeds | {args.device}")
    t0 = time.time()

    def extra_for(tr):
        if args.mode == "cnn":
            return tfeat
        if args.cols:                    # same inputs as the feature GRUs
            return make_inputs(X, tr, "now", args.cols, names)
        std = Standardizer().fit(X[tr, 2:])
        return np.concatenate([std.transform(X[:, 2:]), tfeat], 1)

    if args.pretrain_out:
        assert args.psg and len(extra_tr)
        keep = []
        run_split(raw, extra_for(extra_tr), y, rec, onset, post, extra_tr,
                  np.zeros(0, int), args, args.seed_start, args.device, keep)
        torch.save(keep[0], args.pretrain_out)
        print("wrote", args.pretrain_out)
        return
    if args.init_all and args.psg:       # external rows only pretrained
        folds = [(a[~np.isin(a, extra_tr)], b) for a, b in folds]
        seen_tr = seen_tr[~np.isin(seen_tr, extra_tr)]
    V = 4 if args.tta else 1             # views: plain, flip, phase, both
    assert not (args.tta and args.hev)
    if args.hev:
        V = 1 + len(EVAL_CUTS)           # full stream, then each head cut
    un = np.zeros((V, args.seeds, len(y)), np.float32)
    sn = np.zeros((V, args.seeds, len(seen_te_pre)), np.float32)
    for k, (tr, te) in enumerate(folds + [(seen_tr, seen_te)]):
        if args.folds and str(k) not in args.folds.split(","):
            continue
        name = f"unseen fold {k + 1}/5" if k < 5 else "seen split"
        print(f"{name} ({time.time() - t0:.0f} s)", flush=True)
        extra = extra_for(tr)
        for seed in range(args.seeds):
            p = run_split(raw, extra, y, rec, onset, post, tr, te, args,
                          args.seed_start + seed, args.device)
            if k < 5:
                un[:, seed, te[pre[te]]] = p
            else:
                sn[:, seed] = p

    y, rec, un, seen_te = y[pre], rec[pre], un[:, :, pre], pos[seen_te_pre]
    tag = args.tag or f"cnn_{args.mode}_ep{args.epochs}_aux{args.aux:g}" + (
        "_deriv" if args.deriv else "") + ("_init" if args.init else "") + ("_psg" if args.psg else "") + ("_frozen" if args.freeze else "") + (
        "_phase" if args.phase else "") + (
        "_dist" if args.tgt == "dist" else "") + (
        "_left" if args.ref == "left" else "") + (
        f"_{args.adapt}" if args.adapt else "") + (
        "_tta" if args.tta else "") + (
        f"_s{args.seed_start}" if args.seed_start else "")
    print(f"\n{'model':<40}{'unseen':>8}{'seen':>8}{'FINAL':>8}{'1-seed':>14}"
          "   bin MAE unseen | seen")
    os.makedirs(args.out, exist_ok=True)
    if args.hev:                         # rows cut away are NaN
        np.savez_compressed(os.path.join(args.out, tag + ".npz"),
                            unseen=un[0], seen=sn[0], seen_te=seen_te)
        u, s_, f = score(y, rec, un[0].mean(0), seen_te, sn[0].mean(0))
        print(f"{tag:<40}{u:>8.1f}{s_:>8.1f}{f:>8.1f}")
        for j, c in enumerate(EVAL_CUTS):
            uc, sc = un[1 + j].mean(0), sn[1 + j].mean(0)
            mu, ms = np.isfinite(uc), np.isfinite(sc)
            a = wbmae(y[mu], np.clip(uc[mu], 0, CAP_S), rec[mu])
            ys, rs = y[seen_te], rec[seen_te]
            b = wbmae(ys[ms], np.clip(sc[ms], 0, CAP_S), rs[ms])
            print(f"    head cut {c:>4} s{'':<23}{a:>8.1f}{b:>8.1f}"
                  f"{(a + b) / 2:>8.1f}")
            np.savez_compressed(os.path.join(args.out, f"{tag}__cut{c}.npz"),
                                unseen=un[1 + j], seen=sn[1 + j],
                                seen_te=seen_te)
        print(f"({time.time() - t0:.0f} s)")
        return
    for v, view in enumerate(("", "_flip", "_phase", "_both")[:V]):
        u, s, f = score(y, rec, un[v].mean(0), seen_te, sn[v].mean(0))
        singles = [score(y, rec, un[v, k], seen_te, sn[v, k])[2]
                   for k in range(args.seeds)]
        bu = bin_mae(y, np.clip(un[v].mean(0), 0, CAP_S), rec)
        bs = bin_mae(y[seen_te], np.clip(sn[v].mean(0), 0, CAP_S),
                     rec[seen_te])
        print(f"{tag + view:<40}{u:>8.1f}{s:>8.1f}{f:>8.1f}"
              f"{np.mean(singles):>8.1f} +/-{np.std(singles):>3.1f}   "
              + " ".join(f"{q:5.1f}" for q in bu) + " | "
              + " ".join(f"{q:5.1f}" for q in bs))
        np.savez_compressed(os.path.join(args.out, tag + view + ".npz"),
                            unseen=un[v], seen=sn[v], seen_te=seen_te)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
