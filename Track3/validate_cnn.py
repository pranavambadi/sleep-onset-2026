"""Workstream 2: raw-signal CNN encoder per 5-s window + GRU, end to end.

Run from the repo root (needs dump_raw.py and build_event_table.py outputs):

    python Track3/validate_cnn.py --mode cnn        # raw signal + elapsed time
    python Track3/validate_cnn.py --mode hybrid     # + hand-built features
    python Track3/validate_cnn.py --mode hybrid --rows train --seeds 3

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
from sweep_gru import bin_mae, score  # noqa: E402
from physio_gbm import CAP_S, metric_weights  # noqa: E402

RAW = "tracks/sleep_onset/data/raw_windows.npz"
TABLE = "tracks/sleep_onset/data/event_table.npz"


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


class CnnGru(nn.Module):
    def __init__(self, n_extra, hidden=64, dropout=0.2, n_chans=4):
        super().__init__()
        self.enc = Encoder(n_chans)
        self.inp = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(64 + n_extra, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, raw, extra):
        """raw (B, T, C, 640), extra (B, T, n_extra) -> seconds (B, T)."""
        B, T = raw.shape[:2]
        e = self.enc(raw.flatten(0, 1)).view(B, T, -1)
        out, _ = self.gru(self.inp(torch.cat([e, extra], -1)))
        return CAP_S * torch.sigmoid(self.head(out).squeeze(-1))


def batch(seqs, raw, extra, y, w, device, flip=False):
    T = max(len(s) for s in seqs)
    R = np.zeros((len(seqs), T) + raw.shape[1:], np.float32)
    E = np.zeros((len(seqs), T, extra.shape[1]), np.float32)
    Y = np.zeros((len(seqs), T), np.float32)
    W = np.zeros((len(seqs), T), np.float32)
    for i, s in enumerate(seqs):
        r = raw[s]
        if flip and np.random.rand() < 0.5:      # mirror left/right montage
            r = r[:, ::-1]
        R[i, :len(s)], E[i, :len(s)] = r, extra[s]
        Y[i, :len(s)], W[i, :len(s)] = y[s], w[s]
    return [torch.from_numpy(a).to(device) for a in (R, E, Y, W)]


def run_split(raw, extra, y, rec, onset, tr, te, args, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    w = np.zeros(len(y), np.float32)
    w[tr] = metric_weights(y[tr], rec[tr])
    tr_seqs, te_seqs = sequences(tr, rec, onset), sequences(te, rec, onset)
    model = CnnGru(extra.shape[1], args.hidden,
                   n_chans=raw.shape[1]).to(device)
    if args.init:
        model.enc.load_state_dict(torch.load(args.init, map_location=device,
                                             weights_only=True))
    if args.freeze:
        for p in model.enc.parameters():
            p.requires_grad = False
    enc_lr = args.lr * (args.enc_lr_scale if args.init else 1.0)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.enc.parameters() if p.requires_grad],
         "lr": enc_lr},
        {"params": [p for n, p in model.named_parameters()
                    if not n.startswith("enc.")], "lr": args.lr}],
        weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(args.epochs):
        model.train()
        if args.freeze:
            model.enc.eval()
        order = np.random.permutation(len(tr_seqs))
        tot = 0.0
        for b in range(0, len(order), args.batch):
            chunk = [tr_seqs[i] for i in order[b:b + args.batch]]
            R, E, Y, W = batch(chunk, raw, extra, y, w, device, flip=True)
            loss = (W * (model(R, E) - Y).abs()).sum() / W.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(chunk)
        sched.step()
    print(f"      seed {seed} final train loss {tot / len(tr_seqs):.1f}",
          flush=True)
    model.eval()
    pred = np.zeros(len(y), np.float32)
    with torch.no_grad():
        for b in range(0, len(te_seqs), 16):
            chunk = te_seqs[b:b + 16]
            R, E, _, _ = batch(chunk, raw, extra, y, w, device)
            p = model(R, E).cpu().numpy()
            for i, s in enumerate(chunk):
                pred[s] = p[i, :len(s)]
    return pred[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["cnn", "hybrid"])
    ap.add_argument("--rows", default="all", choices=["all", "train"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None, help="encoder state_dict (.pt)")
    ap.add_argument("--enc-lr-scale", type=float, default=0.3,
                    help="encoder LR multiplier when --init is given")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--deriv", action="store_true",
                    help="feed the 2 fronto-mastoid derivations [AF8-TP9, "
                         "AF7-TP10] instead of the 4 raw channels (needed "
                         "for the PSG-pretrained encoder)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="tracks/sleep_onset/outputs/sweeps")
    args = ap.parse_args()

    r, t = np.load(RAW), np.load(TABLE)
    keep = (r["split"] == 0) if args.rows == "train" else np.ones(len(r["y"]), bool)
    raw, y, rec, sub, onset = (r[k][keep] for k in
                               ("X", "y", "recording", "subject", "onset"))
    if args.deriv:
        raw = np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 3]], 1)
    X = t["X"][keep]
    y = y.astype(np.float32)
    elapsed = X[:, 0:1]
    tfeat = np.concatenate([np.log1p(elapsed / 60.0) / 3.0, elapsed / 1500.0],
                           1).astype(np.float32)
    folds = unseen_splits(sub, 5)
    seen_tr, seen_te = seen_split(sub, rec)
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(np.unique(sub))} sleepers | mode {args.mode} | "
          f"{args.epochs} epochs | {args.seeds} seeds | {args.device}")
    t0 = time.time()

    def extra_for(tr):
        if args.mode == "cnn":
            return tfeat
        std = Standardizer().fit(X[tr, 2:])
        return np.concatenate([std.transform(X[:, 2:]), tfeat], 1)

    un = np.zeros((args.seeds, len(y)), np.float32)
    sn = np.zeros((args.seeds, len(seen_te)), np.float32)
    for k, (tr, te) in enumerate(folds + [(seen_tr, seen_te)]):
        name = f"unseen fold {k + 1}/5" if k < 5 else "seen split"
        print(f"{name} ({time.time() - t0:.0f} s)", flush=True)
        extra = extra_for(tr)
        for seed in range(args.seeds):
            p = run_split(raw, extra, y, rec, onset, tr, te, args, seed,
                          args.device)
            if k < 5:
                un[seed, te] = p
            else:
                sn[seed] = p

    u, s, f = score(y, rec, un.mean(0), seen_te, sn.mean(0))
    singles = [score(y, rec, un[k], seen_te, sn[k])[2]
               for k in range(args.seeds)]
    bu = bin_mae(y, np.clip(un.mean(0), 0, CAP_S), rec)
    bs = bin_mae(y[seen_te], np.clip(sn.mean(0), 0, CAP_S), rec[seen_te])
    tag = args.tag or f"cnn_{args.mode}_{args.rows}_ep{args.epochs}" + (
        "_deriv" if args.deriv else "") + ("_init" if args.init else "") + ("_frozen" if args.freeze else "")
    print(f"\n{'model':<34}{'unseen':>8}{'seen':>8}{'FINAL':>8}{'1-seed':>14}"
          "   bin MAE unseen | seen")
    print(f"{tag:<34}{u:>8.1f}{s:>8.1f}{f:>8.1f}"
          f"{np.mean(singles):>8.1f} +/-{np.std(singles):>3.1f}   "
          + " ".join(f"{v:5.1f}" for v in bu) + " | "
          + " ".join(f"{v:5.1f}" for v in bs))
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, tag + ".npz"), unseen=un,
                        seen=sn, seen_te=seen_te)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
