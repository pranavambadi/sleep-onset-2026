"""Causal sequence stager on HMC PSG, applied to Muse as stage-probability features.

Run from the repo root after prep_hmc.py and pretrain_psg.py:

    python Track3/pretrain_psg_seq.py            # train, then write the table

Model: the window encoder (initialised from pretrain_psg.py) -> one-direction
GRU -> W / N1 / N2 / N3 / REM per 5-s window. Trained on random 8-minute
crops of the HMC nights with a zero initial state, so it works from the
start of a stream and only ever looks backwards.

Then it replays every Muse recording from its start through the frozen
stager and appends the 5 log-probabilities per window ("psgs_p*") to
full_table.npz -> tracks/sleep_onset/data/full_table_psg.npz, next to the
context-free probabilities of the window encoder alone ("psg_p*").
The stager only sees HMC labels, so these columns are legitimate inputs for
every cross-validation fold.
Weights: tracks/sleep_onset/outputs/psg_stager.pt (git-ignored).
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
from torch import nn

from validate import wbmae  # noqa: F401,E402 (sets sys.path)
from validate_cnn import Encoder  # noqa: E402

SRC = "tracks/sleep_onset/data/external/hmc_npz"
OUT = "tracks/sleep_onset/outputs"
TABLE = "tracks/sleep_onset/data/full_table.npz"
RAW = "tracks/sleep_onset/data/full_raw.npz"
CROP = 96


class Stager(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.enc = Encoder(n_chans=2)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 5)

    def forward(self, x, h=None):
        """x (B, T, 2, 640) -> logits (B, T, 5), state."""
        B, T = x.shape[:2]
        out, h = self.gru(self.enc(x.flatten(0, 1)).view(B, T, -1), h)
        return self.head(out), h


def kappa(y, p):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (y, p), 1)
    n = cm.sum()
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    acc = np.trace(cm) / n
    return acc, (acc - pe) / (1 - pe), np.diag(cm) / np.maximum(cm.sum(1), 1)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    files = sorted(glob.glob(os.path.join(SRC, "SN*.npz")))
    held = set(rng.permutation(len(files))[:max(1, len(files) // 10)].tolist())
    recs = [(np.load(f)["X"], np.load(f)["stage"].astype(np.int64))
            for f in files]
    tr = [r for i, r in enumerate(recs) if i not in held]
    va = [r for i, r in enumerate(recs) if i in held]
    counts = np.bincount(np.concatenate([r[1] for r in tr]), minlength=5)
    dev = args.device
    model = Stager().to(dev)
    init = os.path.join(OUT, "psg_encoder.pt")
    if os.path.exists(init):
        model.enc.load_state_dict(torch.load(init, weights_only=True))
    cw = torch.tensor((counts.sum() / (5 * counts)) ** 0.5,
                      dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=cw)
    steps_ep = sum(len(r[1]) for r in tr) // (args.batch * CROP)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * steps_ep)
    lens = np.array([len(r[1]) for r in tr], float)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps_ep):
            xb, yb = [], []
            for i in rng.choice(len(tr), args.batch, p=lens / lens.sum()):
                a = rng.integers(0, len(tr[i][1]) - CROP)
                xb.append(tr[i][0][a:a + CROP])
                yb.append(tr[i][1][a:a + CROP])
            xb = torch.from_numpy(np.stack(xb).astype(np.float32)).to(dev)
            yb = torch.from_numpy(np.stack(yb)).to(dev)
            B = len(xb)                 # per-crop gain, channel swap, dropout
            xb = xb * torch.exp(torch.empty(B, 1, 1, 1, device=dev)
                                .uniform_(-0.7, 0.7))
            swap = torch.rand(B, device=dev) < 0.5
            xb = torch.where(swap[:, None, None, None], xb.flip(2), xb)
            drop = torch.rand(B, 1, 2, 1, device=dev) < 0.05
            xb = xb.masked_fill(drop, 0.0)
            logits, _ = model(xb)
            loss = lossf(logits.flatten(0, 1), yb.flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        ys, ps = [], []
        with torch.no_grad():            # whole held-out nights, causally
            for X, y in va:
                h, out = None, []
                for a in range(0, len(y), 720):
                    lg, h = model(torch.from_numpy(
                        X[a:a + 720].astype(np.float32))[None].to(dev), h)
                    out.append(lg[0].argmax(1).cpu().numpy())
                ys.append(y)
                ps.append(np.concatenate(out))
        acc, k, rec = kappa(np.concatenate(ys), np.concatenate(ps))
        print(f"epoch {ep:2d} loss {tot / steps_ep:.3f} | held-out acc "
              f"{acc:.3f} kappa {k:.3f} | recall W N1 N2 N3 REM "
              f"{np.round(rec, 2).tolist()} ({time.time() - t0:.0f} s)",
              flush=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(OUT, "psg_stager.pt"))
    return model.cpu().eval()


def apply(model):
    """Append stage log-probabilities of every Muse window to the table."""
    t = dict(np.load(TABLE))
    raw = np.load(RAW)["X"]
    d = np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 3]], 1)
    rec = t["recording"]
    cuts = np.flatnonzero(np.diff(rec)) + 1
    seq = np.zeros((len(d), 5), np.float32)
    ctxfree = np.zeros((len(d), 5), np.float32)
    head_path = os.path.join(OUT, "psg_encoder_head.pt")
    enc0, head0 = Encoder(2), nn.Linear(64, 5)
    enc0.load_state_dict(torch.load(os.path.join(OUT, "psg_encoder.pt"),
                                    weights_only=True))
    head0.load_state_dict(torch.load(head_path, weights_only=True))
    enc0.eval()
    with torch.no_grad():
        for idx in np.split(np.arange(len(d)), cuts):
            x = torch.from_numpy(d[idx])
            # average over the two channel orders: no left/right preference
            lp = sum(torch.log_softmax(model(xx[None])[0][0], 1)
                     for xx in (x, x.flip(1))) / 2
            seq[idx] = lp.numpy()
            e = 0.5 * (enc0(x) + enc0(x.flip(1)))
            ctxfree[idx] = torch.log_softmax(head0(e), 1).numpy()
    st = "W N1 N2 N3 R".split()
    t["X"] = np.concatenate([t["X"], ctxfree, seq], 1)
    t["names"] = np.array(list(t["names"]) + [f"psg_p{s}" for s in st]
                          + [f"psgs_p{s}" for s in st])
    out = TABLE.replace(".npz", "_psg.npz")
    np.savez_compressed(out, **t)
    y, post = t["y"], t["post"]
    print("mean sequence-stager probabilities W N1 N2 N3 REM by time to onset")
    for name, m in (("600 s+", ~post & (y >= 600)),
                    ("300-600", ~post & (y >= 300) & (y < 600)),
                    ("90-300", ~post & (y >= 90) & (y < 300)),
                    ("40-90", ~post & (y >= 40) & (y < 90)),
                    ("0-40", ~post & (y < 40)), ("post-onset", post)):
        print(f"  {name:<11}", np.exp(seq[m]).mean(0).round(2))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apply-only", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.apply_only:
        model = Stager()
        model.load_state_dict(torch.load(os.path.join(OUT, "psg_stager.pt"),
                                         weights_only=True))
        model.eval()
    else:
        model = train(args)
    apply(model)


if __name__ == "__main__":
    main()
