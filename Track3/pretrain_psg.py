"""Pretrain the window encoder on staged PSG (HMC), for transfer to Muse.

Run from the repo root after `python Track3/prep_hmc.py`:

    python Track3/pretrain_psg.py                 # ~10 epochs on the Apple GPU
    python Track3/pretrain_psg.py --src tracks/sleep_onset/data/external/boas_npz \
        --name boas_encoder          # BOAS headband (prep_boas.py) instead

Task: classify each 5-s window of [F4-M1, E1-M2] (the PSG stand-ins for the
Muse derivations [AF8-TP9, AF7-TP10]) into W / N1 / N2 / N3 / REM, using the
AASM label of its 30-s epoch. The Muse data has one onset label per night;
this gives the encoder dense wake / N1 / N2 supervision instead.

Same `Encoder` as validate_cnn.py (2 input channels). Augmentations aimed at
the PSG -> Muse gap: random gain (dry vs gel electrodes), channel swap (the
two Muse derivations are mirror images), channel dropout.
Whole recordings are held out (10%) to monitor accuracy. Fixed seed.
Writes tracks/sleep_onset/outputs/psg_encoder.pt (encoder state_dict) and
psg_encoder_head.pt (the 5-class linear head), both git-ignored.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--src", default=SRC,
                    help="folder of per-night npz files (prep_hmc.py or "
                         "prep_boas.py); comma-separated to pool corpora")
    ap.add_argument("--name", default="psg_encoder",
                    help="output name: outputs/<name>.pt and <name>_head.pt")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    files = [f for s in args.src.split(",")          # several corpora: a,b
             for f in sorted(glob.glob(os.path.join(s, "*.npz")))]
    held = set(rng.permutation(len(files))[:max(1, len(files) // 10)].tolist())
    Xs, ys, is_val = [], [], []
    for i, f in enumerate(files):
        d = np.load(f)
        Xs.append(d["X"])
        ys.append(d["stage"])
        is_val.append(np.full(len(d["stage"]), i in held))
    X, y, is_val = np.concatenate(Xs), np.concatenate(ys), np.concatenate(is_val)
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    counts = np.bincount(y[tr], minlength=5)
    print(f"{len(files)} recordings ({len(held)} held out) | {len(tr)} train "
          f"windows | stage counts W N1 N2 N3 REM {counts.tolist()}")
    cw = torch.tensor((counts.sum() / (5 * counts)) ** 0.5, dtype=torch.float32,
                      device=args.device)        # soften class imbalance

    enc = Encoder(n_chans=2).to(args.device)
    head = nn.Linear(64, 5).to(args.device)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss(weight=cw)

    def evaluate():
        enc.eval()
        pred = []
        with torch.no_grad():
            for b in range(0, len(va), 2048):
                xb = torch.from_numpy(X[va[b:b + 2048]].astype(np.float32))
                pred.append(head(enc(xb.to(args.device))).argmax(1).cpu())
        pred = torch.cat(pred).numpy()
        cm = np.zeros((5, 5), int)
        np.add.at(cm, (y[va], pred), 1)
        n = cm.sum()
        pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
        acc = np.trace(cm) / n
        recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
        return acc, (acc - pe) / (1 - pe), recall

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        enc.train()
        order = rng.permutation(tr)
        tot = 0.0
        for b in range(0, len(order) - args.batch + 1, args.batch):
            idx = np.sort(order[b:b + args.batch])
            xb = torch.from_numpy(X[idx].astype(np.float32)).to(args.device)
            yb = torch.from_numpy(y[idx].astype(np.int64)).to(args.device)
            B = len(idx)
            gain = torch.exp(torch.empty(B, 1, 1, device=args.device)
                             .uniform_(-0.7, 0.7))             # x0.5 .. x2
            xb = xb * gain
            swap = torch.rand(B, device=args.device) < 0.5
            xb = torch.where(swap[:, None, None], xb.flip(1), xb)
            drop = torch.rand(B, 2, 1, device=args.device) < 0.05
            xb = xb.masked_fill(drop, 0.0)
            loss = lossf(head(enc(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        acc, kappa, rec = evaluate()
        print(f"epoch {ep:2d} loss {tot / (len(order) // args.batch):.3f} | "
              f"held-out acc {acc:.3f} kappa {kappa:.3f} | recall W N1 N2 N3 "
              f"REM {np.round(rec, 2).tolist()} ({time.time() - t0:.0f} s)",
              flush=True)

    os.makedirs(OUT, exist_ok=True)
    torch.save({k: v.cpu() for k, v in enc.state_dict().items()},
               os.path.join(OUT, args.name + ".pt"))
    torch.save({k: v.cpu() for k, v in head.state_dict().items()},
               os.path.join(OUT, args.name + "_head.pt"))
    print("wrote", os.path.join(OUT, args.name + ".pt"))


if __name__ == "__main__":
    main()
