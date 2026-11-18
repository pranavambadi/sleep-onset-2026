"""Window stagers fitted to the Muse onsets (partial labels), nested in the folds.

Run from the repo root after pretrain_psg.py and build_full_table.py --raw:

    python Track3/build_muse_stager.py --arm joint        # HMC stages + Muse
    python Track3/build_muse_stager.py --arm muse         # Muse labels only
    python Track3/build_muse_stager.py --arm joint --mode final

Each Muse onset gives set-valued stage labels (Cour, Sapp and Taskar 2011):
every pre-onset window is W or N1, the 6 windows (30 s) after the onset
marker are N2, later post-onset windows are not used. Loss on a Muse window:
-log(sum of p over its allowed set).

- arm joint: 5-class window stager (W N1 N2 N3 REM), encoder and head start
  from the HMC window encoder (pretrain_psg.py), trained on the Muse partial
  labels plus HMC's full stage labels (cross-entropy). Columns mj_p<stage>.
- arm muse: the same encoder start, a 2-class head (before onset / first 30 s
  after), Muse labels only. Column ms_p0 = logit of "after".

The stager learns from Muse onset labels, so its columns must never be
computed on a night it was trained on and then tested on:

- mode cv: for each of the 6 sweep_gru splits (5 unseen folds + the seen
  split), 5 inner folds grouped by sleeper over the split's TRAINING nights;
  training rows get the inner out-of-fold columns, test rows the mean of the
  5 inner stagers. -> data/muse_stager_<tag>.npz, cols (6, rows, k), used by
  sweep_gru.py with ext=<tag>.
- mode final: 5 folds grouped by sleeper over all 540 nights; every row gets
  out-of-fold columns (to train the final GRUs) and the 5 stagers are saved
  (outputs/muse_stager_<tag>.pt); a new stream gets their mean, as the test
  rows do in cv mode.
Window-level only (no state), so the columns do not depend on where a
stream starts. Inputs [AF8 - TP9, AF7 - TP10] as for the HMC stage columns,
averaged over the two channel orders.
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn

from validate import seen_split, unseen_splits  # noqa: E402 (sets sys.path)
from validate_cnn import Encoder  # noqa: E402

HMC = "tracks/sleep_onset/data/external/hmc_npz"
OUT = "tracks/sleep_onset/outputs"
DATA = "tracks/sleep_onset/data"
TABLE = os.path.join(DATA, "full_table.npz")
RAW = os.path.join(DATA, "full_raw.npz")
N_AFTER = 6                         # windows after the marker labelled N2
STAGES = "W N1 N2 N3 R".split()


def muse_data():
    t = np.load(TABLE)
    rec, sub, post, el = t["recording"], t["subject"], t["post"], t["X"][:, 0]
    raw = np.load(RAW)["X"]
    d = np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 3]], 1)
    d = d.astype(np.float16)
    del raw
    lab = np.full(len(rec), -1, np.int64)           # -1 unused, 0 pre, 1 N2
    lab[~post] = 0
    starts = np.flatnonzero(np.r_[True, np.diff(rec) != 0])
    for a, b in zip(starts, np.r_[starts[1:], len(rec)]):
        assert np.all(np.diff(el[a:b]) > 0), "rows not in time order"
        k = a + np.flatnonzero(post[a:b])[:N_AFTER]
        lab[k] = 1
    return d, lab, rec, sub


def hmc_data():
    Xs, ys = [], []
    for f in sorted(glob.glob(os.path.join(HMC, "SN*.npz"))):
        z = np.load(f)
        Xs.append(z["X"])
        ys.append(z["stage"].astype(np.int64))
    return np.concatenate(Xs), np.concatenate(ys)


class WinStager(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.enc = Encoder(n_chans=2)
        self.head = nn.Linear(64, k)

    def forward(self, x):
        return self.head(self.enc(x))


def augment(x):
    B = len(x)
    x = x * torch.exp(torch.empty(B, 1, 1, device=x.device).uniform_(-0.7, 0.7))
    swap = torch.rand(B, device=x.device) < 0.5
    x = torch.where(swap[:, None, None], x.flip(1), x)
    return x.masked_fill(torch.rand(B, 2, 1, device=x.device) < 0.05, 0.0)


def train_stager(arm, d, lab, rows, hmc, seed, args):
    """rows: Muse training rows (any label); returns the eval-mode model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = args.device
    k = 5 if arm == "joint" else 2
    m = WinStager(k).to(dev)
    m.enc.load_state_dict(torch.load(os.path.join(OUT, "psg_encoder.pt"),
                                     weights_only=True))
    if arm == "joint":
        m.head.load_state_dict(torch.load(
            os.path.join(OUT, "psg_encoder_head.pt"), weights_only=True))
    # allowed-class masks: joint pre {W, N1}, after {N2}; muse pre {0}, after {1}
    if arm == "joint":
        allow = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.bool)
    else:
        allow = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)
    allow = allow.to(dev)
    pre = rows[lab[rows] == 0]
    aft = rows[lab[rows] == 1]
    n_pre, n_aft = args.batch * 3 // 4, args.batch // 4
    steps = args.epochs * (len(pre) // n_pre)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    if hmc is not None:
        hX, hy = hmc
        cnt = np.bincount(hy, minlength=5)
        ce = nn.CrossEntropyLoss(weight=torch.tensor(
            (cnt.sum() / (5 * cnt)) ** 0.5, dtype=torch.float32, device=dev))
    m.train()
    for _ in range(steps):
        idx = np.sort(np.r_[rng.choice(pre, n_pre), rng.choice(aft, n_aft)])
        xb = augment(torch.from_numpy(d[idx].astype(np.float32)).to(dev))
        lp = torch.log_softmax(m(xb), 1)
        a = allow[torch.from_numpy(lab[idx]).to(dev)]
        loss = -torch.logsumexp(lp.masked_fill(~a, -1e9), 1).mean()
        if hmc is not None:
            j = np.sort(rng.integers(0, len(hy), args.batch))
            hb = augment(torch.from_numpy(hX[j].astype(np.float32)).to(dev))
            loss = loss + args.hmc_w * ce(m(hb), torch.from_numpy(hy[j]).to(dev))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
    return m.eval()


@torch.no_grad()
def columns(m, d, rows, dev):
    """Log-probabilities (k) of the given rows, mean over channel orders."""
    out = []
    for b in range(0, len(rows), 4096):
        x = torch.from_numpy(d[rows[b:b + 4096]].astype(np.float32)).to(dev)
        lp = 0.5 * (torch.log_softmax(m(x), 1) + torch.log_softmax(m(x.flip(1)), 1))
        out.append(torch.log_softmax(lp, 1).cpu().numpy())
    return np.concatenate(out)


def to_cols(lp, arm):
    return lp if arm == "joint" else (lp[:, 1:2] - lp[:, 0:1])


def report(lp, lab, y, rows, arm, tag):
    """Mean probability by time to onset on rows the stager never saw."""
    p = np.exp(lp)
    yy, ll = y[rows], lab[rows]
    parts = []
    for name, msk in (("600+", (ll == 0) & (yy >= 600)),
                      ("90-300", (ll == 0) & (yy >= 90) & (yy < 300)),
                      ("0-40", (ll == 0) & (yy < 40)), ("after", ll == 1)):
        v = p[msk].mean(0)
        parts.append(f"{name} " + ("/".join(f"{x:.2f}" for x in v)
                                   if arm == "joint" else f"{v[1]:.2f}"))
    print(f"    {tag}: " + " | ".join(parts), flush=True)


def fold_runs(arm, d, lab, y, nights_rows, sub, hmc, args, seed0):
    """GroupKFold(5) by sleeper over the given rows: out-of-fold log-probs
    for those rows and the 5 models."""
    lp = np.zeros((len(nights_rows), 5 if arm == "joint" else 2), np.float32)
    models = []
    for i, (a, b) in enumerate(GroupKFold(5).split(
            nights_rows, groups=sub[nights_rows])):
        m = train_stager(arm, d, lab, nights_rows[a], hmc, seed0 + i, args)
        lp[b] = columns(m, d, nights_rows[b], args.device)
        report(lp[b], lab, y, nights_rows[b], arm, f"inner {i}")
        models.append(m)
    return lp, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["joint", "muse"], required=True)
    ap.add_argument("--mode", choices=["cv", "final"], default="cv")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hmc-w", type=float, default=1.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()
    tag = args.tag or ("mj" if args.arm == "joint" else "ms")
    names = ([f"{tag}_p{s}" for s in STAGES] if args.arm == "joint"
             else [f"{tag}_p0"])
    t0 = time.time()
    d, lab, rec, sub = muse_data()
    y = np.load(TABLE)["y"]
    hmc = hmc_data() if args.arm == "joint" else None
    print(f"Muse {len(d)} windows ({(lab == 0).sum()} before onset, "
          f"{(lab == 1).sum()} labelled N2) | HMC "
          f"{0 if hmc is None else len(hmc[1])} windows "
          f"({time.time() - t0:.0f} s)", flush=True)
    allrows = np.arange(len(rec))

    if args.mode == "final":
        lp, models = fold_runs(args.arm, d, lab, y, allrows, sub, hmc, args, 100)
        np.savez_compressed(os.path.join(DATA, f"muse_stager_{tag}_final.npz"),
                            cols=to_cols(lp, args.arm).astype(np.float32),
                            names=np.array(names))
        torch.save({"arm": args.arm, "names": names,
                    "models": [{k: v.cpu() for k, v in m.state_dict().items()}
                               for m in models]},
                   os.path.join(OUT, f"muse_stager_{tag}.pt"))
        print(f"wrote muse_stager_{tag}_final.npz and outputs/muse_stager_"
              f"{tag}.pt ({time.time() - t0:.0f} s)")
        return

    cols = np.zeros((6, len(rec), len(names)), np.float32)
    for s, split in enumerate(list(range(5)) + ["seen"]):
        tr, te = (seen_split(sub, rec) if split == "seen"
                  else unseen_splits(sub, 5)[split])
        assert not np.isin(rec[tr], rec[te]).any()
        print(f"split {split}: {len(np.unique(rec[tr]))} training nights, "
              f"{len(np.unique(rec[te]))} test nights", flush=True)
        lp_tr, models = fold_runs(args.arm, d, lab, y, tr, sub, hmc, args,
                                  10 * s)
        lp_te = np.mean([columns(m, d, te, args.device) for m in models], 0)
        lp_te = lp_te - np.log(np.exp(lp_te).sum(1, keepdims=True))
        report(lp_te, lab, y, te, args.arm, "test (mean of 5)")
        cols[s, tr] = to_cols(lp_tr, args.arm)
        cols[s, te] = to_cols(lp_te, args.arm)
        print(f"  ({time.time() - t0:.0f} s)", flush=True)
    out = os.path.join(DATA, f"muse_stager_{tag}.npz")
    np.savez_compressed(out, cols=cols, names=np.array(names))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
