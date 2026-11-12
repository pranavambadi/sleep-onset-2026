"""Workstream B.1: re-read the whole night at every step (prefix re-encoding).

Run from the repo root (needs full_table_psg.npz):

    python Track3/validate_prefix.py                    # bidirectional GRU
    python Track3/validate_prefix.py --seeds 3 --hidden 64

The Lullaby GRU reads each window once and keeps one forward state. Here, at
every window t, a BIDIRECTIONAL GRU re-reads everything received so far
(windows 1..t) and the prediction comes from its output at t plus an
attention pool over all positions. Still causal: only the past is used; the
cost is O(t) per step, which the inference budget allows.

Training samples truncation points per night (half in proportion to the
metric weight, half uniform, with importance weights so the expected loss is
W-bMAE), plus a few post-onset points for the auxiliary "asleep" output.
Same inputs as the best feature GRU, same splits and scoring as
sweep_gru.py. Out-of-fold predictions are saved in the same format.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from validate import wbmae  # noqa: F401,E402 (sets sys.path)
from sweep_gru import (_load, _splits, bin_mae, make_inputs,  # noqa: E402
                       score)
from validate_gru import sequences  # noqa: E402
from physio_gbm import CAP_S, metric_weights  # noqa: E402

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
COLS = "fm+post+sem+blink+psg_p"


class PrefixNet(nn.Module):
    def __init__(self, n_in, h=64, do=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(do), nn.Linear(n_in, 2 * h),
                                 nn.GELU())
        self.gru = nn.GRU(2 * h, h, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * h, 1)
        self.drop = nn.Dropout(do)
        self.head = nn.Linear(4 * h, 1)
        self.aux = nn.Linear(4 * h, 1)

    def forward(self, x, lens):
        """x (B, T, F) zero-padded prefixes, lens (B,) -> seconds, aux logit."""
        pk = pack_padded_sequence(self.inp(x), lens.cpu(), batch_first=True,
                                  enforce_sorted=False)
        out, _ = pad_packed_sequence(self.gru(pk)[0], batch_first=True,
                                     total_length=x.shape[1])
        ar = torch.arange(x.shape[1], device=x.device)[None]
        mask = ar < lens[:, None]
        a = self.att(out).squeeze(-1).masked_fill(~mask, -1e9)
        pool = (torch.softmax(a, 1).unsqueeze(-1) * out).sum(1)
        last = out[torch.arange(len(lens)), lens - 1]
        z = self.drop(torch.cat([last, pool], 1))
        return (CAP_S * torch.sigmoid(self.head(z).squeeze(-1)),
                self.aux(z).squeeze(-1))


def gather(inp, seqs_ends):
    """seqs_ends: list of (row indices of a night, prefix length)."""
    T = max(k for _, k in seqs_ends)
    x = np.zeros((len(seqs_ends), T, inp.shape[1]), np.float32)
    for i, (s, k) in enumerate(seqs_ends):
        x[i, :k] = inp[s[:k]]
    return (torch.from_numpy(x),
            torch.tensor([k for _, k in seqs_ends], dtype=torch.long))


def job(a):
    split, seed, args = a
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, y, rec, sub, onset, names, post = _load(TABLE, "all")
    tr, te = _splits(TABLE, sub, rec, split)
    te = te[~post[te]]
    inp = make_inputs(X, tr, "now", COLS, names)
    pre = tr[~post[tr]]
    w = np.zeros(len(y), np.float64)
    w[pre] = metric_weights(y[pre], rec[pre])
    nights = []                          # (rows, n_pre, sampling p, weights)
    for s in sequences(tr, rec, onset):
        n_pre = int((~post[s]).sum())
        p = w[s[:n_pre]] / w[s[:n_pre]].sum()
        q = 0.5 * p + 0.5 / n_pre
        nights.append((s, n_pre, q, p / q))
    model = PrefixNet(inp.shape[1], args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * int(np.ceil(len(nights) / args.nights))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    y32 = y.astype(np.float32)
    for _ in range(args.epochs):
        model.train()
        order = rng.permutation(len(nights))
        for b in range(0, len(order), args.nights):
            items, yt, wt, at = [], [], [], []
            for i in order[b:b + args.nights]:
                s, n_pre, q, iw = nights[i]
                for k in rng.choice(n_pre, args.k_pre, p=q):
                    items.append((s, k + 1))
                    yt.append(y32[s[k]])
                    wt.append(iw[k])
                    at.append(0.0)
                for k in rng.integers(n_pre, len(s), args.k_post):
                    items.append((s, k + 1))
                    yt.append(0.0)
                    wt.append(0.0)
                    at.append(1.0)
            x, lens = gather(inp, items)
            yt, wt, at = (torch.tensor(v, dtype=torch.float32)
                          for v in (yt, wt, at))
            p, a = model(x, lens)
            loss = (wt * (p - yt).abs()).sum() / wt.sum() + args.aux * 100.0 * \
                nn.functional.binary_cross_entropy_with_logits(a, at)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    pred = np.zeros(len(y), np.float32)
    items = [(s, k + 1) for s in sequences(te, rec, onset)
             for k in range(len(s))]
    items.sort(key=lambda it: it[1])     # similar lengths together
    with torch.no_grad():
        for b in range(0, len(items), 512):
            chunk = items[b:b + 512]
            p = model(*gather(inp, chunk))[0].numpy()
            for (s, k), v in zip(chunk, p):
                pred[s[k - 1]] = v
    return split, seed, te, pred[te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--aux", type=float, default=1.0)
    ap.add_argument("--nights", type=int, default=8, help="nights per batch")
    ap.add_argument("--k-pre", type=int, default=12,
                    help="pre-onset truncation points per night per epoch")
    ap.add_argument("--k-post", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="tracks/sleep_onset/outputs/sweeps")
    args = ap.parse_args()
    X, y, rec, sub, onset, _, post = _load(TABLE, "all")
    pre = ~post
    pos = np.cumsum(pre) - 1
    seen_te = _splits(TABLE, sub, rec, "seen")[1]
    seen_te = seen_te[pre[seen_te]]
    t0 = time.time()
    jobs = [(s, k, args) for s in list(range(5)) + ["seen"]
            for k in range(args.seeds)]
    un = np.zeros((args.seeds, len(y)), np.float32)
    sn = np.zeros((args.seeds, len(seen_te)), np.float32)
    with ProcessPoolExecutor(args.workers) as ex:
        for split, seed, te, p in ex.map(job, jobs):
            if split == "seen":
                sn[seed] = p
            else:
                un[seed, te] = p
            print(f"  split {split} seed {seed} done ({time.time() - t0:.0f} s)",
                  flush=True)
    yp, rp, unp, ste = y[pre], rec[pre], un[:, pre], pos[seen_te]
    u, s, f = score(yp, rp, unp.mean(0), ste, sn.mean(0))
    singles = [score(yp, rp, unp[k], ste, sn[k])[2] for k in range(args.seeds)]
    bu = bin_mae(yp, np.clip(unp.mean(0), 0, CAP_S), rp)
    bs = bin_mae(yp[ste], np.clip(sn.mean(0), 0, CAP_S), rp[ste])
    tag = args.tag or (f"prefix_h{args.hidden}_ep{args.epochs}"
                       f"_k{args.k_pre}")
    print(f"\n{'model':<26}{'unseen':>8}{'seen':>8}{'FINAL':>8}{'1-seed':>14}"
          "   bin MAE unseen | seen")
    print(f"{tag:<26}{u:>8.1f}{s:>8.1f}{f:>8.1f}{np.mean(singles):>8.1f} "
          f"+/-{np.std(singles):>3.1f}   "
          + " ".join(f"{v:5.1f}" for v in bu) + " | "
          + " ".join(f"{v:5.1f}" for v in bs))
    np.savez_compressed(os.path.join(args.out, tag + ".npz"), unseen=unp,
                        seen=sn, seen_te=ste)
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
