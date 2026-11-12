"""Does a small GRU beat the GBM? Same seen/unseen splits as validate.py.

Run from the repo root, on the feature table the GBM training run cached:

    python Track3/validate_gru.py --table feature_table.npz
    python Track3/validate_gru.py --table feature_table.npz --quick

The GRU reads the SAME per-window features as the GBM (the 40 "now" columns
plus elapsed time), one window at a time, and carries a hidden state through
each recording. So it learns its own temporal context instead of the
hand-built running averages. Running it over a whole recording at once gives
exactly what streaming it window by window would, so it is causal.

Rows reported (lower is better, seconds):
  gbm_now+elapsed   the current submission (sealed-1 scored 50.64)
  gru@E             the GRU after E training epochs
  blend@E           average of the GBM and gru@E predictions

Picking the best E from this table peeks at the test folds a little; treat
differences under ~1 s as noise and prefer the E that is good on both
unseen and seen.
"""

import argparse
import time

import numpy as np
import torch
from torch import nn

# validate.py sets up sys.path (solvers/ and the repo root) on import.
from validate import (column_sets, fit_predict, seen_split,  # noqa: E402
                      unseen_splits, wbmae)
from physio_gbm import CAP_S, context_names, feature_names  # noqa: E402
from physio_gbm import metric_weights  # noqa: E402


# ---------------------------------------------------------------------------
# Inputs: robust z-scores of the "now" features + elapsed time
# ---------------------------------------------------------------------------
class Standardizer:
    """Median/IQR scaling fit on TRAINING windows only, clipped to +/-5.

    NaN (invalid channel pair) becomes 0 = "typical value"; the
    n_valid_channels feature tells the network when that happened.
    """

    def fit(self, F):
        self.med = np.nanmedian(F, 0)
        q75, q25 = np.nanpercentile(F, [75, 25], 0)
        scale = (q75 - q25) / 1.349
        scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
        self.scale = scale
        self.med[~np.isfinite(self.med)] = 0.0
        return self

    def transform(self, F):
        Z = np.clip((F - self.med) / self.scale, -5, 5)
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)


def gru_inputs(X, std):
    """(N, 242 context columns) -> (N, 42) network inputs."""
    n_feat = len(feature_names())
    now = std.transform(X[:, 2:2 + n_feat])
    elapsed = X[:, 0:1]
    t = np.concatenate([np.log1p(elapsed / 60.0) / 3.0,   # ~0..1
                        elapsed / 1500.0], 1).astype(np.float32)
    return np.concatenate([now, t], 1)


def sequences(idx, rec, onset):
    """Split row indices into per-recording index arrays, in time order."""
    idx = idx[np.lexsort((onset[idx], rec[idx]))]
    cuts = np.flatnonzero(np.diff(rec[idx])) + 1
    return np.split(idx, cuts)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class SleepGRU(nn.Module):
    def __init__(self, n_in, hidden=64, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(dropout),
                                 nn.Linear(n_in, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x, h=None):
        """x: (B, T, n_in) -> seconds to onset (B, T), new hidden state."""
        out, h = self.gru(self.inp(x), h)
        return CAP_S * torch.sigmoid(self.head(out).squeeze(-1)), h


def _pad(seqs, arrays, device):
    """Stack ragged sequences, zero-padded at the END (harmless for a
    forward GRU: padding never feeds into earlier steps)."""
    T = max(len(s) for s in seqs)
    out = []
    for a in arrays:
        shape = (len(seqs), T) + a.shape[1:]
        buf = np.zeros(shape, np.float32)
        for i, s in enumerate(seqs):
            buf[i, :len(s)] = a[s]
        out.append(torch.from_numpy(buf).to(device))
    return out


def predict_gru(model, inp, seqs, device, batch=64):
    model.eval()
    pred = np.empty(len(inp), np.float32)
    with torch.no_grad():
        for b in range(0, len(seqs), batch):
            chunk = seqs[b:b + batch]
            (x,) = _pad(chunk, [inp], device)
            p, _ = model(x)
            p = p.cpu().numpy()
            for i, s in enumerate(chunk):
                pred[s] = p[i, :len(s)]
    return pred


def train_gru(inp, y, w, seqs, epochs, eval_at, eval_fn, seed=0,
              hidden=64, lr=2e-3, batch=32, device="cpu", log=print):
    """Weighted L1 (== W-bMAE on the training set) with AdamW + cosine LR.

    Calls eval_fn(model, epoch) after each epoch listed in eval_at.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SleepGRU(inp.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = y.astype(np.float32)
    w = w.astype(np.float32)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(seqs))
        tot = 0.0
        for b in range(0, len(order), batch):
            chunk = [seqs[i] for i in order[b:b + batch]]
            x, yt, wt = _pad(chunk, [inp, y, w], device)   # pad weight = 0
            p, _ = model(x)
            loss = (wt * (p - yt).abs()).sum() / wt.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(chunk)
        sched.step()
        if ep in eval_at:
            log(f"    epoch {ep:3d}  train loss {tot / len(seqs):6.1f}")
            eval_fn(model, ep)
    return model


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def run_split(X, y, rec, onset, tr, te, args, device, gbm_cols, gbm_kw):
    """Predictions on `te` for the GBM and the GRU at each eval epoch."""
    std = Standardizer().fit(X[tr, 2:2 + len(feature_names())])
    inp = gru_inputs(X, std)
    w = np.zeros(len(y), np.float32)
    w[tr] = metric_weights(y[tr], rec[tr])
    tr_seqs = sequences(tr, rec, onset)
    te_seqs = sequences(te, rec, onset)

    out = {"gbm_now+elapsed": fit_predict("now+elapsed", gbm_cols, X, y, rec,
                                          tr, te, gbm_kw)}
    gru_preds = {e: np.zeros(len(te)) for e in args.eval_at}
    for seed in range(args.seeds):
        def eval_fn(model, ep):
            p = predict_gru(model, inp, te_seqs, device)
            gru_preds[ep] += p[te] / args.seeds
        train_gru(inp, y, w, tr_seqs, max(args.eval_at), set(args.eval_at),
                  eval_fn, seed=seed, hidden=args.hidden, lr=args.lr,
                  device=device)
    for e, p in gru_preds.items():
        out[f"gru@{e}"] = p
        out[f"blend@{e}"] = 0.5 * (p + out["gbm_now+elapsed"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="feature_table.npz")
    ap.add_argument("--quick", action="store_true",
                    help="3 folds, fewer epochs and GBM rounds")
    ap.add_argument("--eval-at", default=None,
                    help="comma-separated epochs to score, e.g. 10,20,40")
    ap.add_argument("--seeds", type=int, default=1,
                    help="GRU seeds averaged per split")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cpu",
                    help="cpu, cuda, or mps (Apple GPU; often no faster here)")
    args = ap.parse_args()
    default_eval = "10,20,40" if args.quick else "20,40,80"
    args.eval_at = sorted(int(e) for e in
                          (args.eval_at or default_eval).split(","))

    t = np.load(args.table)
    X, y, rec, sub, onset = (t["X"], t["y"], t["recording"], t["subject"],
                             t["onset"])
    assert X.shape[1] == len(context_names()), "table/feature code mismatch"
    print(f"{len(y)} windows | {len(np.unique(rec))} recordings | "
          f"{len(np.unique(sub))} sleepers | GRU hidden {args.hidden}, "
          f"seeds {args.seeds}, epochs {args.eval_at}")

    gbm_kw = dict(max_iter=150, learning_rate=0.1) if args.quick else {}
    gbm_cols = column_sets(X.shape[1])["now+elapsed"]
    folds = unseen_splits(sub, 3 if args.quick else 5)
    seen_tr, seen_te = seen_split(sub, rec)
    device = torch.device(args.device)
    t0 = time.time()

    unseen = {}
    for k, (tr, te) in enumerate(folds):
        print(f"unseen fold {k + 1}/{len(folds)}")
        for name, p in run_split(X, y, rec, onset, tr, te, args, device,
                                 gbm_cols, gbm_kw).items():
            unseen.setdefault(name, np.empty(len(y)))[te] = p
    print("seen split")
    seen = run_split(X, y, rec, onset, seen_tr, seen_te, args, device,
                     gbm_cols, gbm_kw)

    print(f"\n{'model':<18}{'unseen':>10}{'seen':>10}{'FINAL':>10}")
    for name in unseen:
        u = wbmae(y, np.clip(unseen[name], 0, CAP_S), rec)
        s = wbmae(y[seen_te], np.clip(seen[name], 0, CAP_S), rec[seen_te])
        print(f"{name:<18}{u:>10.1f}{s:>10.1f}{(u + s) / 2:>10.1f}")
    print(f"\n({time.time() - t0:.0f} s) Lower is better. sealed-1 "
          "(gbm_now+elapsed) scored 50.64 on Codabench.")


if __name__ == "__main__":
    main()
