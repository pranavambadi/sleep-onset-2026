"""Workstream B.4: blend saved out-of-fold predictions, weights fitted out of fold.

Run from the repo root (no training; reads tracks/sleep_onset/outputs/sweeps):

    python Track3/blend_oof.py                      # default member set
    python Track3/blend_oof.py --use dist256,l1,cnn_hmc,cnn_boas
    python Track3/blend_oof.py --list

Each member is the seed average of one or more saved files (sweep_gru.py,
validate_cnn.py, validate_prefix.py: `unseen` (seeds, pre-onset rows),
`seen` (seeds, seen-test rows), `seen_te`).

Reported per member set:
- equal:  plain mean of the members;
- fitted: non-negative weights summing to 1 that minimise the metric-weighted
  absolute error (= W-bMAE). They are never scored on rows they were fitted
  on: for the unseen score they are fitted on 4/5 of the sleepers' out-of-fold
  predictions and applied to the remaining 1/5 (sleeper-grouped folds); for
  the seen score they are fitted on the out-of-fold predictions of the nights
  that are not seen-test nights.
- the weights fitted on all rows are printed for information only.

No snapping anywhere.
"""

import argparse
import os

import numpy as np
import torch

from validate import unseen_splits, wbmae  # noqa: E402 (sets sys.path)
from physio_gbm import CAP_S, metric_weights  # noqa: E402

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
DIR = "tracks/sleep_onset/outputs/sweeps"
C = "cols=fm+post+sem+blink+psg_p,aux=1.0"

MEMBERS = {
    # feature GRUs (3 seeds each)
    "l1": [f"h=128,{C}__full"],
    "dist128": [f"h=128,tgt=dist,{C}__full"],
    "dist256": [f"h=256,do=0.35,tgt=dist,{C}__full"],
    "dist128L2": [f"h=128,L=2,tgt=dist,{C}__full"],
    "dist256L2": [f"h=256,L=2,do=0.35,tgt=dist,{C}__full"],
    "dist256ep30": [f"h=256,do=0.35,ep=30,tgt=dist,{C}__full"],
    "dist384": [f"h=384,do=0.4,tgt=dist,{C}__full"],
    "dist256L2ep30": [f"h=256,L=2,do=0.35,ep=30,tgt=dist,{C}__full"],
    # raw two-derivation CNN + GRU
    "cnn_hmc": ["cnn_cnn_ep20_aux1_deriv_init",
                "cnn_cnn_ep20_aux1_deriv_init_s1"],          # seeds 0, 1, 2
    "cnn_hmc_dist": ["cnn_cnn_ep20_aux1_deriv_init_dist"],   # seeds 0, 1
    "cnn_boas": ["cnn_cnn_ep20_aux1_deriv_init_left",
                 "cnn_cnn_ep20_aux1_deriv_init_left_s1"],    # seeds 0, 1, 2
    "cnn_left": ["cnn_cnn_ep20_aux1_deriv_left",
                 "cnn_cnn_ep20_aux1_deriv_left_s1"],         # scratch control
    "cnn_joint_cross": ["cnn_joint_cross"],     # HMC + BOAS encoder, 3 seeds
    "cnn_joint_left": ["cnn_joint_left"],
    "dist256boas": [f"h=256,do=0.35,tgt=dist,{C.replace('psg_p', 'psg_p+boas_p')}__full"],
    "prefix": ["prefix_h64_ep20_k12"],
    # review items (Nov 14): metric weight split, signed post-onset target
    "dist256g25": [f"h=256,do=0.35,tgt=dist,{C},gam=0.25__full"],
    "dist256g50": [f"h=256,do=0.35,tgt=dist,{C},gam=0.5__full"],
    "dist256sp": [f"h=256,do=0.35,tgt=dist,{C},sp=1__full"],
    "dist256wide": [f"h=256,do=0.35,tgt=dist,{C},wide=1__full"],
    "dist256tw": [f"h=256,do=0.35,tgt=dist,{C},tw=0.22,twm=all__full"],
    # CNNs with the signal scaled by the night's amplitude so far (B.5)
    "cnn_hmc_raw": ["b5_hmc_raw"],
    "cnn_hmc_raw6": ["b5_hmc_raw", "b5_hmc_raw_s3"],
    "cnn_boas_raw": ["b5_boas_raw"],
    "cnn_hmc_emb": ["b5_hmc_emb"],
    # trajectory retrieval (validate_retrieval.py), no network
    "retr_sup": ["retr_k=4096,d=8,proj=sup"],
    "retr_pca": ["retr_k=1024"],
}
DEFAULT = "dist256,dist128,l1,cnn_hmc,cnn_hmc_dist,cnn_boas"


def load_member(files):
    un, sn, idx = [], [], None
    for f in files:
        d = np.load(os.path.join(DIR, f + ".npz"))
        un.append(d["unseen"])
        sn.append(d["seen"])
        assert idx is None or np.array_equal(idx, d["seen_te"]), f
        idx = d["seen_te"]
    return (np.concatenate(un).mean(0), np.concatenate(sn).mean(0), idx,
            sum(len(u) for u in un))


def fit_weights(P, y, w, steps=400):
    """Simplex weights minimising sum(w * |P @ a - y|). P (rows, members)."""
    P, y, w = (torch.as_tensor(a, dtype=torch.float32) for a in (P, y, w))
    theta = torch.zeros(P.shape[1], requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.05)
    for _ in range(steps):
        loss = (w * (P @ torch.softmax(theta, 0) - y).abs()).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.softmax(theta, 0).detach().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", default=DEFAULT,
                    help="comma-separated member names (see --list)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, v in MEMBERS.items():
            ok = all(os.path.exists(os.path.join(DIR, f + ".npz")) for f in v)
            print(f"{k:<16}{'' if ok else '(missing) '}{' + '.join(v)}")
        return
    torch.manual_seed(0)
    torch.set_num_threads(4)

    t = np.load(TABLE)
    pre = ~t["post"]
    y, rec, sub = (t[k][pre] for k in ("y", "recording", "subject"))
    y = np.clip(y.astype(np.float32), 0, CAP_S)

    names = args.use.split(",")
    U, S, seen_te = [], [], None
    print(f"{'member':<16}{'seeds':>6}{'unseen':>8}{'seen':>8}{'FINAL':>8}")
    for n in names:
        u, s, idx, k = load_member(MEMBERS[n])
        assert len(u) == len(y), (n, len(u), len(y))
        assert seen_te is None or np.array_equal(seen_te, idx), n
        seen_te = idx
        u, s = np.clip(u, 0, CAP_S), np.clip(s, 0, CAP_S)
        a, b = wbmae(y, u, rec), wbmae(y[seen_te], s, rec[seen_te])
        print(f"{n:<16}{k:>6}{a:>8.1f}{b:>8.1f}{(a + b) / 2:>8.1f}")
        U.append(u)
        S.append(s)
    U, S = np.stack(U, 1), np.stack(S, 1)        # (rows, members)

    def report(label, u, s):
        a, b = wbmae(y, u, rec), wbmae(y[seen_te], s, rec[seen_te])
        print(f"{label:<22}{a:>8.1f}{b:>8.1f}{(a + b) / 2:>8.2f}")

    print(f"\n{'blend':<22}{'unseen':>8}{'seen':>8}{'FINAL':>8}")
    report("equal", U.mean(1), S.mean(1))

    # fitted weights, never scored on the rows they were fitted on
    un = np.zeros(len(y), np.float32)
    for tr, te in unseen_splits(sub, 5):
        a = fit_weights(U[tr], y[tr], metric_weights(y[tr], rec[tr]))
        un[te] = U[te] @ a
    other = np.ones(len(y), bool)
    other[seen_te] = False
    assert not np.isin(rec[other], rec[seen_te]).any()
    a_seen = fit_weights(U[other], y[other],
                         metric_weights(y[other], rec[other]))
    report("fitted (out of fold)", un, S @ a_seen)

    a_all = fit_weights(U, y, metric_weights(y, rec))
    print("\nweights fitted on all rows (information only):")
    print("  " + "  ".join(f"{n} {v:.2f}" for n, v in zip(names, a_all)))


if __name__ == "__main__":
    main()
