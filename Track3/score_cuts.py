"""Paired scores on head-cut test nights (sealed streams lose their opening
minutes since Nov 16; the length is not published).

    python Track3/score_cuts.py NAME[=file1::file2] ... [--blend a,b,c]

Each NAME is a file stem in tracks/sleep_onset/outputs/sweeps written by
sweep_gru.py (hc > 0 or hev=1) or validate_cnn.py --hev: `<stem>__cut<c>.npz`
holds the out-of-fold predictions for the same test nights streamed without
their first c seconds (elapsed time counted from the first window kept), and
`<stem>__cut0.npz` the full-stream predictions.

For every cut c the table shows, on exactly the same windows (nights with no
window left before onset drop out):
  full = the model given the whole stream, cut = the model given the cut one.
`--blend` adds equal-weight blends of the named entries.
"""

import argparse
import os

import numpy as np

from validate import wbmae  # noqa: E402 (sets sys.path)
from physio_gbm import CAP_S  # noqa: E402
from sweep_gru import EVAL_CUTS, EVAL_KEEP  # noqa: E402

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
DIR = "tracks/sleep_onset/outputs/sweeps"


def load(stems, c):
    un, sn, idx = [], [], None
    for f in stems:
        d = np.load(os.path.join(DIR, f"{f}__cut{c}.npz"))
        un.append(d["unseen"])
        sn.append(d["seen"])
        idx = d["seen_te"]
    return np.concatenate(un).mean(0), np.concatenate(sn).mean(0), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--blend", action="append", default=[])
    args = ap.parse_args()
    t = np.load(TABLE)
    pre = ~t["post"]
    y, rec = t["y"][pre], t["recording"][pre]
    y = np.clip(y.astype(np.float32), 0, CAP_S)
    n_win = {r: int((rec == r).sum()) for r in np.unique(rec)}
    length = np.array([n_win[r] for r in rec])
    pos = np.zeros(len(rec), int)                    # window index in night
    for r in np.unique(rec):
        m = rec == r
        pos[m] = np.arange(m.sum())

    members = {}
    for spec in args.names:
        name, _, files = spec.partition("=")
        members[name] = (files or name).split("::")
    rows = list(members) + [f"blend:{b}" for b in args.blend]
    print(f"{'':<34}" + "".join(f"{f'cut {c} s':>22}" for c in EVAL_CUTS))
    print(f"{'model (FINAL: full / cut)':<34}"
          + "".join(f"{'full':>12}{'cut':>10}" for _ in EVAL_CUTS))
    lines = {r: "" for r in rows}
    unlines = {r: "" for r in rows}
    for c in EVAL_CUTS:
        k = int(c // 5)
        ok = (length - k >= EVAL_KEEP) & (pos >= k)
        P = {}
        for name, stems in members.items():
            fu, fs, seen_te = load(stems, 0)
            cu, cs, _ = load(stems, c)
            P[name] = (fu, fs, cu, cs)
        for b in args.blend:
            parts = [P[n] for n in b.split(",")]
            P[f"blend:{b}"] = tuple(np.mean([p[i] for p in parts], 0)
                                    for i in range(4))
        for r in rows:
            fu, fs, cu, cs = P[r]
            mu, ms = ok, ok[seen_te]
            assert np.isfinite(cu[mu]).all() and np.isfinite(cs[ms]).all()
            ys, rs = y[seen_te], rec[seen_te]
            out = []
            for u, s in ((fu, fs), (cu, cs)):
                a = wbmae(y[mu], np.clip(u[mu], 0, CAP_S), rec[mu])
                b_ = wbmae(ys[ms], np.clip(s[ms], 0, CAP_S), rs[ms])
                out.append((a, b_, (a + b_) / 2))
            lines[r] += f"{out[0][2]:>12.2f}{out[1][2]:>10.2f}"
            unlines[r] += (f"{out[0][0]:>6.1f}/{out[0][1]:<5.1f}"
                           f"{out[1][0]:>5.1f}/{out[1][1]:<5.1f}")
    for r in rows:
        print(f"{r[:33]:<34}{lines[r]}")
    print("\nunseen/seen (full, then cut)")
    for r in rows:
        print(f"{r[:33]:<34}{unlines[r]}")
    nights = [int(sum(n - int(c // 5) >= EVAL_KEEP for n in n_win.values()))
              for c in EVAL_CUTS]
    print(f"\nnights scored per cut: {nights} of {len(n_win)}")


if __name__ == "__main__":
    main()
