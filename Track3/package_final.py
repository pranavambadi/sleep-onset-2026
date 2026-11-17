"""Gather the final-fit members into one submission folder (and check it).

Run from the repo root, after `python Track3/train_final.py`:

    python Track3/package_final.py --rows fold0 --check   # the test, below
    python Track3/package_final.py                        # the candidate

Writes tracks/sleep_onset/outputs/Nocturne/ (or Nocturne_fold0/):

    submission.py   copy of tracks/sleep_onset/solvers/nocturne.py
    weights.pt      the five members from outputs/final/ (or final_fold0/),
                    the HMC stage encoder and its head; tensors and config
                    values only

Upload = a ZIP of those two files at the ZIP root. Nothing is uploaded here.

--check (use with --rows fold0, whose weights never saw the held-out nights)
streams the held-out nights of unseen fold 1 through the packaged solver
exactly as the evaluator does: a deep copy per night, reset_state(), then one
raw window per predict() call. It compares the result with the table-based
predictions of train_final.py (same weights, features read from the cached
table) and reports the score and the time per window.
"""

import argparse
import copy
import importlib.util
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from train_final import (MEMBERS, OUT, RAW, TABLE, VARIANTS,  # noqa: E402
                         predict_cnn, predict_gru, rows_for)
from validate import wbmae  # noqa: E402
from validate_gru import sequences  # noqa: E402
from sweep_gru import _load  # noqa: E402
from physio_gbm import CAP_S  # noqa: E402

SOLVER = "tracks/sleep_onset/solvers/nocturne.py"
FIVE = ["dist256", "dist256L2", "dist384", "cnn_hmc", "cnn_boas"]
NSP = ["dist256n", "dist256L2n", "dist384n"]
# Packages (--pack): label in weights.pt -> (train_final variant, member).
# "": sealed-2 (Nocturne), full-night training. "hc": the five members
# trained on head-cut nights. "hc7": those five plus the two full-night CNNs
# (best on head-cut test nights in cross-validation, Nov 16).
PACKS = {
    "": {n: ("", n) for n in FIVE},
    "hc": {n: ("hc", n) for n in FIVE},
    "hc7": {**{n: ("hc", n) for n in FIVE},
            "cnn_hmc_full": ("", "cnn_hmc"), "cnn_boas_full": ("", "cnn_boas")},
    # hc7 plus the three GRUs trained with the next-30-s prediction loss
    # (Nov 17; cross-validation 36.60 / 34.02 / 33.80 at cuts of 120 / 300 /
    # 600 s against 36.73 / 34.03 / 33.94 for hc7)
    "hc10": {**{n: ("hc", n) for n in FIVE + NSP},
             "cnn_hmc_full": ("", "cnn_hmc"), "cnn_boas_full": ("", "cnn_boas")},
    # hc10 with the six feature GRUs in their 2-min stream-contrast versions
    # (cm=2; Nov 17)
    "hc10c": {**{n + "c": ("hc", n + "c") for n in FIVE[:3] + NSP},
              "cnn_hmc": ("hc", "cnn_hmc"), "cnn_boas": ("hc", "cnn_boas"),
              "cnn_hmc_full": ("", "cnn_hmc"),
              "cnn_boas_full": ("", "cnn_boas")},
    # hc10c with the three plain GRUs also given the covariance block
    # (Nov 17; cross-validation 36.27 / 33.52 / 33.29 at cuts of 120 / 300 /
    # 600 s against 36.60 / 34.02 / 33.80 for hc10)
    "hc10cv": {**{n + "v": ("hc", n + "v") for n in FIVE[:3]},
               **{n + "c": ("hc", n + "c") for n in NSP},
               "cnn_hmc": ("hc", "cnn_hmc"), "cnn_boas": ("hc", "cnn_boas"),
               "cnn_hmc_full": ("", "cnn_hmc"),
               "cnn_boas_full": ("", "cnn_boas")},
}
ORDER, SRC = list(FIVE), {}


def set_pack(pack, suffix):
    global ORDER
    ORDER = list(PACKS[pack])
    for label, (variant, member) in PACKS[pack].items():
        SRC[label] = (os.path.join(OUT, VARIANTS[variant]["out"] + suffix,
                                   member + ".pt"), MEMBERS[member]["kind"])


def build(src, dst):
    os.makedirs(dst, exist_ok=True)
    ck = dict(order=ORDER,
              members={n: torch.load(SRC[n][0], weights_only=True)
                       for n in ORDER},
              stage_enc=torch.load(OUT + "/psg_encoder.pt", weights_only=True),
              stage_head=torch.load(OUT + "/psg_encoder_head.pt",
                                    weights_only=True))
    for n in ORDER:
        d = ck["members"][n]
        assert d["kind"] == SRC[n][1] and len(d["seeds"]) == 3, n
    if any(str(c).startswith("cv") for n in ORDER
           for c in ck["members"][n].get("cols", [])):
        # covariance members: the fixed whitening matrices of
        # build_cov_table.py, which the solver needs for the `cv` block
        ck["cov_W"] = torch.from_numpy(
            np.load("tracks/sleep_onset/data/cov_ref.npz")["W"])
    torch.save(ck, os.path.join(dst, "weights.pt"))
    shutil.copyfile(SOLVER, os.path.join(dst, "submission.py"))
    nights = sorted({ck["members"][n]["n_nights"] for n in ORDER})
    mb = os.path.getsize(os.path.join(dst, "weights.pt")) / 1e6
    print(f"wrote {dst}: submission.py + weights.pt ({mb:.1f} MB), members "
          f"trained on {nights} nights")


def load_solver(dst):
    spec = importlib.util.spec_from_file_location(
        "submission", os.path.join(dst, "submission.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Solver().load_model(dict(
        submission_dir=Path(dst), sfreq=128.0,
        ch_names=["TP9", "AF7", "AF8", "TP10"], device="cpu"))


def check(src, dst, nights, device):
    X, y, rec, sub, onset, names, post = _load(TABLE)
    _, te = rows_for("fold0", sub, rec)
    te = te[~post[te]]
    seqs = sequences(te, rec, onset)
    if nights:
        seqs = seqs[:nights]
    rows = np.concatenate(seqs)
    raw4 = np.load(RAW)["X"]
    ref = []
    for n in ORDER:                      # table-based, as train_final --check
        path, kind = SRC[n]
        p = (predict_gru(path, X, names, seqs) if kind == "gru"
             else predict_cnn(path, X, raw4, seqs, device))
        ref.append(p.mean(0))
    ref = np.clip(np.mean(ref, 0), 0, CAP_S)

    model = load_solver(dst)
    out = np.zeros(len(y), np.float32)
    t0 = time.time()
    for s in seqs:                       # as the evaluator: one night, in order
        m = copy.deepcopy(model)
        m.reset_state()
        for i in s:
            out[i] = m.predict(torch.from_numpy(raw4[i][None]))[0]
    dt = time.time() - t0
    assert np.isfinite(out[rows]).all()
    assert (out[rows] >= 0).all() and (out[rows] <= CAP_S).all()
    d = np.abs(out[rows] - ref[rows])
    yt = np.clip(y[rows], 0, CAP_S)
    print(f"{len(seqs)} held-out nights, {len(rows)} windows")
    print(f"streamed solver  W-bMAE {wbmae(yt, out[rows], rec[rows]):.2f}")
    print(f"table reference  W-bMAE {wbmae(yt, ref[rows], rec[rows]):.2f}")
    print(f"difference: max {d.max():.3f} s, mean {d.mean():.4f} s, "
          f"windows differing by more than 0.5 s: {int((d > 0.5).sum())}")
    print(f"time: {1000 * dt / len(rows):.1f} ms per window "
          f"({torch.get_num_threads()} torch threads)")
    return model, seqs, raw4, out, y, rec


def crop_check(model, seqs, raw4, full, y, rec, crops):
    """What if a sealed stream does not start at the recording start?

    Streams only the last `crop` seconds before onset of each held-out night
    (the model then counts elapsed time from the cropped start) and scores
    those windows, next to the full-stream predictions for the same windows.
    """
    yt = np.clip(y, 0, CAP_S)
    print("\nstreams cropped to their last N seconds before onset "
          "(same windows scored both ways)")
    print(f"{'crop':>6}{'nights cut':>12}{'full stream':>13}{'cropped':>9}")
    for crop in crops:
        k = int(crop // 5)
        out = np.zeros(len(y), np.float32)
        rows, cut = [], 0
        for s in seqs:
            cut += len(s) > k
            s = s[-k:]
            rows.append(s)
            m = copy.deepcopy(model)
            m.reset_state()
            for i in s:
                out[i] = m.predict(torch.from_numpy(raw4[i][None]))[0]
        rows = np.concatenate(rows)
        print(f"{crop:>6}{cut:>12}"
              f"{wbmae(yt[rows], full[rows], rec[rows]):>13.2f}"
              f"{wbmae(yt[rows], out[rows], rec[rows]):>9.2f}")


def head_check(model, seqs, raw4, full, y, rec, heads):
    """Sealed streams without their opening minutes (organizers, Nov 16).

    Each held-out night is streamed from `head` seconds after the recording
    start (the model then counts elapsed time from that point). Nights with
    no window left before onset drop out. All remaining windows are scored,
    next to the full-stream predictions for the same windows.
    """
    yt = np.clip(y, 0, CAP_S)
    print("\nstreams without their first N seconds (same windows scored "
          "both ways)")
    print(f"{'head':>6}{'nights cut':>12}{'full stream':>13}{'cut':>9}")
    for head in heads:
        k = int(head // 5)
        out = np.zeros(len(y), np.float32)
        rows, cut = [], 0
        for s in seqs:
            if len(s) <= k:              # nothing left before onset
                continue
            s = s[k:]
            cut += 1
            rows.append(s)
            m = copy.deepcopy(model)
            m.reset_state()
            for i in s:
                out[i] = m.predict(torch.from_numpy(raw4[i][None]))[0]
        rows = np.concatenate(rows)
        print(f"{head:>6}{cut:>12}"
              f"{wbmae(yt[rows], full[rows], rec[rows]):>13.2f}"
              f"{wbmae(yt[rows], out[rows], rec[rows]):>9.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="all", choices=["all", "fold0"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--nights", type=int, default=0,
                    help="--check on the first N held-out nights only")
    ap.add_argument("--crops", default="",
                    help="with --check: also stream each night cropped to "
                         "its last N seconds, e.g. 1200,900,600")
    ap.add_argument("--heads", default="",
                    help="with --check: also stream each night without its "
                         "first N seconds, e.g. 60,120,180,300")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pack", default="", choices=sorted(PACKS),
                    help="which members go in (see PACKS)")
    args = ap.parse_args()
    suffix = "" if args.rows == "all" else "_fold0"
    set_pack(args.pack, suffix)
    src = None
    dst = os.path.join(OUT, "Nocturne" + (
        "_" + args.pack if args.pack else "") + suffix)
    build(src, dst)
    if args.check:
        assert args.rows == "fold0", "the check needs --rows fold0"
        res = check(src, dst, args.nights, args.device)
        if args.crops:
            crop_check(*res, [int(c) for c in args.crops.split(",")])
        if args.heads:
            head_check(*res, [int(c) for c in args.heads.split(",")])


if __name__ == "__main__":
    main()
