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

from train_final import (MEMBERS, OUT, RAW, TABLE, predict_cnn,  # noqa: E402
                         predict_gru, rows_for)
from validate import wbmae  # noqa: E402
from validate_gru import sequences  # noqa: E402
from sweep_gru import _load  # noqa: E402
from physio_gbm import CAP_S  # noqa: E402

SOLVER = "tracks/sleep_onset/solvers/nocturne.py"
ORDER = ["dist256", "dist256L2", "dist384", "cnn_hmc", "cnn_boas"]


def build(src, dst):
    os.makedirs(dst, exist_ok=True)
    ck = dict(order=ORDER,
              members={n: torch.load(os.path.join(src, n + ".pt"),
                                     weights_only=True) for n in ORDER},
              stage_enc=torch.load(OUT + "/psg_encoder.pt", weights_only=True),
              stage_head=torch.load(OUT + "/psg_encoder_head.pt",
                                    weights_only=True))
    for n in ORDER:
        d = ck["members"][n]
        assert d["kind"] == MEMBERS[n]["kind"] and len(d["seeds"]) == 3, n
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
        path = os.path.join(src, n + ".pt")
        p = (predict_gru(path, X, names, seqs) if MEMBERS[n]["kind"] == "gru"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="all", choices=["all", "fold0"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--nights", type=int, default=0,
                    help="--check on the first N held-out nights only")
    ap.add_argument("--crops", default="",
                    help="with --check: also stream each night cropped to "
                         "its last N seconds, e.g. 1200,900,600")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    suffix = "" if args.rows == "all" else "_fold0"
    src = os.path.join(OUT, "final" + suffix)
    dst = os.path.join(OUT, "Nocturne" + suffix)
    build(src, dst)
    if args.check:
        assert args.rows == "fold0", "the check needs --rows fold0"
        res = check(src, dst, args.nights, args.device)
        if args.crops:
            crop_check(*res, [int(c) for c in args.crops.split(",")])


if __name__ == "__main__":
    main()
