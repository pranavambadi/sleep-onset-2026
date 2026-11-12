"""Feature table INCLUDING the 300 s after N2 onset, read from the BIDS files.

The harness stream stops at onset, but every public recording on disk runs
300 s past it. Those post-onset windows are labelled sleep (N2 at least at
the start), so they can supervise an auxiliary "already asleep" output at
TRAINING time. Inference never sees them and nothing here uses recording
length as a feature: every row is still computed causally by replaying the
recording through the same window_features / EventTracker code.

Run from the repo root:

    python Track3/build_full_table.py

Writes tracks/sleep_onset/data/full_table.npz (git-ignored): same layout as
event_table.npz plus `post` (1 = window ends after onset) and, with --raw,
tracks/sleep_onset/data/full_raw.npz with the raw windows. Pre-onset rows
are checked against raw_windows.npz for one recording.
"""

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())
sys.path.insert(2, os.path.dirname(os.path.abspath(__file__)))
from event_features import NAMES, EventTracker  # noqa: E402
from physio_gbm import feature_names, window_features  # noqa: E402

ROOT = ("tracks/sleep_onset/data/neural_compet/Interaxon2026Muse/download/"
        "nm000287")
OUT = "tracks/sleep_onset/data/full_table.npz"
OUT_RAW = "tracks/sleep_onset/data/full_raw.npz"
ORDER = ["TP9", "AF7", "AF8", "TP10"]
WIN = 640


def one(vhdr):
    import mne
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    sig = raw.get_data(picks=ORDER) * 1e6                    # microvolts
    ev = open(vhdr.replace("_eeg.vhdr", "_events.tsv"),
              encoding="utf-8-sig").read().splitlines()[1].split("\t")
    onset = float(ev[0])
    n = sig.shape[1] // WIN
    X = sig[:, :n * WIN].reshape(4, n, WIN).transpose(1, 0, 2)
    X = X.astype(np.float32)
    tr = EventTracker()
    evf = np.stack([tr.update(x) for x in X])
    now = window_features(X, 128.0)
    end = 5.0 * np.arange(1, n + 1)
    table = np.concatenate([end[:, None], np.log1p(end)[:, None], now, evf], 1)
    sub = int(os.path.basename(vhdr).split("_")[0][4:])
    return table, np.clip(onset - end, 0, 600.0), end > onset + 1e-6, sub, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="also save raw windows")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(ROOT, "sub-*", "ses-*", "eeg",
                                          "*_eeg.vhdr")))
    print(len(files), "recordings")
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as ex:
        res = list(ex.map(one, files, chunksize=4))
    X = np.concatenate([r[0] for r in res])
    y = np.concatenate([r[1] for r in res])
    post = np.concatenate([r[2] for r in res])
    rec = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(res)])
    sub = np.concatenate([np.full(len(r[1]), r[3]) for r in res])
    names = ["elapsed_s", "log_elapsed"] + feature_names() + list(NAMES)
    np.savez_compressed(OUT, X=X, y=y, recording=rec, subject=sub,
                        onset=X[:, 0] - 5.0, post=post, names=np.array(names))
    print(f"wrote {OUT}: {X.shape}, {int((~post).sum())} pre-onset and "
          f"{int(post.sum())} post-onset windows, "
          f"{len(np.unique(sub))} sleepers")
    if args.raw:
        np.savez(OUT_RAW, X=np.concatenate([r[4] for r in res]))
        print("wrote", OUT_RAW)
    ref = "tracks/sleep_onset/data/raw_windows.npz"
    if os.path.exists(ref):                     # same signal as the harness?
        r = np.load(ref)
        n_pre = np.sort([int((~x[2]).sum()) for x in res])
        n_ref = np.sort(np.unique(r["recording"], return_counts=True)[1])
        print("pre-onset window counts match the harness stream:",
              np.array_equal(n_pre, n_ref))
        a = res[0][4][0]
        d = np.abs(r["X"] - a[None]).reshape(len(r["X"]), -1).max(1)
        print("first window of the first file found in the harness cache, "
              f"max abs difference {d.min():.2e} microvolts")


if __name__ == "__main__":
    main()
