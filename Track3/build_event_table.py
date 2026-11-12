"""Feature table for all 540 public nights: "now" features + event features.

Run from the repo root after `python Track3/dump_raw.py`:

    python Track3/build_event_table.py

Writes tracks/sleep_onset/data/event_table.npz (git-ignored) with the same
keys as feature_table.npz plus `split` and `names`:

    X = [elapsed_s, log_elapsed, 40 physio_gbm window features,
         event features (Track3/event_features.py)]

Each recording is replayed in time order through `EventTracker`, the same
object that would run at inference, so the table is causal by construction.
`python Track3/sweep_gru.py --table tracks/sleep_onset/data/event_table.npz
--grid events` then compares feature groups.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())
sys.path.insert(2, os.path.dirname(os.path.abspath(__file__)))
from event_features import NAMES, EventTracker  # noqa: E402
from physio_gbm import feature_names, window_features  # noqa: E402

RAW = "tracks/sleep_onset/data/raw_windows.npz"
OUT = "tracks/sleep_onset/data/event_table.npz"


def one_recording(X):
    tr = EventTracker()
    return np.stack([tr.update(x) for x in X])


def main():
    t0 = time.time()
    r = np.load(RAW)
    X, rec = r["X"], r["recording"]
    now = window_features(X, 128.0)
    print(f"now features {now.shape} ({time.time() - t0:.0f} s)", flush=True)
    cuts = np.flatnonzero(np.diff(rec)) + 1
    chunks = np.split(X, cuts)
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as ex:
        ev = np.concatenate(list(ex.map(one_recording, chunks, chunksize=4)))
    elapsed = r["onset"] + 5.0
    table = np.concatenate([elapsed[:, None], np.log1p(elapsed)[:, None],
                            now, ev], 1)
    names = ["elapsed_s", "log_elapsed"] + feature_names() + list(NAMES)
    np.savez_compressed(OUT, X=table, y=r["y"], recording=rec,
                        subject=r["subject"], onset=r["onset"],
                        split=r["split"], names=np.array(names))
    print(f"wrote {OUT}: {table.shape}, NaN fraction per event feature:")
    for n, f in zip(NAMES, np.isnan(ev).mean(0)):
        print(f"  {n:<22}{f:.3f}")
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
