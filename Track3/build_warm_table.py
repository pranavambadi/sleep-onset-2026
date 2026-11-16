"""Event features of a stream that starts late (sealed streams lose their
opening minutes since Nov 16).

    python Track3/build_warm_table.py [--workers 12]

The event features (event_features.py) read a 30-s buffer of past signal. In
a stream whose first delivered window is window k of the recording, the
buffer holds only 1..5 windows for the first five windows, so their features
differ from those in the full-stream table. This script computes, for every
window i of every public night and j = 0..4, the features the tracker gives
when the stream started at window i - j (buffer = windows i-j .. i), exactly
as `EventTracker.update` does.

Output: tracks/sleep_onset/data/full_table_warm.npz with
  warm  (5, rows, 41) float32, NaN-filled where i - j is before the
        recording start; rows as in full_table_psg.npz
  names the 41 event column names
Used by sweep_gru.py (hc > 0 or hev=1) so that training and scoring on
head-cut nights see the same inputs as the packaged solver. Causal: each
value uses only windows i-j .. i.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from validate import wbmae  # noqa: F401,E402 (sets sys.path)
from event_features import NAMES, event_features  # noqa: E402

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
RAW = "tracks/sleep_onset/data/full_raw.npz"
OUT = "tracks/sleep_onset/data/full_table_warm.npz"
N_WARM = 5


def night(raw):
    """raw (n, 4, 640) of one night in time order -> (N_WARM + 1, n, 41);
    the last slice is the full 6-window buffer (check against the table)."""
    n = len(raw)
    out = np.full((N_WARM + 1, n, len(NAMES)), np.nan, np.float32)
    for i in range(n):
        for j in range(N_WARM + 1):
            if i - j < 0:
                break
            out[j, i] = event_features(np.concatenate(raw[i - j:i + 1], -1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t = np.load(TABLE)
    rec, names = t["recording"], [str(n) for n in t["names"]]
    raw = np.load(RAW)["X"]
    assert len(raw) == len(rec)
    cols = [names.index(n) for n in NAMES]
    recs = np.unique(rec)
    idx = [np.flatnonzero(rec == r) for r in recs]
    for q in idx:
        assert (np.diff(q) == 1).all()           # contiguous, time order
    warm = np.full((N_WARM, len(rec), len(NAMES)), np.nan, np.float32)
    worst, t0 = 0.0, time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = ex.map(night, (raw[q] for q in idx), chunksize=4)
        for k, (q, o) in enumerate(zip(idx, res)):
            warm[:, q] = o[:N_WARM]
            # full buffer (j = 5) must equal the table from window 5 on
            a, b = o[N_WARM, 5:], t["X"][q[5:]][:, cols]
            ok = np.isfinite(a) & np.isfinite(b)
            assert (np.isfinite(a) == np.isfinite(b)).all()
            worst = max(worst, float(np.abs(a[ok] - b[ok]).max()))
            if (k + 1) % 60 == 0:
                print(f"  {k + 1}/{len(idx)} nights ({time.time() - t0:.0f} s)",
                      flush=True)
    print(f"full-buffer features vs table: max |diff| {worst:.2e}")
    np.savez_compressed(OUT, warm=warm, names=np.array(NAMES))
    print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
