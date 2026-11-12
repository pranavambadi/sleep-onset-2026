"""Cache every public Muse window as raw microvolts, for feature/model R&D.

Run once from the repo root (needs `benchopt prepare` to have been run):

    python Track3/dump_raw.py

Writes tracks/sleep_onset/data/raw_windows.npz (git-ignored, ~0.7 GB; CC
BY-NC-SA data: never commit or share it) with

    X          (N, 4, 640) float32, TP9 AF7 AF8 TP10, raw microvolts
    y          (N,) target seconds, clipped to [0, 600]
    recording  (N,) recording id, unique across splits
    subject    (N,) sleeper id
    onset      (N,) window start in seconds (window ends at onset + 5)
    split      (N,) 0 = harness train, 1 = harness validation, 2 = public test

Rows are sorted by recording, then time. The harness "train" split is what
`benchopt run` hands to Solver.fit; validation and test nights are extra
labelled public data.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from benchmark_utils.data import subject_ids, to_numpy  # noqa: E402
from benchmark_utils.nb_task import load_task  # noqa: E402

OUT = "tracks/sleep_onset/data/raw_windows.npz"
DATA_DIR = os.environ.get("BENCHOPT_DATA_HOME",
                          "tracks/sleep_onset/data") + "/neural_compet"


def main():
    from torch.utils.data import DataLoader
    loaders, meta = load_task("eeg", "_sleep_onset_stream", data_dir=DATA_DIR,
                              batch_size=64, seed=42,
                              target_transform=lambda y: y.reshape(()))
    print("meta:", {k: meta[k] for k in ("sfreq", "ch_names", "n_times")})
    parts, offset = [], 0
    for code, split in enumerate(("train", "val", "test")):
        ds = loaders[split].dataset
        X, y, rec, sub, onset = [], [], [], [], []
        for i, (xb, yb, info) in enumerate(DataLoader(ds, batch_size=256,
                                                      shuffle=False)):
            X.append(to_numpy(xb).astype(np.float32))
            y.append(to_numpy(yb).reshape(-1))
            rec.append(np.asarray(to_numpy(info["record_id"])).reshape(-1))
            onset.append(np.asarray(to_numpy(info["onset"]), float).reshape(-1))
            sub.append(np.asarray(subject_ids(info, len(xb))).reshape(-1))
            if i % 50 == 0:
                print(f"[{split}] batch {i}", flush=True)
        X, y, rec, sub, onset = map(np.concatenate, (X, y, rec, sub, onset))
        _, keep = np.unique(np.stack([rec, onset], 1), axis=0,
                            return_index=True)
        o = keep[np.lexsort((onset[keep], rec[keep]))]
        print(f"[{split}] {len(o)} windows, {len(np.unique(rec))} recordings, "
              f"{len(np.unique(sub))} sleepers")
        parts.append((X[o], np.clip(y[o], 0, 600.0), rec[o] + offset, sub[o],
                      onset[o], np.full(len(o), code, np.int8)))
        offset += int(rec.max()) + 1
    names = ("X", "y", "recording", "subject", "onset", "split")
    np.savez(OUT, **{n: np.concatenate([p[k] for p in parts])
                     for k, n in enumerate(names)})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
