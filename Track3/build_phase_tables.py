"""Window-phase augmentation for the feature GRU: re-cut every night 1-4 s later.

Run from the repo root (needs full_raw.npz, full_table_psg.npz and the PSG
window encoder from pretrain_psg.py):

    python Track3/build_phase_tables.py

The windows of a recording are contiguous, so cutting them 1, 2, 3 or 4 s
later gives four more versions of each night with slightly different 5-s
windows and targets. Each version is replayed through the SAME causal
feature code (window_features, EventTracker, PSG window encoder) as the
original. Writes tracks/sleep_onset/data/full_table_phase.npz: the rows of
full_table_psg.npz first (phase 0), then the shifted versions with
recording = original + 1000 * offset and a `phase` column.
TRAINING ONLY: validation and inference always use phase 0, which is what
the harness delivers. sweep_gru.py keeps shifted nights of a held-out
sleeper / recording out of training.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())
sys.path.insert(2, os.path.dirname(os.path.abspath(__file__)))
from event_features import EventTracker  # noqa: E402
from physio_gbm import CAP_S, window_features  # noqa: E402
from validate_cnn import Encoder  # noqa: E402

D = "tracks/sleep_onset/data/"
OUT = "tracks/sleep_onset/outputs"


def one(job):
    w, o, T = job                        # (n, 4, 640) windows, offset, onset
    n = len(w)
    cont = w.transpose(1, 0, 2).reshape(4, -1)
    X = cont[:, o * 128:o * 128 + (n - 1) * 640].reshape(4, n - 1, 640)
    X = np.ascontiguousarray(X.transpose(1, 0, 2))
    tr = EventTracker()
    evf = np.stack([tr.update(x) for x in X])
    end = 5.0 * np.arange(1, n) + o
    table = np.concatenate([end[:, None], np.log1p(end)[:, None],
                            window_features(X, 128.0), evf], 1)
    d = np.stack([X[:, 2] - X[:, 0], X[:, 1] - X[:, 3]], 1)
    return (table.astype(np.float32), np.clip(T - end, 0, CAP_S),
            end > T + 1e-6, d)


def main():
    t = dict(np.load(D + "full_table_psg.npz"))
    raw = np.load(D + "full_raw.npz")["X"]
    names = [str(n) for n in t["names"]]
    keep = [j for j, n in enumerate(names) if not n.startswith("psgs_")]
    n_base = keep.index(names.index("psg_pW"))       # columns before psg_p*
    rec, y, post = t["recording"], t["y"], t["post"]
    idx = np.split(np.arange(len(rec)), np.flatnonzero(np.diff(rec)) + 1)
    onsets = []
    for s in idx:                        # onset time from the training target
        pre = np.flatnonzero(~post[s] & (y[s] < CAP_S))
        onsets.append(float(np.median(y[s][pre] + 5.0 * (pre + 1))))
    enc, head = Encoder(2), nn.Linear(64, 5)
    enc.load_state_dict(torch.load(os.path.join(OUT, "psg_encoder.pt"),
                                   weights_only=True))
    head.load_state_dict(torch.load(os.path.join(OUT, "psg_encoder_head.pt"),
                                    weights_only=True))
    enc.eval()
    cols = {k: [t[k]] for k in ("y", "recording", "subject", "onset", "post")}
    Xs, phase = [t["X"][:, keep]], [np.zeros(len(y), np.int8)]
    with ProcessPoolExecutor(max(1, os.cpu_count() - 1)) as ex:
        for o in range(1, 5):
            jobs = [(raw[s], o, T) for s, T in zip(idx, onsets)]
            for s, (tab, yy, pp, d) in zip(idx, ex.map(one, jobs, chunksize=4)):
                with torch.no_grad():    # same call as pretrain_psg_seq.apply
                    x = torch.from_numpy(d)
                    lp = torch.log_softmax(
                        head(0.5 * (enc(x) + enc(x.flip(1)))), 1).numpy()
                assert tab.shape[1] == n_base
                Xs.append(np.concatenate([tab, lp], 1))
                cols["y"].append(yy)
                cols["post"].append(pp)
                cols["recording"].append(np.full(len(yy), rec[s[0]] + 1000 * o))
                cols["subject"].append(np.full(len(yy), t["subject"][s[0]]))
                cols["onset"].append(tab[:, 0] - 5.0)
                phase.append(np.full(len(yy), o, np.int8))
            print("offset", o, "done", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez_compressed(D + "full_table_phase.npz",
                        X=np.concatenate(Xs).astype(np.float32),
                        phase=np.concatenate(phase),
                        names=np.array([names[j] for j in keep]), **out)
    print("wrote", D + "full_table_phase.npz", np.concatenate(Xs).shape)


if __name__ == "__main__":
    main()
