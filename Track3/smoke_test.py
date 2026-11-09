"""End-to-end check on synthetic 'falling asleep' recordings (no download).

Run from the root of the competition repo:

    python path/to/smoke_test.py

It fakes Muse-like nights (4 ch, 128 Hz, raw microvolts) where, as onset
approaches, posterior alpha fades, theta rises, blinks and frontal muscle
activity drop off, and spindles appear in the last ~40 s, with per-sleeper
amplitude differences, noise and occasional channel dropout. It then:

1. builds the training table exactly as ``Solver.fit`` does,
2. trains the model with the metric-matched weights,
3. scores held-out sleepers through the OFFICIAL streaming evaluator
   (``benchmark_utils.streaming.predict_streams``) and metric,
4. checks the trained model survives the save -> load round trip.

The synthetic physiology is a cartoon, so the absolute scores mean nothing;
the point is that every piece of the pipeline runs and that the model beats
the constant baseline when there is real signal to find.
"""

import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

# Run from the repo root. The model's single source of truth is the solver
# benchopt uses: tracks/sleep_onset/solvers/physio_gbm.py
sys.path.insert(0, os.path.join(os.getcwd(), "tracks", "sleep_onset", "solvers"))
sys.path.insert(1, os.getcwd())  # competition repo root: benchmark_utils
from physio_gbm import (BIN_EDGES, BIN_WEIGHTS, MUSE_CHANNELS,  # noqa: E402
                        SleepOnsetModel, Solver, build_training_table,
                        make_estimator, metric_weights)

from benchmark_utils.data import make_loader  # noqa: E402
from benchmark_utils.metrics import binned_mae, group_scores  # noqa: E402
from benchmark_utils.streaming import predict_streams  # noqa: E402

FS, WIN = 128, 640


def synth_recording(rng, gain, latency_s):
    """Windows from recording start up to first N2, with targets."""
    n = int(latency_s // 5)
    t = np.arange(WIN) / FS
    X = np.empty((n, 4, WIN), np.float32)
    y = np.empty(n, np.float32)
    dead = rng.integers(0, 4) if rng.random() < 0.3 else None
    for i in range(n):
        tau = latency_s - (i + 1) * 5.0               # seconds to onset
        awake = 1 / (1 + np.exp(-(tau - 150) / 60))   # 1 awake -> 0 asleep
        sig = rng.standard_normal((4, WIN)) * 6 * gain      # broadband
        sig += np.cumsum(rng.standard_normal((4, WIN)), -1) * 0.4  # drift
        a_ph, th_ph = rng.uniform(0, 2 * np.pi, 2)
        alpha = 15 * gain * awake * np.sin(2 * np.pi * 10 * t + a_ph)
        theta = 12 * gain * (1 - awake) * np.sin(2 * np.pi * 6 * t + th_ph)
        sig[[0, 3]] += alpha + theta                  # TP9, TP10
        sig[[1, 2]] += 0.4 * (alpha + theta)
        sig[[1, 2]] += rng.standard_normal((2, WIN)) * 8 * gain * awake  # EMG
        if rng.random() < 0.5 * awake:                # blink on forehead
            c = rng.integers(40, WIN - 40)
            sig[[1, 2], c - 20:c + 20] += 150 * np.hanning(40)
        if tau < 40 and rng.random() < 0.5:           # spindle
            c = rng.integers(64, WIN - 64)
            sp = 20 * gain * np.hanning(128) * np.sin(2 * np.pi * 13 * t[:128])
            sig[[0, 3], c - 64:c + 64] += sp
        if dead is not None and i > n // 2:
            sig[dead] = 0.0                           # channel drops out
        X[i] = sig
        y[i] = min(tau, 600.0)
    return X, y


def synth_cohort(rng, n_sleepers, nights):
    out = []
    for s in range(n_sleepers):
        gain = rng.lognormal(0, 0.3)                  # inter-person amplitude
        for _ in range(nights):
            out.append((s, *synth_recording(rng, gain, rng.uniform(150, 1500))))
    return out


def to_loader(cohort, rec_offset=0, shuffle=False):
    X = np.concatenate([c[1] for c in cohort])
    y = np.concatenate([c[2] for c in cohort])
    rec = np.concatenate([np.full(len(c[2]), i + rec_offset)
                          for i, c in enumerate(cohort)])
    onset = np.concatenate([np.arange(len(c[2])) * 5 for c in cohort])
    return make_loader(X, y, batch_size=64, shuffle=shuffle,
                       record_id=rec, onset=onset)


def score(model, loader):
    y_true, y_pred, info = predict_streams(model, loader)
    per_rec = group_scores(
        lambda a, b: binned_mae(a, b, BIN_EDGES, BIN_WEIGHTS),
        y_true.reshape(-1), y_pred.reshape(-1), info["stream_id"])
    return float(per_rec.mean())


def main():
    rng = np.random.default_rng(0)
    train = synth_cohort(rng, n_sleepers=30, nights=2)
    test = synth_cohort(rng, n_sleepers=10, nights=1)   # unseen sleepers
    # The real train loader is shuffled; fit must still recover time order.
    train_loader = to_loader(train, shuffle=True)
    test_loader = to_loader(test, rec_offset=10_000)

    table = build_training_table(train_loader, FS, MUSE_CHANNELS)
    est = make_estimator(max_iter=200, learning_rate=0.1)
    est.fit(table["X"], table["y"],
            sample_weight=metric_weights(table["y"], table["recording"]))
    model = SleepOnsetModel(est, FS, MUSE_CHANNELS)

    const = score(SleepOnsetModel(None, FS, MUSE_CHANNELS), test_loader)
    trained = score(model, test_loader)
    print(f"\nconstant 35 s : W-bMAE {const:6.1f} s")
    print(f"trained model : W-bMAE {trained:6.1f} s")

    # Save -> load round trip, the way Codabench will load the ZIP
    with tempfile.TemporaryDirectory() as d:
        joblib.dump(est, Path(d) / "weights.joblib")
        solver = Solver.__new__(Solver)
        reloaded = solver.load_model(dict(submission_dir=Path(d), sfreq=FS,
                                          ch_names=list(MUSE_CHANNELS)))
        again = score(reloaded, test_loader)
        size_kb = (Path(d) / "weights.joblib").stat().st_size / 1024
    print(f"reloaded model: W-bMAE {again:6.1f} s  (weights {size_kb:.0f} KB)")
    assert abs(again - trained) < 1e-6, "save/load changed predictions"
    assert trained < const, "model failed to beat the constant baseline"
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
