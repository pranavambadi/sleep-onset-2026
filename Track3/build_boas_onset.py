"""BOAS headband nights as extra TRAINING streams for the head-cut CNN.

    python Track3/build_boas_onset.py     # after prep_boas.py

BOAS files start during lab setup, so they are not onset streams from a
recording start (prep_boas.py). Since Nov 16 the sealed streams do not begin
at the recording start either, and the head-cut members are trained on
streams that start anywhere. Each BOAS night therefore gives one stream that
ends 300 s after its first N2 epoch (expert hypnogram) and begins L seconds
before it, where L is drawn (fixed seed) from the onset times of the public
Muse nights, so the stream lengths match the Muse release. A night whose
scored signal before the first N2 is shorter than L, or has an unscored gap,
starts after the gap; nights with less than 60 s are skipped.

Writes tracks/sleep_onset/data/external/boas_onset.npz with the keys of
hmc_onset.npz (prep_hmc.py): X (windows, 2, 640) = [AF7-TP9, AF8-TP9]-like
headband derivations in microvolts, y = seconds to the first N2 clipped to
[0, 600], onset = window start from the stream start, post = after onset.
Use: validate_cnn.py --psg <file> --ref left (training rows only).
BOAS is an external corpus (CC0): declare it.
"""

import glob
import os

import numpy as np

SRC = "tracks/sleep_onset/data/external/boas_npz"
OUT = "tracks/sleep_onset/data/external/boas_onset.npz"
TABLE = "tracks/sleep_onset/data/full_table.npz"


def muse_onsets():
    t = np.load(TABLE)
    rec, pre = t["recording"], ~t["post"]
    return np.array([5.0 * np.sum(pre & (rec == r)) for r in np.unique(rec)])


def main():
    lengths = muse_onsets()
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(SRC, "sub-*.npz")))
    X, y, rec, onset, post, used = [], [], [], [], [], []
    for i, f in enumerate(files):
        L = float(rng.choice(lengths))           # drawn for every file
        d = np.load(f)
        t, stage = d["t"].astype(np.float64), d["stage"]
        n2 = t[stage == 2]
        if not len(n2):
            continue
        n2 = float(n2[0])
        keep = np.flatnonzero((t >= n2 - L - 1e-3) & (t < n2 + 300 - 1e-3))
        gaps = np.flatnonzero(~np.isclose(np.diff(t[keep]), 5.0))
        if len(gaps):                            # start after the last gap
            if t[keep[gaps[-1] + 1]] > n2:       # gap after onset: skip
                continue
            keep = keep[gaps[-1] + 1:]
        start = t[keep[0]]
        if n2 - start < 60:
            continue
        end = t[keep] - start + 5.0
        X.append(d["X"][keep])
        y.append(np.clip(n2 - start - end, 0, 600.0))
        post.append(end > n2 - start + 1e-6)
        onset.append(end - 5.0)
        rec.append(np.full(len(keep), 200000 + i))
        used.append(n2 - start)
    np.savez(OUT, X=np.concatenate(X), y=np.concatenate(y),
             recording=np.concatenate(rec), onset=np.concatenate(onset),
             post=np.concatenate(post))
    used = np.array(used)
    print(f"{len(X)} of {len(files)} BOAS nights -> {OUT}: stream length "
          f"before onset median {np.median(used):.0f} s (Muse "
          f"{np.median(lengths):.0f} s), range {used.min():.0f}-"
          f"{used.max():.0f} s, {sum(len(v) for v in y)} windows")


if __name__ == "__main__":
    main()
