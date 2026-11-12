"""Turn the HMC sleep-staging PSGs into Muse-like 5-s windows with stage labels.

External corpus (declare in the method description, Rule 4):
  Haaglanden Medisch Centrum sleep staging database v1.1, PhysioNet,
  CC BY 4.0, 151 whole-night PSGs, AASM manual scoring, 256 Hz.
  https://physionet.org/content/hmc-sleep-staging/1.1/
Download into tracks/sleep_onset/data/external/hmc/ (git-ignored), then run
from the repo root:

    python Track3/prep_hmc.py

Per recording it writes data/external/hmc_npz/SNxxx.npz with
    X      (n, 2, 640) float16 microvolts at 128 Hz, channels
           [EEG F4-M1, EOG E1-M2]: the closest PSG matches to the Muse
           fronto-mastoid derivations [AF8-TP9, AF7-TP10]
    stage  (n,) 0 W, 1 N1, 2 N2, 3 N3, 4 REM (30-s epoch label, repeated
           for its six 5-s windows)
    t      (n,) window start in seconds from recording start
Already-converted recordings are skipped, so it can run while the download
is still going.
"""

import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SRC = "tracks/sleep_onset/data/external/hmc/recordings"
DST = "tracks/sleep_onset/data/external/hmc_npz"
CHANNELS = ["EEG F4-M1", "EOG E1-M2"]
STAGES = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4}
FS_OUT, WIN = 128, 640


def convert(edf):
    import mne
    from scipy.signal import resample_poly
    name = os.path.basename(edf)[:-4]
    out = os.path.join(DST, name + ".npz")
    txt = edf[:-4] + "_sleepscoring.txt"
    if os.path.exists(out) or not os.path.exists(txt):
        return name, 0
    try:
        raw = mne.io.read_raw_edf(edf, include=CHANNELS, preload=True,
                                  verbose="ERROR")
    except Exception as e:                      # partial download etc.
        return name, f"skip ({type(e).__name__})"
    fs = raw.info["sfreq"]
    sig = raw.get_data(picks=CHANNELS) * 1e6    # volts -> microvolts
    if fs != FS_OUT:
        sig = resample_poly(sig, FS_OUT, int(fs), axis=-1)
    X, stage, t, lights_off = [], [], [], 0.0
    for line in open(txt):
        if "Lights off" in line and lights_off == 0.0:
            lights_off = float(line.split(",")[2])
        m = re.search(r",\s*([\d.]+),\s*30,\s*Sleep stage (\w+)", line)
        if not m or m.group(2) not in STAGES:
            continue
        a = int(round(float(m.group(1)) * FS_OUT))
        if a + 6 * WIN > sig.shape[1]:
            break
        X.append(sig[:, a:a + 6 * WIN].reshape(2, 6, WIN).transpose(1, 0, 2))
        stage += [STAGES[m.group(2)]] * 6
        t += [float(m.group(1)) + 5 * k for k in range(6)]
    X = np.clip(np.concatenate(X), -30000, 30000).astype(np.float16)
    np.savez(out + ".tmp.npz", X=X, stage=np.array(stage, np.int8),
             t=np.array(t, np.float32), lights_off=lights_off)
    os.replace(out + ".tmp.npz", out)
    return name, len(X)


def main():
    os.makedirs(DST, exist_ok=True)
    edfs = sorted(f for f in glob.glob(os.path.join(SRC, "SN*.edf"))
                  if "sleepscoring" not in f)
    with ProcessPoolExecutor(4) as ex:
        for name, n in ex.map(convert, edfs):
            if n:
                print(name, n, flush=True)
    done = sorted(glob.glob(os.path.join(DST, "SN*.npz")))
    print(f"{len(done)} recordings converted in {DST}")
    onset_sequences(done)


def onset_sequences(files):
    """Muse-like streams: first epoch after lights-off -> first N2 (+300 s).

    Keeps nights whose latency is 60-1500 s, the range of the Muse release.
    Same keys as the Muse tables: y = seconds to first N2 clipped to
    [0, 600], onset = window start from stream start, post = after onset.
    """
    X, y, rec, onset, post = [], [], [], [], []
    for i, f in enumerate(files):
        d = np.load(f)
        t, stage = d["t"], d["stage"]
        start = 30.0 * np.ceil(float(d["lights_off"]) / 30.0)
        n2 = t[(stage == 2) & (t >= start)]
        if not len(n2) or not 60 <= n2[0] - start <= 1500:
            continue
        keep = (t >= start) & (t < n2[0] + 300)
        if not np.allclose(np.diff(t[keep]), 5.0):      # unscored gap
            continue
        end = t[keep] - start + 5.0
        X.append(d["X"][keep])
        y.append(np.clip(n2[0] - start - end, 0, 600.0))
        post.append(end > n2[0] - start + 1e-6)
        onset.append(end - 5.0)
        rec.append(np.full(keep.sum(), 100000 + i))
    out = os.path.join(os.path.dirname(DST), "hmc_onset.npz")
    np.savez(out, X=np.concatenate(X), y=np.concatenate(y),
             recording=np.concatenate(rec), onset=np.concatenate(onset),
             post=np.concatenate(post))
    print(f"{len(X)} of {len(files)} nights have a 60-1500 s lights-off to "
          f"N2 latency -> {out}")


if __name__ == "__main__":
    sys.exit(main())
