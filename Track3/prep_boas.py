"""Turn the BOAS headband recordings into Muse-like 5-s windows with stage labels.

External corpus (declare in the method description, Rule 4):
  Bitbrain Open Access Sleep (BOAS), OpenNeuro ds005555 / NEMAR on005555,
  CC0, 128 nights from 108 adults, a dry-forehead EEG headband recorded
  together with clinical PSG; stages = majority vote of 3 expert scorers on
  the PSG (AASM, 30-s epochs).
Download the *_acq-headband_eeg.edf and *_acq-psg_events.tsv files into
tracks/sleep_onset/data/external/boas/ (git-ignored), e.g. from
https://s3.amazonaws.com/openneuro.org/ds005555/sub-<N>/eeg/<file>, then run
from the repo root:

    python Track3/prep_boas.py

Per night it writes data/external/boas_npz/sub-N.npz with
    X      (n, 2, 640) float16 microvolts at 128 Hz, channels [HB_1, HB_2]:
           forehead electrodes near AF7 / AF8 referenced to the left mastoid,
           i.e. the Muse derivations [AF7-TP9, AF8-TP9]
    stage  (n,) 0 W, 1 N1, 2 N2, 3 N3, 4 REM (epoch label repeated for its
           six 5-s windows; unscored epochs are dropped)
    t      (n,) window start in seconds from file start
Same keys as prep_hmc.py, so pretrain_psg.py --src works on either.
The files start during lab setup (median 29 min before the first N2), so
they are used for stage pretraining, not as onset streams.
"""

import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SRC = "tracks/sleep_onset/data/external/boas"
DST = "tracks/sleep_onset/data/external/boas_npz"
CHANNELS = ["HB_1", "HB_2"]
FS_OUT, WIN = 128, 640


def convert(edf):
    import mne
    from scipy.signal import resample_poly
    name = os.path.basename(edf).split("_")[0]
    out = os.path.join(DST, name + ".npz")
    tsv = edf.replace("acq-headband_eeg.edf", "acq-psg_events.tsv")
    if os.path.exists(out) or not os.path.exists(tsv):
        return name, 0
    raw = mne.io.read_raw_edf(edf, include=CHANNELS, preload=True,
                              verbose="ERROR")
    fs = raw.info["sfreq"]
    sig = raw.get_data(picks=CHANNELS) * 1e6            # volts -> microvolts
    if fs != FS_OUT:
        sig = resample_poly(sig, FS_OUT, int(fs), axis=-1)
    X, stage, t = [], [], []
    for row in csv.DictReader(open(tsv), delimiter="\t"):
        s, on = int(float(row["stage_hum"])), float(row["onset"])
        a = int(round(on * FS_OUT))
        if s not in (0, 1, 2, 3, 4) or a + 6 * WIN > sig.shape[1]:
            continue
        X.append(sig[:, a:a + 6 * WIN].reshape(2, 6, WIN).transpose(1, 0, 2))
        stage += [s] * 6
        t += [on + 5 * k for k in range(6)]
    X = np.clip(np.concatenate(X), -30000, 30000).astype(np.float16)
    np.savez(out + ".tmp.npz", X=X, stage=np.array(stage, np.int8),
             t=np.array(t, np.float32), lights_off=0.0)
    os.replace(out + ".tmp.npz", out)
    return name, len(X)


def main():
    os.makedirs(DST, exist_ok=True)
    edfs = sorted(glob.glob(os.path.join(SRC, "*_acq-headband_eeg.edf")))
    with ProcessPoolExecutor(3) as ex:
        for name, n in ex.map(convert, edfs):
            if n:
                print(name, n, flush=True)
    done = glob.glob(os.path.join(DST, "sub-*.npz"))
    print(f"{len(done)} recordings converted in {DST}")


if __name__ == "__main__":
    sys.exit(main())
