"""Turn the Sleep-EDF Expanded cassette nights into Muse-like 5-s windows.

External corpus (declare in the method description, Rule 4):
  Sleep-EDF Expanded v1.0.0, PhysioNet, sleep-cassette subset (SC),
  Open Data Commons Attribution License v1.0 (ODC-By). 153 nights of 78
  healthy adults (25-101 years) recorded AT HOME with an ambulatory
  cassette recorder; Fpz-Cz, Pz-Oz, horizontal EOG at 100 Hz; manual
  Rechtschaffen & Kales scoring of 30-s epochs; lights-off time per night.
  Kemp et al. 2000, IEEE TBME 47:1185. https://physionet.org/content/sleep-edfx/1.0.0/
Download sleep-cassette/*.edf into tracks/sleep_onset/data/external/sleepedf/
and SC-subjects.xls saved as SC-subjects.csv (git-ignored), then run from
the repo root:

    python Track3/prep_sleepedf.py

Per night it writes data/external/sleepedf_npz/SC4ssN.npz with the keys of
prep_hmc.py:
    X      (n, 2, 640) float16 microvolts at 128 Hz, channels
           [EEG Fpz-Cz, EOG horizontal]: the frontal EEG and the horizontal
           eye channel (Muse AF8-TP9 and AF7-TP10 both carry frontal EEG
           and horizontal eye movements)
    stage  (n,) 0 W, 1 N1, 2 N2, 3 N3 (R&K 3 and 4), 4 REM
    t      (n,) window start in seconds from recording start
    lights_off  seconds from recording start
Only the night is kept: from 15 min before lights-off to 15 min after the
last sleep epoch (the cassette recordings run about 20 h).
Then data/external/sleepedf_onset.npz: streams from the first epoch after
lights-off to 300 s after the first N2 epoch, latency 60-1500 s (as
hmc_onset.npz), for validate_cnn.py --psg.
"""

import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SRC = "tracks/sleep_onset/data/external/sleepedf"
DST = "tracks/sleep_onset/data/external/sleepedf_npz"
CHANNELS = ["EEG Fpz-Cz", "EOG horizontal"]
STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2,
          "Sleep stage 3": 3, "Sleep stage 4": 3, "Sleep stage R": 4}
FS_OUT, WIN = 128, 640
MARGIN = 900.0


def lights_off_table():
    out = {}
    for r in csv.DictReader(open(os.path.join(SRC, "SC-subjects.csv"))):
        key = f"SC4{int(float(r['subject'])):02d}{int(float(r['night']))}"
        out[key] = float(r["LightsOff"]) * 86400.0      # seconds of the day
    return out


def convert(args):
    edf, lo_tod = args
    import mne
    from scipy.signal import resample_poly
    name = os.path.basename(edf)[:6]
    out = os.path.join(DST, name + ".npz")
    hyp = glob.glob(os.path.join(SRC, name + "*-Hypnogram.edf"))
    if os.path.exists(out) or not hyp or lo_tod is None:
        return name, 0
    try:
        raw = mne.io.read_raw_edf(edf, include=CHANNELS, preload=True,
                                  verbose="ERROR")
        ann = mne.read_annotations(hyp[0])
    except Exception as e:                      # partial download etc.
        return name, f"skip ({type(e).__name__})"
    md = raw.info["meas_date"]
    start_tod = md.hour * 3600 + md.minute * 60 + md.second
    lights_off = (lo_tod - start_tod) % 86400.0
    fs = raw.info["sfreq"]
    sig = raw.get_data(picks=CHANNELS) * 1e6    # volts -> microvolts
    assert fs == 100, fs
    sig = resample_poly(sig, 32, 25, axis=-1)   # 100 -> 128 Hz
    ep_t, ep_s = [], []
    for on, dur, desc in zip(ann.onset, ann.duration, ann.description):
        if desc not in STAGES:
            continue
        for k in range(int(round(dur / 30.0))):
            ep_t.append(on + 30.0 * k)
            ep_s.append(STAGES[desc])
    ep_t, ep_s = np.array(ep_t), np.array(ep_s)
    sleep = ep_t[(ep_s > 0) & (ep_t >= lights_off)]
    if not len(sleep):
        return name, "skip (no sleep after lights-off)"
    keep = (ep_t >= lights_off - MARGIN) & (ep_t <= sleep[-1] + MARGIN)
    X, stage, t = [], [], []
    for t0, s in zip(ep_t[keep], ep_s[keep]):
        a = int(round(t0 * FS_OUT))
        if a + 6 * WIN > sig.shape[1]:
            break
        X.append(sig[:, a:a + 6 * WIN].reshape(2, 6, WIN).transpose(1, 0, 2))
        stage += [int(s)] * 6
        t += [float(t0) + 5 * k for k in range(6)]
    X = np.clip(np.concatenate(X), -30000, 30000).astype(np.float16)
    np.savez(out + ".tmp.npz", X=X, stage=np.array(stage, np.int8),
             t=np.array(t, np.float32), lights_off=lights_off)
    os.replace(out + ".tmp.npz", out)
    return name, len(X)


def main():
    os.makedirs(DST, exist_ok=True)
    lo = lights_off_table()
    edfs = sorted(glob.glob(os.path.join(SRC, "SC4*-PSG.edf")))
    jobs = [(e, lo.get(os.path.basename(e)[:6])) for e in edfs]
    with ProcessPoolExecutor(8) as ex:
        for name, n in ex.map(convert, jobs):
            if n:
                print(name, n, flush=True)
    done = sorted(glob.glob(os.path.join(DST, "SC4*.npz")))
    print(f"{len(done)} nights converted in {DST}")
    onset_sequences(done)


def onset_sequences(files):
    """First epoch after lights-off -> first N2 (+300 s), as prep_hmc.py."""
    X, y, rec, onset, post, lat = [], [], [], [], [], []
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
        rec.append(np.full(keep.sum(), 200000 + i))
        lat.append(n2[0] - start)
    out = os.path.join(os.path.dirname(DST), "sleepedf_onset.npz")
    np.savez(out, X=np.concatenate(X), y=np.concatenate(y),
             recording=np.concatenate(rec), onset=np.concatenate(onset),
             post=np.concatenate(post))
    print(f"{len(X)} of {len(files)} nights have a 60-1500 s lights-off to "
          f"N2 latency (median {np.median(lat):.0f} s) -> {out}")


if __name__ == "__main__":
    sys.exit(main())
