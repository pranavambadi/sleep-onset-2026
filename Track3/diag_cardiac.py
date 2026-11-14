"""Workstream D, cardiac check: is a heartbeat visible in the Muse signal?

Run from the repo root (needs `python Track3/build_full_table.py --raw`):

    python Track3/diag_cardiac.py              # all nights
    python Track3/diag_cardiac.py --nights 60  # quick look

Diagnostic only, nothing here is used by a model. Each night is cut into
30-s segments. For three signals (TP9 - TP10, TP9, TP10) and two views of
each (ecg: envelope of the 5-25 Hz band, where an R wave would show; pulse:
the 0.7-4 Hz band, where a pulse wave or ballistic artifact would show) the
segment's autocorrelation is searched for its highest peak at lags of
0.5-1.5 s (40-120 beats/min).

A real heartbeat gives (a) a high peak and (b) nearly the same rate in
neighbouring segments. The control for (b) is the same statistic with the
segments of each night shuffled.
"""

import argparse

import numpy as np
from scipy.signal import butter, sosfiltfilt

RAW = "tracks/sleep_onset/data/full_raw.npz"
TABLE = "tracks/sleep_onset/data/full_table.npz"
FS = 128
SEG = 30 * FS
LAG0, LAG1 = int(0.5 * FS), int(1.5 * FS)


def acf_peak(x):
    """Highest local autocorrelation peak at 0.5-1.5 s: (height, beats/min)."""
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    a = np.fft.irfft(f * np.conj(f))[:LAG1 + 2]
    if a[0] <= 0:
        return np.nan, np.nan
    a = a / a[0]
    seg = a[LAG0:LAG1 + 1]
    pk = np.flatnonzero((seg > a[LAG0 - 1:LAG1]) & (seg >= a[LAG0 + 1:LAG1 + 2]))
    if not len(pk):
        return 0.0, np.nan
    k = pk[np.argmax(seg[pk])]
    return float(seg[k]), 60.0 * FS / (LAG0 + k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=0, help="0 = all")
    args = ap.parse_args()
    t = np.load(TABLE)
    rec, onset = t["recording"], t["onset"]
    raw = np.load(RAW)["X"]
    ecg = butter(4, [5, 25], "bandpass", fs=FS, output="sos")
    smooth = butter(2, 8, "lowpass", fs=FS, output="sos")
    pulse = butter(4, [0.7, 4], "bandpass", fs=FS, output="sos")
    nights = np.unique(rec)
    if args.nights:
        nights = np.random.RandomState(0).choice(nights, args.nights, False)
    sigs = ("TP9-TP10", "TP9", "TP10")
    views = ("ecg", "pulse")
    rng = np.random.RandomState(0)
    res = {(s, v): [] for s in sigs for v in views}   # per night rows
    for n in nights:
        i = np.flatnonzero(rec == n)
        i = i[np.argsort(onset[i])]
        x = np.nan_to_num(raw[i].transpose(1, 0, 2).reshape(4, -1))
        cont = {"TP9-TP10": x[0] - x[3], "TP9": x[0], "TP10": x[3]}
        for s in sigs:
            c = cont[s]
            band = {"ecg": sosfiltfilt(smooth, np.abs(sosfiltfilt(ecg, c))),
                    "pulse": sosfiltfilt(pulse, c)}
            for v in views:
                h, bpm = [], []
                for a in range(0, len(c) - SEG + 1, SEG):
                    raw_seg = c[a:a + SEG]
                    sd = raw_seg.std()
                    if not (1.0 < sd < 150.0):       # flat or artifact-ridden
                        continue
                    p, b = acf_peak(band[v][a:a + SEG])
                    h.append(p)
                    bpm.append(b)
                h, bpm = np.asarray(h), np.asarray(bpm)
                if len(h) < 4:
                    continue
                d = np.abs(np.diff(bpm))
                sh = np.abs(np.diff(bpm[rng.permutation(len(bpm))]))
                res[(s, v)].append((np.nanmedian(h), np.nanmean(h > 0.3),
                                    np.nanmean(d < 5), np.nanmean(sh < 5),
                                    np.nanmedian(bpm), np.nanstd(bpm), len(h)))
    print(f"{len(nights)} nights, 30-s segments. Columns: median peak height; "
          "share of segments with peak > 0.3; share of neighbouring segments "
          "whose rate agrees within 5 beats/min (and the same after shuffling "
          "the night's segments); nights where that share is > 0.5; median "
          "rate and its within-night sd")
    print(f"{'signal':<10}{'view':<7}{'nights':>7}{'peak':>7}{'>0.3':>7}"
          f"{'agree':>7}{'shuf':>7}{'n>0.5':>7}{'bpm':>7}{'sd':>6}")
    for (s, v), rows in res.items():
        r = np.asarray(rows)
        print(f"{s:<10}{v:<7}{len(r):>7}{np.median(r[:, 0]):>7.2f}"
              f"{np.mean(r[:, 1]):>7.2f}{np.mean(r[:, 2]):>7.2f}"
              f"{np.mean(r[:, 3]):>7.2f}{int((r[:, 2] > 0.5).sum()):>7}"
              f"{np.median(r[:, 4]):>7.1f}{np.median(r[:, 5]):>6.1f}")
    r = np.asarray(res[("TP9-TP10", "ecg")])
    hist = np.histogram(r[:, 2], bins=[0, .2, .35, .5, .65, .8, 1.01])[0]
    print("\nTP9-TP10 ecg, nights by share of agreeing neighbours "
          "(<0.2, <0.35, <0.5, <0.65, <0.8, <=1):", hist.tolist())
    good = r[:, 2] > 0.65
    print(f"nights with share > 0.65: {int(good.sum())}; their median rate "
          f"{np.median(r[good, 4]):.1f}, within-night sd "
          f"{np.median(r[good, 5]):.1f}, median peak {np.median(r[good, 0]):.2f}")


if __name__ == "__main__":
    main()
