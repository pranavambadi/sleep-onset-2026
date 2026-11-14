"""Causal heart-rate columns from TP9 - TP10 (workstream D, cardiac check).

Run from the repo root (see diag_cardiac.py for the evidence: about one
night in five shows a heartbeat in TP9 - TP10):

    python Track3/build_cardiac_table.py

For every window, the last 30 s of TP9 - TP10 received so far (at least 15 s)
are band-passed to 5-25 Hz, rectified and smoothed, and the highest
autocorrelation peak at 0.5-1.5 s gives a rate and a peak height. Only the
current and past windows of the night are used. Columns appended to
full_table_psg.npz -> tracks/sleep_onset/data/full_table_psg_card.npz:

    card_peak   peak height (how clear the heartbeat is)
    card_conf   its running average (time constant 60 s)
    card_bpm    rate averaged over the past with weights max(peak - 0.15, 0),
                time constant 60 s; NaN until something was detected
    card_dbpm   card_bpm minus the weighted mean rate of the night so far

Use with sweep_gru.py: cols=...+card.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from diag_cardiac import FS, acf_peak

TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
RAW = "tracks/sleep_onset/data/full_raw.npz"
A = 1.0 - np.exp(-5.0 / 60.0)        # per-window weight of a 60-s average


def main():
    t = dict(np.load(TABLE))
    raw = np.load(RAW)["X"]
    rec, onset = t["recording"], t["onset"]
    assert len(raw) == len(rec)
    d = np.nan_to_num(raw[:, 0] - raw[:, 3])
    ecg = butter(4, [5, 25], "bandpass", fs=FS, output="sos")
    smooth = butter(2, 8, "lowpass", fs=FS, output="sos")
    out = np.full((len(rec), 4), np.nan, np.float32)
    for k, n in enumerate(np.unique(rec)):
        i = np.flatnonzero(rec == n)
        i = i[np.argsort(onset[i])]
        conf = num = den = tot_n = tot_d = 0.0
        for j, row in enumerate(i):
            if j < 2:
                continue
            x = d[i[max(0, j - 5):j + 1]].reshape(-1)
            sd = x.std()
            p, b = (acf_peak(sosfiltfilt(smooth, np.abs(sosfiltfilt(ecg, x))))
                    if 1.0 < sd < 150.0 else (0.0, np.nan))
            p = 0.0 if not np.isfinite(p) else p
            w = max(p - 0.15, 0.0) if np.isfinite(b) else 0.0
            conf += A * (p - conf)
            num, den = (1 - A) * num + w * (b if w else 0.0), (1 - A) * den + w
            tot_n, tot_d = tot_n + w * (b if w else 0.0), tot_d + w
            out[row, 0], out[row, 1] = p, conf
            if den > 1e-3:
                out[row, 2] = num / den
                out[row, 3] = num / den - tot_n / tot_d
        if k % 50 == 0:
            print(f"night {k}", flush=True)
    t["X"] = np.concatenate([t["X"], out], 1)
    t["names"] = np.array(list(t["names"]) + ["card_peak", "card_conf",
                                              "card_bpm", "card_dbpm"])
    dst = TABLE.replace(".npz", "_card.npz")
    np.savez_compressed(dst, **t)
    y, post = t["y"], t["post"]
    ok = out[:, 1] > 0.3
    print(f"windows with a clear heartbeat (running peak > 0.3): {ok.mean():.2f}")
    print("mean rate change vs the night so far (beats/min), clear windows only")
    for name, m in (("600 s+", ~post & (y >= 600)),
                    ("300-600", ~post & (y >= 300) & (y < 600)),
                    ("90-300", ~post & (y >= 90) & (y < 300)),
                    ("40-90", ~post & (y >= 40) & (y < 90)),
                    ("0-40", ~post & (y < 40)), ("post-onset", post)):
        m = m & ok & np.isfinite(out[:, 3])
        print(f"  {name:<11}{out[m, 3].mean():6.2f}  ({int(m.sum())} windows)")
    print("wrote", dst)


if __name__ == "__main__":
    main()
