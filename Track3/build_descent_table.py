"""Workstream D: "how far along the descent" features, from the cached table.

Run from the repo root (needs full_table_psg.npz):

    python Track3/build_descent_table.py

Adds three causal column groups to every row (each uses only the current
and earlier windows of the same recording) and writes
tracks/sleep_onset/data/full_table_descent.npz:

  ts_*  time since the last wake sign, as log1p(seconds / 30): stager says
        wake (p > 0.5 / 0.8), blink, movement or bad contact, frontal EMG
        burst, alpha-dominant window, plus time since the first sleep-like
        window, the fraction of wake windows so far and the count of
        non-wake windows. "Never yet" counts from recording start.
  rm_*  running extremes since recording start (deepest point reached).
  cs_*  critical-slowing statistics over the last 2 and 5 min of five
        series: lag-1 autocorrelation, standard deviation and slope
        (Li et al., Nat Neurosci 2025: autocorrelation rises minutes
        before the tipping point into sleep).

Thresholds are fixed constants, not fitted to any recording. Try with
    python Track3/sweep_gru.py --table tracks/sleep_onset/data/full_table_descent.npz \\
        --configs "h=128,cols=fm+post+sem+blink+psg_p+ts,aux=1.0"
"""

import numpy as np

SRC = "tracks/sleep_onset/data/full_table_psg.npz"
OUT = "tracks/sleep_onset/data/full_table_descent.npz"
LOG_HALF, LOG_08 = float(np.log(0.5)), float(np.log(0.8))
CS_SERIES = ["psg_pW", "psg_pN2", "fm_theta_alpha", "front_logpow_high",
             "fm_ap_slope"]
CS_WINS = (24, 60)                       # windows: 2 and 5 minutes


def since(flag):
    """Seconds since the last True (counting from the start if none yet)."""
    out, last = np.empty(len(flag)), -1
    for i, f in enumerate(flag):
        if f:
            last = i
        out[i] = 5.0 * (i - last)
    return np.log1p(out / 30.0)


def rolling(v, k):
    """Lag-1 autocorrelation, sd and slope per minute over the last k values."""
    n = len(v)
    ac, sd, sl = (np.full(n, np.nan) for _ in range(3))
    for i in range(7, n):
        w = v[max(0, i - k + 1):i + 1]
        w = w[np.isfinite(w)]
        if len(w) < 8:
            continue
        d = w - w.mean()
        var = (d * d).mean()
        sd[i] = np.sqrt(var)
        ac[i] = (d[1:] * d[:-1]).mean() / var if var > 1e-12 else 0.0
        t = np.arange(len(w)) - (len(w) - 1) / 2.0
        sl[i] = 12.0 * (t * d).sum() / (t * t).sum()
    return ac, sd, sl


def one(X, c):
    g = lambda name: X[:, c[name]]                      # noqa: E731
    pw, pn2 = g("psg_pW"), g("psg_pN2")
    with np.errstate(invalid="ignore"):
        wake = pw > LOG_HALF
        flags = {
            "ts_wake": wake,
            "ts_wake80": pw > LOG_08,
            "ts_blink": g("blink_count") > 0,
            "ts_move": (g("frontal_big_frac") > 0.05)
            | (g("n_valid_channels") < 4) | (g("front_log_std") > 1.3),
            "ts_emg": g("front_logpow_high") > 0.6,
            "ts_alpha": g("post_theta_alpha") < -0.2,
        }
        sleepy = pn2 > LOG_HALF
    cols = {k: since(v) for k, v in flags.items()}
    seen_sleepy = np.maximum.accumulate(sleepy)
    first = np.argmax(sleepy) if sleepy.any() else 0
    cols["ts_firstsleepy"] = np.where(
        seen_sleepy, np.log1p(5.0 * np.maximum(np.arange(len(pw)) - first, 0)
                              / 30.0), -1.0)
    n = np.arange(1, len(pw) + 1)
    cols["ts_fracwake"] = np.cumsum(wake) / n
    cols["ts_nonwake"] = np.log1p(np.cumsum(~wake) / 6.0)
    for name, src, fn in (("rm_min_pW", "psg_pW", np.fmin),
                          ("rm_max_pN2", "psg_pN2", np.fmax),
                          ("rm_max_theta_alpha", "fm_theta_alpha", np.fmax),
                          ("rm_min_emg", "front_logpow_high", np.fmin),
                          ("rm_min_apslope", "fm_ap_slope", np.fmin)):
        cols[name] = fn.accumulate(g(src))
    for s in CS_SERIES:
        for k in CS_WINS:
            ac, sd, sl = rolling(g(s), k)
            cols[f"cs_ac_{s}_{k}"], cols[f"cs_sd_{s}_{k}"] = ac, sd
            cols[f"cs_sl_{s}_{k}"] = sl
    return cols


def main():
    t = dict(np.load(SRC))
    names = [str(n) for n in t["names"]]
    c = {n: i for i, n in enumerate(names)}
    rec = t["recording"]
    new = None
    for idx in np.split(np.arange(len(rec)), np.flatnonzero(np.diff(rec)) + 1):
        cols = one(t["X"][idx], c)
        if new is None:
            new = {k: np.empty(len(rec), np.float32) for k in cols}
        for k, v in cols.items():
            new[k][idx] = v
    t["X"] = np.concatenate([t["X"]] + [v[:, None] for v in new.values()], 1)
    t["names"] = np.array(names + list(new))
    np.savez_compressed(OUT, **t)
    print("wrote", OUT, t["X"].shape, "|", len(new), "new columns")
    y, post = t["y"], t["post"]
    print("median by time to onset: 300+ s / 90-300 / 0-90 / post-onset")
    for k in ("ts_wake", "ts_blink", "ts_move", "ts_fracwake", "rm_max_pN2",
              "cs_ac_psg_pW_60", "cs_sd_psg_pW_60", "cs_sl_psg_pN2_24"):
        v = new[k]
        print(f"  {k:<20}", " ".join(
            f"{np.nanmedian(v[m]):6.2f}" for m in (
                ~post & (y >= 300), ~post & (y >= 90) & (y < 300),
                ~post & (y < 90), post)))


if __name__ == "__main__":
    main()
