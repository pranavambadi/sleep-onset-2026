"""Riemannian tangent-space features of the 4-channel covariance per band.

    python Track3/build_cov_table.py      # -> full_table_psg_cov.npz

Idea from the Nov 17 alternative-methods review (ALT_ML_design.md). For each
5-s window (one window, no state, so a late-starting stream gets exactly the
same values) and each band, the real part of the 4 x 4 cross-spectral matrix
of [TP9, AF7, AF8, TP10] (Hann window, de-meaned) is shrunk towards a scaled
identity, whitened with a FIXED reference (the log-Euclidean mean of that
band over the public windows; label-free, no per-recording statistic) and
mapped to the tangent space with the matrix logarithm (upper triangle, off
diagonals x sqrt 2): 10 numbers per band, 7 bands -> 70 columns `cv###`,
appended to full_table_psg.npz. Use with sweep_gru.py `cols=...+cv`.

Two more blocks (ALT_SIGNAL_design.md): `cs###`, the same map of the
trace-normalised matrices (shape only, no power; 70); `ic###`, imaginary
coherency Im(S_ij) / sqrt(S_ii S_jj) of the 6 channel pairs in the 1-4, 4-8
and 8-12 Hz bands (lagged coupling, blind to zero-lag volume conduction and
the common reference; 18). A power-free member: sweep_gru.py `cols=!cs+ic`.
"""

import numpy as np

RAW = "tracks/sleep_onset/data/full_raw.npz"
SRC = "tracks/sleep_onset/data/full_table_psg.npz"
OUT = "tracks/sleep_onset/data/full_table_psg_cov.npz"
REF = "tracks/sleep_onset/data/cov_ref.npz"   # whitening matrices (solver)
BANDS = [(0.5, 2), (2, 4), (4, 8), (8, 12), (12, 16), (16, 30), (30, 45)]
FS, N = 128.0, 640
IU = np.triu_indices(4)
COEF = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))


def spd_fun(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(np.clip(w, 1e-12, None))[..., None, :]) @ np.swapaxes(V, -1, -2)


IC_BANDS = [(1, 4), (4, 8), (8, 12)]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def icoh(X):
    """(n, 4, 640) -> (n, 18) imaginary coherency per band and pair."""
    X = np.nan_to_num(X.astype(np.float64))
    X = X - X.mean(-1, keepdims=True)
    F = np.fft.rfft(X * np.hanning(N), axis=-1)
    fr = np.fft.rfftfreq(N, 1 / FS)
    out = []
    for lo, hi in IC_BANDS:
        Fb = F[..., (fr >= lo) & (fr < hi)]
        S = np.einsum("nik,njk->nij", Fb, np.conj(Fb))
        d = np.real(np.einsum("nii->ni", S))
        for i, j in PAIRS:
            den = np.sqrt(d[:, i] * d[:, j])
            out.append(np.where(den > 1e-9, np.imag(S[:, i, j])
                                / np.maximum(den, 1e-9), 0.0))
    return np.stack(out, 1)


def covs(X):
    """(n, 4, 640) -> (n, bands, 4, 4) shrunk cross-spectral matrices."""
    X = np.nan_to_num(X.astype(np.float64))
    X = X - X.mean(-1, keepdims=True)
    F = np.fft.rfft(X * np.hanning(N), axis=-1)
    fr = np.fft.rfftfreq(N, 1 / FS)
    out = np.zeros((len(X), len(BANDS), 4, 4))
    for b, (lo, hi) in enumerate(BANDS):
        k = (fr >= lo) & (fr < hi)
        Fb = F[..., k]
        C = np.real(np.einsum("nik,njk->nij", Fb, np.conj(Fb))) / k.sum()
        tr = np.trace(C, axis1=-2, axis2=-1)[:, None, None]
        out[:, b] = 0.95 * C + 0.05 * tr / 4 * np.eye(4) + 1e-6 * np.eye(4)
    return out


def main():
    raw = np.load(RAW)["X"]
    C = np.concatenate([covs(raw[a:a + 8192]) for a in range(0, len(raw), 8192)])
    refs = []

    def tangent(C):
        out = np.zeros((len(C), len(BANDS) * 10), np.float32)
        for b in range(len(BANDS)):
            L = spd_fun(C[:, b], np.log)
            ref = spd_fun(L.mean(0), np.exp)             # log-Euclidean mean
            W = spd_fun(ref, lambda w: w ** -0.5)
            refs.append(W)
            T = spd_fun(W @ C[:, b] @ W, np.log)
            out[:, b * 10:(b + 1) * 10] = T[:, IU[0], IU[1]] * COEF
        return out
    feats = tangent(C)
    np.savez(REF, W=np.stack(refs), bands=np.array(BANDS))
    tr = np.trace(C, axis1=-2, axis2=-1)[..., None, None]
    shape = tangent(4.0 * C / tr)
    ic = np.concatenate([icoh(raw[a:a + 8192])
                         for a in range(0, len(raw), 8192)]).astype(np.float32)
    t = dict(np.load(SRC))
    assert len(feats) == len(t["y"])
    t["X"] = np.concatenate([t["X"], feats, shape, ic], 1)
    t["names"] = np.concatenate([t["names"], np.array(
        [f"cv{i:03d}" for i in range(feats.shape[1])]
        + [f"cs{i:03d}" for i in range(shape.shape[1])]
        + [f"ic{i:03d}" for i in range(ic.shape[1])])])
    np.savez(OUT, **t)
    print("wrote", OUT, t["X"].shape, "finite:", np.isfinite(feats).all())


if __name__ == "__main__":
    main()
