"""Frozen foundation-model embeddings of every public window.

    python Track3/build_fm_table.py --model reve      # ~3 min on the GPU
    python Track3/build_fm_table.py --table 64        # -> full_table_psg_reve64.npz

Step 1 runs the pretrained braindecode model (REVE: brain-bzh/reve-base,
staged on the competition workers) on each 5-s window of full_raw.npz, one
window at a time and with no state, exactly as it could run at inference:
resampled to 200 Hz, z-scored per channel within the window, clipped to
+/-15 (as the organizers' reve_probe.py). The token features are averaged
over time per channel -> tracks/sleep_onset/data/fm_<model>.npy,
(windows, 4, D) float16, rows as in full_table*.npz.

Step 2 (--table K) appends K principal components (of [temporal mean,
frontal mean], PCA fitted on the windows of the public nights; no labels) to
full_table_psg.npz as columns `rv###`, for sweep_gru.py `cols=...+rv`.
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

RAW = "tracks/sleep_onset/data/full_raw.npz"
SRC = "tracks/sleep_onset/data/full_table_psg.npz"
CH = ["TP9", "AF7", "AF8", "TP10"]


def embed(model_name, device, batch=512):
    from braindecode.models import REVE
    assert model_name == "reve"
    m = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=1, n_chans=4,
                             n_times=1000, sfreq=200, chs_info=None)
    m.default_pos = m.get_positions(CH)
    m = m.to(device).eval()
    raw = np.load(RAW)["X"]
    out = np.zeros((len(raw), 4, 512), np.float16)
    with torch.inference_mode():
        for a in range(0, len(raw), batch):
            x = torch.from_numpy(raw[a:a + batch].astype(np.float32)).to(device)
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            x = F.interpolate(x, size=1000, mode="linear", align_corners=False)
            mu = x.mean(-1, keepdim=True)
            sd = x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            x = ((x - mu) / sd).clamp(-15.0, 15.0)
            f = m(x, return_features=True)
            f = f["features"] if isinstance(f, dict) else f     # (B, 4, 5, D)
            out[a:a + len(x)] = f.mean(2).float().cpu().numpy()
            if (a // batch) % 40 == 0:
                print(a, len(raw), flush=True)
    path = f"tracks/sleep_onset/data/fm_{model_name}.npy"
    np.save(path, out)
    print("wrote", path, out.shape)


def table(model_name, k, tag=""):
    from sklearn.decomposition import PCA
    e = np.load(f"tracks/sleep_onset/data/fm_{model_name}.npy").astype(np.float32)
    e = np.concatenate([e[:, [0, 3]].mean(1), e[:, [1, 2]].mean(1)], 1)
    e = np.nan_to_num(e)
    t = dict(np.load(SRC))
    assert len(e) == len(t["y"])
    z = PCA(k, random_state=0).fit_transform(e - e.mean(0)).astype(np.float32)
    t["X"] = np.concatenate([t["X"], z], 1)
    t["names"] = np.concatenate([t["names"],
                                 np.array([f"rv{i:03d}" for i in range(k)])])
    path = SRC.replace(".npz", f"_{model_name}{k}{tag}.npz")
    np.savez(path, **t)
    print("wrote", path, t["X"].shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="reve")
    ap.add_argument("--table", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.table:
        table(a.model, a.table)
    else:
        embed(a.model, a.device)
