"""BOAS stage-probability columns for the feature GRU (workstream E follow-up).

Run from the repo root after prep_boas.py and
`pretrain_psg.py --src .../boas_npz --name boas_encoder`:

    python Track3/build_boas_table.py

Applies the frozen BOAS window encoder + its 5-class head to every Muse
window on the BOAS-like derivations [AF7-TP9, AF8-TP9] and appends the 5
log-probabilities ("boas_pW" ... "boas_pR") to full_table_psg.npz ->
tracks/sleep_onset/data/full_table_psg_boas.npz. Context-free: one window
in, one row out, so the columns are causal. The encoder only ever saw BOAS
labels, so the columns are legitimate inputs for every cross-validation fold.
Use with sweep_gru.py: cols=...+psg_p+boas_p.
"""

import argparse
import os

import numpy as np
import torch
from torch import nn

from validate import wbmae  # noqa: F401,E402 (sets sys.path)
from validate_cnn import Encoder  # noqa: E402

OUT = "tracks/sleep_onset/outputs"
TABLE = "tracks/sleep_onset/data/full_table_psg.npz"
RAW = "tracks/sleep_onset/data/full_raw.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="boas_encoder")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t = dict(np.load(TABLE))
    raw = np.load(RAW)["X"]
    assert len(raw) == len(t["y"])
    d = np.stack([raw[:, 1] - raw[:, 0], raw[:, 2] - raw[:, 0]], 1)
    enc, head = Encoder(2), nn.Linear(64, 5)
    enc.load_state_dict(torch.load(os.path.join(OUT, args.name + ".pt"),
                                   weights_only=True))
    head.load_state_dict(torch.load(os.path.join(OUT, args.name + "_head.pt"),
                                    weights_only=True))
    enc, head = enc.to(args.device).eval(), head.to(args.device).eval()
    lp = np.zeros((len(d), 5), np.float32)
    with torch.no_grad():
        for a in range(0, len(d), 2048):
            x = torch.from_numpy(d[a:a + 2048]).to(args.device)
            # average over the two channel orders, as for the HMC columns
            e = 0.5 * (enc(x) + enc(x.flip(1)))
            lp[a:a + 2048] = torch.log_softmax(head(e), 1).cpu().numpy()
    st = "W N1 N2 N3 R".split()
    t["X"] = np.concatenate([t["X"], lp], 1)
    t["names"] = np.array(list(t["names"]) + [f"boas_p{s}" for s in st])
    out = TABLE.replace(".npz", "_boas.npz")
    np.savez_compressed(out, **t)
    y, post = t["y"], t["post"]
    print("mean BOAS-encoder probabilities W N1 N2 N3 REM by time to onset")
    for name, m in (("600 s+", ~post & (y >= 600)),
                    ("300-600", ~post & (y >= 300) & (y < 600)),
                    ("90-300", ~post & (y >= 90) & (y < 300)),
                    ("40-90", ~post & (y >= 40) & (y < 90)),
                    ("0-40", ~post & (y < 40)), ("post-onset", post)):
        print(f"  {name:<11}", np.exp(lp[m]).mean(0).round(2))
    print("wrote", out)


if __name__ == "__main__":
    main()
