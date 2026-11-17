"""Workstream F: fit the blend members on ALL 540 public nights.

Run from the repo root (needs full_table_psg.npz, full_raw.npz and the two
pretrained encoders; see Track3/README.md and docs/RESEARCH_PLAN.md):

    python Track3/train_final.py --rows fold0     # check, see below
    python Track3/train_final.py                  # the real fit, 540 nights
    python Track3/train_final.py --members dist256,cnn_hmc

Cross-validation trains each model on ~430 nights; data size is the
strongest lever we measured, so the submitted models should see all 540.
A fit on every night cannot be scored locally. To keep it honest:

- Training goes through the SAME functions as cross-validation
  (sweep_gru.train_predict, validate_cnn.run_split) with the same configs,
  seeds (0, 1, 2) and epoch counts. Nothing is tuned here.
- `--rows fold0` trains on the training nights of unseen fold 1 only, saves
  the weights, reloads them from disk and predicts the held-out nights with
  the standalone code below (the code a solver would use). The result must
  agree with the saved out-of-fold predictions of the sweeps: exactly for the
  GRUs (CPU, one thread), within GPU run-to-run noise for the CNNs.

Each member is saved as tracks/sleep_onset/outputs/final/<member>.pt (or
final_fold0/): plain tensors and config values only, loadable with
torch.load(weights_only=True). Git-ignored.

No organizer file is touched: the tables are built from the public BIDS
files by build_full_table.py and pretrain_psg_seq.py.
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from validate import wbmae  # noqa: E402 (sets sys.path)
from validate_gru import Standardizer, _pad, sequences  # noqa: E402
from sweep_gru import (Net, _load, _splits, make_inputs,  # noqa: E402
                       parse_config, train_predict, warm_inputs)
from physio_gbm import CAP_S, feature_names, metric_weights  # noqa: E402

# full_table_psg.npz plus the covariance blocks of build_cov_table.py
# (same rows, same first columns; members select columns by name, so the
# members without `cv` get exactly the inputs they had on full_table_psg)
TABLE = "tracks/sleep_onset/data/full_table_psg_cov.npz"
RAW = "tracks/sleep_onset/data/full_raw.npz"
OUT = "tracks/sleep_onset/outputs"
SWEEPS = OUT + "/sweeps"
SEEDS = 3
C = "cols=fm+post+sem+blink+psg_p,aux=1.0,tgt=dist"

# The members of the Nov 13 blend (blend_oof.py), with the files holding
# their cross-validation predictions.
MEMBERS = {
    "dist256": dict(kind="gru", cfg=f"h=256,do=0.35,{C}",
                    oof=["h=256,do=0.35,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0__full"]),
    "dist256L2": dict(kind="gru", cfg=f"h=256,L=2,do=0.35,{C}",
                      oof=["h=256,L=2,do=0.35,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0__full"]),
    "dist384": dict(kind="gru", cfg=f"h=384,do=0.4,{C}",
                    oof=["h=384,do=0.4,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0__full"]),
    # the same three with the next-30-s feature-prediction loss (nsp=2,
    # training only: its head is not saved); Nov 17, for the hc10 package
    "dist256n": dict(kind="gru", cfg=f"h=256,do=0.35,{C},nsp=2.0",
                     oof=["h=256,do=0.35,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0,nsp=2.0,hc=300.0__full"]),
    "dist256L2n": dict(kind="gru", cfg=f"h=256,L=2,do=0.35,{C},nsp=2.0",
                       oof=["h=256,L=2,do=0.35,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0,nsp=2.0,hc=300.0__full"]),
    "dist384n": dict(kind="gru", cfg=f"h=384,do=0.4,{C},nsp=2.0",
                     oof=["h=384,do=0.4,tgt=dist,cols=fm+post+sem+blink+psg_p,aux=1.0,nsp=2.0,hc=300.0__full"]),
}
# the six feature GRUs with every scaled input also given as its contrast
# with a 2-min EMA of the stream so far (cm=2, Nov 17); suffix "c"
for _n in ["dist256", "dist256L2", "dist384", "dist256n", "dist256L2n",
           "dist384n"]:
    _m = MEMBERS[_n]
    MEMBERS[_n + "c"] = dict(kind="gru", cfg=_m["cfg"] + ",cm=2",
                             oof=[_m["oof"][0].replace("__full",
                                                       ",cm=2__full")])
# the three plain GRUs with the covariance tangent-space block added
# (cols ...+cv) and cm=2; suffix "v" (Nov 17)
for _n in ["dist256", "dist256L2", "dist384"]:
    _m = MEMBERS[_n]
    MEMBERS[_n + "v"] = dict(
        kind="gru", cfg=_m["cfg"].replace("psg_p,", "psg_p+cv,") + ",cm=2",
        oof=[_m["oof"][0].replace("psg_p,", "psg_p+cv,").replace(
            "__full", ",hc=300.0,cm=2__full")])
MEMBERS.update({
    "cnn_hmc": dict(kind="cnn", ref="cross", init=OUT + "/psg_encoder.pt",
                    oof=["cnn_cnn_ep20_aux1_deriv_init",
                         "cnn_cnn_ep20_aux1_deriv_init_s1"]),
    "cnn_boas": dict(kind="cnn", ref="left", init=OUT + "/boas_encoder.pt",
                     oof=["cnn_cnn_ep20_aux1_deriv_init_left",
                          "cnn_cnn_ep20_aux1_deriv_init_left_s1"]),
})
CNN_ARGS = dict(aux=1.0, hidden=64, tgt="lin", freeze=False, lr=2e-3,
                enc_lr_scale=0.3, epochs=20, batch=16, phase=False)

# Variants of the member set (--variant): the same five members trained for
# sealed streams that lose their opening minutes (organizers, Nov 16).
# gru: appended to every GRU config; cnn: overrides of CNN_ARGS; out: folder.
VARIANTS = {
    "": dict(gru="", cnn={}, out="final"),
    "hc": dict(gru=",hc=300.0", cnn=dict(hc=600.0, bnmask=True),
               out="final_hc"),
}
VARIANT = VARIANTS[""]


def set_variant(name):
    global VARIANT
    VARIANT = VARIANTS[name]
    for m in MEMBERS.values():
        if m["kind"] == "gru":
            m["cfg"] += VARIANT["gru"]
    CNN_ARGS.update(VARIANT["cnn"])


def rows_for(mode, sub, rec):
    """Training and check rows (check rows are empty for the real fit)."""
    if mode == "all":
        return np.arange(len(sub)), np.zeros(0, int)
    return _splits(TABLE, sub, rec, 0)


def time_feats(elapsed):
    return np.stack([np.log1p(elapsed / 60.0) / 3.0, elapsed / 1500.0],
                    1).astype(np.float32)


def derivations(raw, ref):
    if ref == "left":                    # [AF7-TP9, AF8-TP9], as BOAS
        return np.stack([raw[:, 1] - raw[:, 0], raw[:, 2] - raw[:, 0]], 1)
    return np.stack([raw[:, 2] - raw[:, 0], raw[:, 1] - raw[:, 3]], 1)


# ---------------------------------------------------------------------------
# Feature GRUs
# ---------------------------------------------------------------------------
def fit_gru(job):
    name, mode, out_dir, variant = job
    set_variant(variant)                 # worker process: fresh module
    torch.set_num_threads(1)             # as in the sweeps (bit-identical)
    m = MEMBERS[name]
    cfg = parse_config(m["cfg"])
    X, y, rec, sub, onset, names, post = _load(TABLE)
    tr, _ = rows_for(mode, sub, rec)
    # exactly as sweep_gru.job()
    inp = make_inputs(X, tr, cfg["inp"], cfg["cols"], names)
    w = np.zeros(len(y), np.float32)
    pre = tr[~post[tr]]
    w[pre] = metric_weights(y[pre], rec[pre])
    y32, asleep = y.astype(np.float32), post.astype(np.float32)
    real = np.ones(len(y), np.float32)
    tr_seqs = sequences(tr, rec, onset)
    keep = []
    warm = warm_inputs(X, tr, cfg, names) if cfg["hc"] > 0 else None
    assert cfg["hc"] == 0 or warm is not None, "run build_warm_table.py"
    for s in range(SEEDS):
        train_predict(inp, y32, w, tr_seqs, [], cfg, s, asleep, real, keep,
                      warm=warm)
    # the scaler that make_inputs fitted, stored for inference
    n_feat = len(feature_names())
    pref = tuple(p for p in cfg["cols"].split("+") if p)
    use = [j for j in range(2, len(names))
           if j < 2 + n_feat or str(names[j]).startswith(pref)]
    std = Standardizer().fit(X[tr][:, use])
    assert np.array_equal(std.transform(X[:64][:, use]), inp[:64, :-2])
    path = os.path.join(out_dir, name + ".pt")
    keep = [{k: v for k, v in sd.items() if not k.startswith("fut.")}
            for sd in keep]              # nsp head: training only
    torch.save(dict(kind="gru", cfg={k: v for k, v in cfg.items()},
                    cols=[str(names[j]) for j in use],
                    med=torch.from_numpy(std.med.astype(np.float64)),
                    scale=torch.from_numpy(std.scale.astype(np.float64)),
                    n_nights=int(len(np.unique(rec[tr]))), seeds=keep), path)
    return name


def predict_gru(path, X, names, seqs):
    """Standalone inference from a saved member: seed-averaged seconds."""
    d = torch.load(path, weights_only=True)
    names = [str(n) for n in names]
    use = [names.index(c) for c in d["cols"]]
    Z = np.clip((X[:, use] - d["med"].numpy()) / d["scale"].numpy(), -5, 5)
    inp = np.concatenate([np.nan_to_num(Z, nan=0.0).astype(np.float32),
                          time_feats(X[:, 0])], 1)
    pred = np.zeros((len(d["seeds"]), len(X)), np.float32)
    for k, sd in enumerate(d["seeds"]):
        model = Net(inp.shape[1], dict(d["cfg"], nsp=0.0))
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            for b in range(0, len(seqs), 64):
                chunk = seqs[b:b + 64]
                (x,) = _pad(chunk, [inp], "cpu")
                p = model.seconds(model(x), x[..., -1] * 1500.0).numpy()
                for i, s in enumerate(chunk):
                    pred[k, s] = p[i, :len(s)]
    return pred


# ---------------------------------------------------------------------------
# Raw-signal CNN + GRU
# ---------------------------------------------------------------------------
def fit_cnn(name, mode, out_dir, device):
    from validate_cnn import run_split
    m = MEMBERS[name]
    X, y, rec, sub, onset, names, post = _load(TABLE)
    tr, _ = rows_for(mode, sub, rec)
    raw = derivations(np.load(RAW)["X"], m["ref"])
    extra = time_feats(X[:, 0])
    args = SimpleNamespace(init=m["init"], **CNN_ARGS)
    keep = []
    for s in range(SEEDS):
        run_split(raw, extra, y.astype(np.float32), rec, onset, post, tr,
                  np.zeros(0, int), args, s, device, keep)
    torch.save(dict(kind="cnn", ref=m["ref"], hidden=CNN_ARGS["hidden"],
                    bnmask=bool(CNN_ARGS.get("bnmask", False)),
                    hc=float(CNN_ARGS.get("hc", 0.0)),
                    n_nights=int(len(np.unique(rec[tr]))), seeds=keep),
               os.path.join(out_dir, name + ".pt"))


def predict_cnn(path, X, raw4, seqs, device):
    from validate_cnn import CnnGru
    d = torch.load(path, weights_only=True)
    raw = derivations(raw4, d["ref"])
    extra = time_feats(X[:, 0])
    pred = np.zeros((len(d["seeds"]), len(X)), np.float32)
    for k, sd in enumerate(d["seeds"]):
        model = CnnGru(2, d["hidden"], n_chans=2,
                       bnmask=d.get("bnmask", False)).to(device)
        model.load_state_dict(sd)
        model.eval()
        with torch.no_grad():
            for s in seqs:               # one night at a time
                p = model(torch.from_numpy(raw[s])[None].to(device),
                          torch.from_numpy(extra[s])[None].to(device))
                pred[k, s] = p[0].cpu().numpy()
    return pred


# ---------------------------------------------------------------------------
def check(names_, out_dir, device):
    """fold0 mode: saved weights -> held-out nights, vs the sweeps' files."""
    X, y, rec, sub, onset, names, post = _load(TABLE)
    _, te = rows_for("fold0", sub, rec)
    te = te[~post[te]]
    pre = ~post
    pos = np.cumsum(pre) - 1
    seqs = sequences(te, rec, onset)
    yt = np.clip(y[te], 0, CAP_S)
    raw4 = None
    print(f"\ncheck on {len(np.unique(rec[te]))} held-out nights of unseen "
          f"fold 1\n{'member':<12}{'this fit':>10}{'sweep':>8}"
          f"{'max |diff| (s)':>16}{'mean |diff|':>13}")
    for n in names_:
        path = os.path.join(out_dir, n + ".pt")
        if MEMBERS[n]["kind"] == "gru":
            p = predict_gru(path, X, names, seqs)[:, te]
        else:
            raw4 = np.load(RAW)["X"] if raw4 is None else raw4
            p = predict_cnn(path, X, raw4, seqs, device)[:, te]
        ref = np.concatenate([np.load(os.path.join(SWEEPS, f + ".npz"))
                              ["unseen"] for f in MEMBERS[n]["oof"]])
        ref = ref[:SEEDS][:, pos[te]]
        a = wbmae(yt, np.clip(p.mean(0), 0, CAP_S), rec[te])
        b = wbmae(yt, np.clip(ref.mean(0), 0, CAP_S), rec[te])
        d = np.abs(p.mean(0) - ref.mean(0))
        print(f"{n:<12}{a:>10.2f}{b:>8.2f}{d.max():>16.3f}{d.mean():>13.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="all", choices=["all", "fold0"])
    ap.add_argument("--members", default=",".join(MEMBERS))
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--variant", default="", choices=sorted(VARIANTS),
                    help="hc: members trained on head-cut nights")
    args = ap.parse_args()
    names_ = args.members.split(",")
    set_variant(args.variant)
    out_dir = os.path.join(OUT, VARIANT["out"] + (
        "" if args.rows == "all" else "_fold0"))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if not args.check_only:
        grus = [n for n in names_ if MEMBERS[n]["kind"] == "gru"]
        with ProcessPoolExecutor(max(1, len(grus))) as ex:
            futs = [ex.submit(fit_gru, (n, args.rows, out_dir, args.variant))
                    for n in grus]
            for n in names_:             # CNNs on the GPU meanwhile
                if MEMBERS[n]["kind"] == "cnn":
                    fit_cnn(n, args.rows, out_dir, args.device)
                    print(f"  {n} saved ({time.time() - t0:.0f} s)", flush=True)
            for f in futs:
                print(f"  {f.result()} saved ({time.time() - t0:.0f} s)",
                      flush=True)
    for n in names_:
        d = torch.load(os.path.join(out_dir, n + ".pt"), weights_only=True)
        print(f"{n:<12}{d['kind']}  {len(d['seeds'])} seeds  "
              f"{d['n_nights']} nights")
    if args.rows == "fold0" and not args.variant:
        check(names_, out_dir, args.device)      # vs the sweeps' saved files


if __name__ == "__main__":
    main()
