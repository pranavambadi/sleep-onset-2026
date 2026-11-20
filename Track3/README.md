# Track 3 (Sleep Onset): tools and how to rebuild the candidate

Run everything from the repo root. Results and commands for every experiment
are in `docs/CHANGELOG.md`; the current state is in `docs/RESEARCH_PLAN.md`.

## The candidate: Nocturne

A blend of five members, each the mean of 3 seeds, output = plain mean:

| Member | Inputs | Model |
| --- | --- | --- |
| dist256, dist256L2, dist384 | window features, event features, HMC stage log-probabilities, elapsed time | GRU (hidden 256; 256 with 2 layers; 384) with a distribution over the remaining time and a metric-optimal decision |
| cnn_hmc | raw [AF8-TP9, AF7-TP10], elapsed time | CNN encoder pretrained on HMC + GRU |
| cnn_boas | raw [AF7-TP9, AF8-TP9], elapsed time | CNN encoder pretrained on BOAS + GRU |

Local cross-validation, sleeper-grouped: 38.1 (unseen 38.8, seen 37.5).

Files:

| File | Role |
| --- | --- |
| `tracks/sleep_onset/solvers/nocturne.py` | The solver: all inference code, self-contained. Becomes `submission.py` |
| `Track3/train_final.py` | Trains the five members on all 540 public nights (configs, seeds, epochs fixed in the file) |
| `Track3/package_final.py` | Gathers the members into `weights.pt` and checks the packaged solver |

External data (declare both in the method description): HMC sleep staging
database (CC BY 4.0) and BOAS, NEMAR on005555 (CC0). Both are used only to
pretrain window encoders on sleep stages; no external onset stream is used.

## Rebuild from scratch

```bash
# 0. Environment and the Muse data
benchopt install tracks/sleep_onset --config tracks/sleep_onset/training.yml -y
benchopt prepare tracks/sleep_onset --config tracks/sleep_onset/training.yml

# 1. External corpora -> Muse-like windows (downloads: HMC 16 GB, BOAS 13 GB)
python Track3/prep_hmc.py
python Track3/prep_boas.py

# 2. Window encoders pretrained on sleep stages (seed 0)
python Track3/pretrain_psg.py --epochs 8
python Track3/pretrain_psg.py --epochs 8 --src tracks/sleep_onset/data/external/boas_npz --name boas_encoder

# 3. Muse tables: causal features for every window, raw windows, stage columns
python Track3/build_full_table.py --raw
python Track3/pretrain_psg_seq.py          # writes full_table_psg.npz

# 4. Train the five members (3 seeds each, about 11 min with a GPU)
python Track3/train_final.py

# 5. Package: tracks/sleep_onset/outputs/Nocturne/{submission.py, weights.pt}
python Track3/package_final.py

# 6. Replay inference only, exactly as Codabench does
D=tracks/sleep_onset/outputs/Nocturne
COMPET_SUBMISSION_DIR=$D benchopt run tracks/sleep_onset -d Interaxon2026Muse -s $D/submission.py

# 7. ZIP: the two files at the root, nothing else
zip -j nocturne.zip $D/submission.py $D/weights.pt
```

On the Windows PC: call `D:\miniconda3\envs\eegcompsleep\python.exe`, set
`MKL_THREADING_LAYER=SEQUENTIAL` first, and run benchopt as
`python -X utf8 -m benchopt ...`.

Reproducibility: the GRU members train on one CPU thread and reproduce
exactly. The CNN members train on the GPU and vary by about 0.5 s per member
from run to run. The encoders of step 2 were first trained on an Apple GPU,
so a rerun gives close, not identical, weights.

## Checks before a sealed upload

A crash costs a slot and the logs are hidden, so run all of these on the
exact folder that gets zipped.

1. `python Track3/train_final.py --rows fold0` then
   `python Track3/package_final.py --rows fold0 --check`: trains on the
   training nights of one fold, packages them, and streams the held-out
   nights through the packaged solver one window at a time, as the evaluator
   does. The streamed predictions must match the table-based ones and the
   time per window must leave room in the 80-minute limit.
2. Step 6 above on the real package.
3. Never upload without the owner's explicit go-ahead. Tag the commit first:
   `git tag sealed-N && git push origin sealed-N`.

## Tools

Validation and model search:

- `validate.py`: seen/unseen cross-validation and ablations for the GBM
- `validate_gru.py`, `sweep_gru.py`: feature GRU, config sweeps with seeds
- `validate_cnn.py`: raw-signal CNN encoder + GRU
- `blend_oof.py`: blends of saved out-of-fold predictions
- `smoke_test.py`: synthetic end-to-end check of the GBM pipeline

Data preparation:

- `build_full_table.py`, `event_features.py`, `build_event_table.py`,
  `dump_raw.py`: Muse feature tables and raw-window caches
- `prep_hmc.py`, `prep_boas.py`, `pretrain_psg.py`, `pretrain_psg_seq.py`:
  external PSG and headband corpora, encoder pretraining, stage columns

Experiments that gave no gain (kept as the record; not part of the candidate):

- `build_phase_tables.py`, `build_descent_table.py`, `build_boas_table.py`,
  `build_cardiac_table.py`, `validate_prefix.py`, `validate_retrieval.py`
- diagnostics: `diag_ceiling.py`, `diag_errors.py`, `diag_checks.py`,
  `diag_cardiac.py`

Earlier models: `tracks/sleep_onset/solvers/physio_gbm.py` (sealed-1) and
`physio_gru.py` (Lullaby, never submitted).

## Head-cut candidate (Nov 16)

Since Nov 16 the sealed streams do not contain the opening minutes of a
recording (length not published). The candidate for that protocol:

    python Track3/build_warm_table.py                 # late-start event features (7 min)
    python Track3/train_final.py --variant hc --rows fold0
    python Track3/package_final.py --pack hc7 --rows fold0 --check --heads 120,300,600
    python Track3/train_final.py --variant hc         # 540 nights -> outputs/final_hc/
    python Track3/package_final.py --pack hc7         # -> outputs/Nocturne_hc7/

`--variant hc` trains the same five members with the first U(0, 300) s
(feature GRUs) or U(0, 600) s (CNNs, with zero-padded windows kept out of
the encoder's batch norm) of every training night removed at each draw and
elapsed time counted from the first window kept. `--pack hc7` adds
sealed-2's two full-night CNNs from `outputs/final/`; `--pack hc` is the
five head-cut members alone. Cross-validation on head-cut test nights:
`sweep_gru.py` with `hc=300.0` or `hev=1`, `validate_cnn.py --hev [--hc 600
--bnmask]`, then `score_cuts.py` (same windows for every model). Other
Nov 16 tools: `stack_oof.py` (second-level models, no gain).

## Ten-member candidates (Nov 17)

`train_final.py` now reads `full_table_psg_cov.npz`, a superset of
`full_table_psg.npz` with the covariance blocks (members select columns by
name, so the other members get the same inputs as before). After the
head-cut steps above:

    python Track3/build_cov_table.py                  # covariance blocks + cov_ref.npz (~3 min)
    # sealed-5 (hc10): sealed-3's seven + three GRUs with the prediction loss
    python Track3/train_final.py --variant hc --members dist256n,dist256L2n,dist384n
    python Track3/package_final.py --pack hc10
    # hc10cv: the six feature GRUs with the 2-min stream contrast (cm=2),
    # three of them with the covariance block
    python Track3/train_final.py --variant hc --members dist256v,dist256L2v,dist384v,dist256nc,dist256L2nc,dist384nc
    python Track3/package_final.py --pack hc10cv      # weights.pt carries cov_W

Add `--rows fold0` to both, and `--check --heads 120,240,300,600` to the
packaging, for the streamed check on held-out nights. Cross-validation:
`sweep_gru.py` configs with `cm=2` and `cols=...+cv` on
`--table tracks/sleep_onset/data/full_table_psg_cov.npz`, then
`score_cuts.py`. The ideas came from the Nov 17 reviews
(`docs/research_review_nov17/VETTING.md`).

Tested after hc10cv, no blend gain: `build_muse_stager.py` (window stagers
fitted to the Muse onsets with set-valued labels, nested in the folds;
`sweep_gru.py ext=mj+ms`); `prep_sleepedf.py` (Sleep-EDF cassette nights
as a third pretraining corpus and as onset streams); `build_snr_table.py`
(multitaper, median-Welch and noise-weighted window features).
