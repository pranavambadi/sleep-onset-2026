# Track 3 changelog

A record of changes to the Sleep Onset submission, its code, setup and plan.
**Newest first.** Add a row for every change that touches code, data handling,
validation results, setup or plan, on the day it happens. Scores go in the
Scores table too.

Started in a claude.ai doc on Nov 11; this file has been the source of truth
since Nov 11 (the claude.ai copy is a snapshot).

## Change log

| Date | Area | Change |
| --- | --- | --- |
| Nov 12 | Plan | Literature/web research by a subagent (no code run). Public sealed leaderboard for Track 3 (site repo `exports/leaderboard/leaderboard.csv`, Nov 12): 102 entries, #1 32.62, #10 34.48, 25th percentile 36.3, median 39.3, so our local 39.3-39.4 is about the median and the gap to the top is ~6.5 s, not ~9. Candidate routes, untested: (1) final fit on all 540 nights; (2) distribution over onset time with a metric-optimal decision rule, first tested as causal smoothing of the implied onset on saved predictions; (3) BOAS headband corpus (NEMAR on005555, CC0, AF7/AF8 referenced to M1, 128 nights, ~3.6 GB of headband files) for pretraining; (4) critical-slowing / distance-to-sleep features (Li et al., Nat Neurosci 2025); (5) provenance checks on long vs short nights (same disclosure category as snapping); (6) time-since-last-wake-sign counters; (7) cardiac artifact check on TP9/TP10. Snapping stays on hold until the user says so. The Codabench API still lists `execution_time_limit: 3600` for the sealed phase although the organizers say 80 min |
| Nov 12 | Setup | Evaluation time limit is 80 min: the user reports the organizers said the 60 min shown on Codabench (`terms.md`, `execution_time_limit: 3600`) is an error. Updated `CLAUDE.md` and `docs/RESEARCH_PLAN.md`; the organizers' files are left untouched. This supersedes today's earlier 60-min row |
| Nov 12 | Plan | After the diagnostics and the two cheap builds: sealed packaging postponed by the user until scores improve. Dropped: larger PSG pretraining corpus (perfect staging is not a ceiling worth chasing) and window-phase augmentation. Seed ensembling of the CNN does not move the blend (39.2-39.4). Blend stays at ~39.3. Open ideas: time-since-last-wake-sign counters, onset-time posterior output, cardiac/respiratory signal from TP9/TP10, snapping (needs organizer answer), final training on all 540 nights |
| Nov 12 | Validation | Window-phase augmentation (re-cut each night 1-4 s later, training only): no gain. Feature GRU 40.0 at 4 epochs (same number of updates as the 20-epoch baseline, 40.2); 8 epochs 42.4, 20 epochs 52.1 (overfits the training nights: [300,600] improves, near-onset bins get much worse). Pretrained CNN with a random offset per draw 40.1 vs 40.2 |
| Nov 12 | Validation | Pretrained two-derivation CNN, seeds 0/1/2: 40.2 / 41.0 / 41.4 (mean 40.9, sd 0.5), 3-seed ensemble 40.6. Seed 0 was the lucky one, so the pretraining gain over the single-seed scratch run (41.9) is nearer 1 s than 1.7 s. Blend of the feature GRU with the 3-seed CNN 39.4 (39.2 with seed 0 alone; 39.2 with the phase-augmented models added): the blend is stable at ~39.3 |
| Nov 12 | Validation | Diagnostic `diag_errors.py` (unseen out-of-fold blend, 540 nights): error is spread out (median night 36.2; worst 10% of nights carry 21%, worst 25% carry 40%). By onset latency: 150-300 s 55.9 (36 nights, predicts ~49 s too late near onset), 300-600 s 31-33, 600-900 s 37.3, 900+ s 45.9 (188 nights = 40% of the total). At 30 s elapsed the model predicts ~340 s for every night; at 300 s it predicts 273 s for the 900+ nights (truth 600). Signal quality and label grid matter little (off-grid 46.6 vs 39.4, mostly because they are long nights); sleepers with a single public night are worse (48.3) |
| Nov 12 | Validation | Diagnostic `diag_ceiling.py`: time-to-N2 from the EXPERT hypnogram on 112 HMC nights (5 folds, Lullaby GRU, 3 seeds): best constant 57.0, elapsed time only 55.4, last completed epoch label 50.9, current epoch label (25 s lookahead) 45.4, 30% corrupted labels 53.3. Muse features at a similar number of nights scored 52.2 (learning curve, 25% of sleepers). Perfect W/N1 labels carry about as much as our features already do, so better staging cannot reach ~30. Caveats: 112 clinic nights, patients, 30-s label resolution |
| Nov 12 | Code | `Track3/diag_ceiling.py`, `Track3/diag_errors.py` (diagnostics); `Track3/build_phase_tables.py` (`full_table_phase.npz`: phase 0 + nights re-cut 1-4 s later, replayed through the same causal feature code; feature replay checked equal to the stored table); `sweep_gru.py` trains on shifted copies of training nights only and always tests on original windows; `validate_cnn.py` gained `--phase` and `--seed-start` |
| Nov 12 | Setup | Re-checked the evaluation time limit: 60 min everywhere (`execution_time_limit: 3600` in `codabench/competition_sleep.yaml` for both phases, `terms.md` Rule 5, live rules page, "one-hour" in the submission guide). No source says 80 min; `Track3/README.md` still mentions 80 (left for the user to confirm) |
| Nov 12 | Plan | Status after workstreams 2-4 (local CV, 540 nights): best single models 40.2 (feature GRU + events + aux + PSG stage probabilities; pretrained two-derivation CNN + GRU), best blend 39.3 (38.1 with 30-s snapping, experiment only), from 43.2 for Lullaby. Each idea adds ~1 s; nothing yet points to ~30. Next: package the blend as a self-contained solver (sealed-2 candidate, needs go-ahead), 3-seed confirmation of the CNN runs, ask organizers about snapping |
| Nov 12 | Validation | PSG transfer for the two-derivation raw CNN + GRU (1 seed): from scratch 41.9; encoder pretrained on HMC stages and fine-tuned 40.2 (unseen 42.1 -> 41.0, seen 41.7 -> 39.4); adding the 112 HMC lights-off-to-N2 streams as training nights does NOT help (42.3 from scratch, 41.1 with the pretrained encoder). So HMC helps as stage supervision, not as extra onset sequences; the "more onset sequences" hypothesis is not supported by clinic PSG |
| Nov 12 | Validation | PSG stage probabilities as GRU inputs: 5 log-probabilities from the HMC-pretrained window encoder take the feature GRU (events, aux, hidden 128) from 41.0 to 40.2. Probabilities from the causal sequence stager are no better (40.5; both sets 40.2) although the stager is more accurate on HMC. The 64-d embedding as input hurts (42.2) |
| Nov 12 | Code | `Track3/pretrain_psg.py` run: window encoder on HMC 5-class staging, held-out accuracy 0.71, kappa 0.62 (8 epochs, seed 0). `Track3/pretrain_psg_seq.py`: encoder + one-direction GRU stager, held-out kappa 0.74; writes `full_table_psg.npz` with `psg_p*` (window) and `psgs_p*` (sequence) columns. On Muse the stager's wake probability falls from 0.89 (> 600 s out) to 0.18 (last 40 s) and N2 is 0.72 after onset, without any Muse labels |
| Nov 12 | Data | HMC download complete (151 PSGs, 16 GB raw, kept in `tracks/sleep_onset/data/external/hmc/`); converted copy 2 GB in `hmc_npz/`; 112 nights have a 60-1500 s lights-off-to-first-N2 latency (`hmc_onset.npz`). Disk has ~13 GB free |
| Nov 11 | Validation | Auxiliary head in the CNNs (1 seed): raw 4-channel CNN 43.7 -> 42.7, hybrid 42.2 -> 41.5. Blend of feature GRU (41.0) + raw CNN: 40.0 |
| Nov 11 | Plan | Working hypothesis after today's plateau (features, raw CNN, hybrid all land at 41-44): the limit is the number of labelled onset sequences, not the representation (learning curve still falling; three representations agree). Next: add PSG lights-off-to-first-N2 streams as extra training recordings (`prep_hmc.py` now writes `hmc_onset.npz`; `validate_cnn.py --psg`), then encoder pretraining; if HMC helps, consider larger open PSG sets |
| Nov 11 | Validation | Oracle check, sleeper history: giving the GRU the mean onset of a seen sleeper's other training nights does not help (seen 40.6 vs 40.5), although within-sleeper onset SD (192 s) is well below the overall SD (349 s). Dropped the sleeper-fingerprint idea |
| Nov 11 | Validation | Auxiliary "already asleep" output: the public files run 300 s past onset, so those windows (labelled sleep) are added to TRAINING sequences with a BCE loss on a second head (regression weight 0 there). Events GRU 42.3 -> 41.4 FINAL (unseen 44.1 -> 42.8), seed sd 0.1; hidden 128 with it gives 41.0. Inference is unchanged and causal; test sequences never contain post-onset windows |
| Nov 11 | Validation | Raw CNN + GRU, 1 seed, 540 nights: raw only 44.1 (unseen 44.2, seen 44.0), hybrid with features 42.2 (44.8 / 39.6). Same plateau as the feature GRU, but the errors differ: averaging the events GRU with both CNNs gives 40.7 (42.1 / 39.3) |
| Nov 11 | Code | `Track3/build_full_table.py`: reads the BIDS files directly and builds the feature table including post-onset windows (`full_table.npz`, `full_raw.npz`); pre-onset rows verified against the harness stream (same window counts, signal equal to 6e-5 uV). `sweep_gru.py` gained `aux=`; `validate_cnn.py` gained `--aux`, `--psg` and now reads the full table |
| Nov 11 | Data | Started downloading the HMC sleep staging database v1.1 (PhysioNet, CC BY 4.0, 151 PSGs, 16.9 GB) into `tracks/sleep_onset/data/external/hmc/` (git-ignored). `Track3/prep_hmc.py` converts it to 5-s windows of [F4-M1, E1-M2] at 128 Hz with AASM stage labels; `Track3/pretrain_psg.py` pretrains the window encoder on 5-class staging. External corpus: must be declared in the method description (Rule 4) |
| Nov 11 | Code | Wrote `Track3/validate_cnn.py`: 1-D CNN encoder per window (61k parameters, asinh amplitude compression) + GRU, end to end, raw-only or hybrid with the feature table; `--deriv` feeds the two fronto-mastoid derivations, `--init`/`--freeze` load a pretrained encoder |
| Nov 11 | Validation | 30-s grid snapping, EXPERIMENT only (post-hoc on the saved out-of-fold predictions of the events GRU, 540 nights): 42.3 -> 41.1 FINAL, all of it in the [0,40) bin (17.5 -> 15.6 s unseen). Limiting it to predicted onsets < 900 s gives 41.2. Not adopted: needs organizer confirmation (CLAUDE.md rule) |
| Nov 11 | Validation | Event features (workstreams 3 + 4.1): all 41 together improve the GRU by about 1 s (43.2 -> 42.1 on the 412 training nights; 43.2 -> 42.3 on all 540), below the 2-4 s I had estimated. No single group gives more than ~0.4 s. Onset-aligned profiles do show late movement (spindle-burst count and alpha frequency rise in the last 40 s) but single-window discrimination is weak (AUC <= 0.74) |
| Nov 11 | Code | Wrote `Track3/event_features.py` (causal `EventTracker` over a 30-s raw buffer: fronto-mastoid band powers on AF8-TP9 / AF7-TP10, spindle / theta-burst / K-complex proxies, aperiodic slope, alpha peak, slow eye movements, blinks; numpy + scipy, ~5 ms per window), `Track3/dump_raw.py` (raw windows of all 540 public nights, with harness split) and `Track3/build_event_table.py`. `sweep_gru.py` gained `cols=` (feature groups) and `--rows train|all` |
| Nov 11 | Plan | Literature review for workstreams 2 and 3 (sleep-onset EEG, staging models, survival heads, PSG-to-headband transfer). Ranking: (1) event features on fronto-mastoid derivations (spindle/K-complex, slow eye movements, alpha peak, aperiodic slope), (2) raw-signal CNN encoder + GRU, (3) pretrain that encoder on staged open PSG and fine-tune on Muse, (4) train the final model on all 540 public nights. Not recommended: swapping the GRU for a TCN/transformer/Mamba, frozen REVE, context columns. Nothing built yet; awaiting go-ahead |
| Nov 11 | Validation | Diagnostics on the default GRU's out-of-fold predictions: error is mostly far from onset (unseen contributions 9.0 / 10.7 / 14.6 / 10.8 s from the four bins); predictions for windows truly 150-300 s out span 41-322 s (p10-p90); nights with onset < 300 s score 63.1. A simulated per-night onset error of SD 30 s scores 21.6, SD 60 s scores 37.7, so ~30 s means knowing onset to about +/-45 s. Onset-aligned feature profiles: band-power features drift slowly and are nearly flat over the last 2 min before N2 |
| Nov 11 | Data | The cached `feature_table.npz` holds 412 recordings / 170 sleepers, not 500: the harness holds out 20% of non-test sleepers for validation, and the 40 public test nights are also excluded. Learning curve (`--grid data`): 25% of training sleepers 52.2, 50% 48.6, 75% 44.5, 100% 43.2 FINAL, still falling, so more labelled nights should help |
| Nov 11 | Validation | Workstream 1 sweeps (`Track3/sweep_gru.py`, 3 seeds, 5 unseen folds + seen split): no GRU variant moves FINAL by more than ~0.7 s (single-seed sd ~0.4). Epochs 20-30, hidden 128 and 2 layers all land at 42.5-43.2; context columns as inputs hurt (48.3); log1p target helps the [0,40) bin (14.6 vs 16.9 s) but loses overall (44.9); ordinal target ties (44.1; 42.8 with hidden 128). Lullaby defaults kept |
| Nov 11 | Code | Wrote `Track3/sweep_gru.py`: GRU config sweeps (hidden, layers, dropout, weight decay, epochs, context inputs, log/ordinal targets, training-set fraction), each epoch budget with its own cosine schedule, 3-seed ensemble plus single-seed mean +/- sd, per-bin MAE, out-of-fold predictions saved under `tracks/sleep_onset/outputs/sweeps/` (git-ignored) |
| Nov 11 | Repo | Moved `RESEARCH_PLAN.md` and `CHANGELOG.md` from the repo root into `docs/`, where CLAUDE.md says they live |
| Nov 11 | Plan | Decided not to submit Lullaby yet: leaderboard top is ~30 s. Wrote `docs/RESEARCH_PLAN.md` (model review, sleep-EEG features, shared derivation, raw-signal models) for the next phase in Claude Code |
| Nov 11 | Code | Built the GRU solver `tracks/sleep_onset/solvers/physio_gru.py`, name "Lullaby" (neutral for the leaderboard). Self-contained copy of the feature code + 1-layer GRU, 20 epochs, 3-seed ensemble; `weights.pt` holds plain tensors, so no scikit-learn pickle risk. `SLEEP_REUSE_TABLE=feature_table.npz` skips feature extraction. Passed training and inference-only replay on Simulated; streaming equals whole-sequence output; 2 ms per window |
| Nov 11 | Validation | `validate_gru.py` on the Muse table (5 folds): GRU at 20 epochs 42.3 FINAL vs GBM 50.4, better on both unseen (45.5 vs 51.5) and seen (39.1 vs 49.3). 40 and 80 epochs overfit unseen sleepers; the GBM+GRU blend did not beat the GRU alone |
| Nov 11 | Code | Wrote `Track3/validate_gru.py`: a 1-layer GRU (hidden 64) over the 40 current-window features + elapsed time, trained with metric-weighted L1, scored on the same seen/unseen splits as the GBM, plus a 50/50 GBM+GRU blend |
| Nov 11 | Submission | Uploaded sealed-1 (Physio-GBM, now+elapsed): 50.64 s sealed score (W-bMAE macro), within 0.3 s of local CV. Evaluation took 869 s of the 60-min limit. 1 of 5 sealed slots used |
| Nov 11 | Code | Added `USE_CONTEXT = False` to `physio_gbm.py`: the regressor trains on elapsed time + current-window features only (now+elapsed). `predict` slices rows to `estimator.n_features_in_` |
| Nov 11 | Validation | Reran `validate.py --quick` on the Mac: now+elapsed best (50.9 FINAL), full 52.7; matches Nov 9 within ~1 s |
| Nov 11 | Setup | Built the Mac env `eegcompsleep`: conda-forge channel, conda for Python + pip only, every package pip-installed (including `exca==0.5.29`) before `benchopt install`. Fixed: scikit-learn `_cyutility` mix and `OMP: Error #15` (conda installing scikit-learn over pip's, because the Muse dataset file lists `"scikit-learn"` without `pip::`), and `neuro.infra.permissions` (exca 0.6.0) |
| Nov 11 | Setup | Ran `benchopt prepare` on the Mac: NeuralBench config at `~/.neuralbench/config.json` (full paths, no `~`); 1.08 GB downloaded to `tracks/sleep_onset/data/neural_compet/` |
| Nov 10 | Competition | Track 3 sealed submissions opened: 5 total, max 1 per day, deadline Nov 21, 3:59 pm Phoenix |
| Nov 10 | Plan | Listed next models: GRU/TCN on cached features, EEGNet-style CNN + GRU, frozen foundation-model embeddings under a GRU, target reframes (log time, ordinal bins, hazard), seed averaging |
| Nov 9 | Validation | First full cross-validation on the real Muse data: now+elapsed best (50.4 FINAL); full worse on unseen sleepers (54.0 vs 51.5) |
| Nov 9 | Repo | Made `physio_gbm.py` the single source of the GBM; `Track3/validate.py` and `smoke_test.py` import from it. Wrote `CLAUDE.md` |
| Nov 6 | Repo | Private GitHub repo as `origin`, organizers' repo as `upstream`; upstream GitHub Actions disabled in settings |
| Nov 6 | Data | Label checks: 463/540 onsets on the 30-s grid; 77 off-grid, all >= 914 s; every recording ends 300 s after onset, so recording length must never be used |
| Nov 6 | Setup | First `benchopt prepare` (W&B host blank) |
| Nov 3 | Code | Built the starter: Physio-GBM (spectral features, `ContextTracker`, metric-matched `HistGradientBoostingRegressor`), `validate.py`, `smoke_test.py` |
| Oct 30 | Plan | Reviewed the competition, task, metric and model families |

## Scores

W-bMAE in seconds, lower is better. FINAL = mean of unseen and seen (the
sealed ranking uses the same macro average). Local CV has tracked the sealed
score within 0.3 s (sealed-1). Published warm-up baselines: constant 60.7,
EEGNet 60.6, REVE 72.9. Leaderboard top on Nov 11: ~30 s.

Per-bin MAE of the default GRU (3 seeds), bins [0,40) / [40,90) / [90,300) /
[300,600] s: unseen 16.9 / 40.3 / 92.1 / 225.1, seen 13.3 / 34.8 / 90.3 / 218.2.
The `sweep_gru.py` rows use a 20-epoch cosine schedule, so they differ slightly
from the earlier `gru@20` row (epoch 20 of an 80-epoch schedule).

| Date | Model | Run | Unseen (s) | Seen (s) | FINAL (s) |
| --- | --- | --- | --- | --- | --- |
| Nov 12 | Blend: feature GRU + 3-seed pretrained CNN / + phase-augmented models | mean of saved out-of-fold predictions | 40.5 / 40.2 | 38.4 / 38.2 | 39.4 / 39.2 |
| Nov 12 | Feature GRU on phase-augmented nights, 4 / 8 / 20 epochs, 3 seeds | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/full_table_phase.npz --configs "h=128,cols=fm+post+sem+blink+psg_p,aux=1.0,ep=4;h=128,cols=fm+post+sem+blink+psg_p,aux=1.0,ep=8;h=128,cols=fm+post+sem+blink+psg_p,aux=1.0"` | 41.1 / 44.5 / 56.5 | 38.9 / 40.2 / 47.6 | 40.0 / 42.4 / 52.1 |
| Nov 12 | Pretrained two-derivation CNN + GRU with phase augmentation, 1 seed | `python Track3/validate_cnn.py --mode cnn --deriv --aux 1.0 --init tracks/sleep_onset/outputs/psg_encoder.pt --phase` | 40.7 | 39.5 | 40.1 |
| Nov 12 | Pretrained two-derivation CNN + GRU, seeds 1 / 2 / 3-seed ensemble with seed 0 | same without `--phase`, `--seed-start 1 --seeds 2` | 41.8 / 42.3 / 41.4 | 40.1 / 40.5 / 39.7 | 41.0 / 41.4 / 40.6 |
| Nov 12 | HMC, expert hypnogram as input (not Muse; 112 nights, all unseen): constant / elapsed / last epoch label / current epoch label | `python Track3/diag_ceiling.py` | 57.0 / 55.4 / 50.9 / 45.4 | - | - |
| Nov 12 | Blend: feature GRU (+PSG probs) + pretrained CNN; same with 30-s snapping (experiment) | mean of saved out-of-fold predictions | 40.2 / 39.0 | 38.4 / 37.2 | 39.3 / 38.1 |
| Nov 12 | Two-derivation CNN + GRU: scratch / pretrained encoder / + HMC streams / pretrained + HMC streams, 1 seed | `python Track3/validate_cnn.py --mode cnn --deriv --aux 1.0` / `--init tracks/sleep_onset/outputs/psg_encoder.pt` / `--psg tracks/sleep_onset/data/external/hmc_onset.npz` / both | 42.1 / 41.0 / 42.3 / 42.3 | 41.7 / 39.4 / 42.3 / 39.8 | 41.9 / 40.2 / 42.3 / 41.1 |
| Nov 12 | Feature GRU h=128 + aux + PSG probs: window / sequence / both | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/full_table_psg.npz --configs "cols=fm+post+sem+blink+psg_p,aux=1.0,h=128;cols=fm+post+sem+blink+psgs_p,aux=1.0,h=128;cols=all,aux=1.0,h=128"`, 3 seeds | 41.5 / 41.5 / 41.4 | 39.0 / 39.4 / 39.0 | 40.2 / 40.5 / 40.2 |
| Nov 11 | Raw CNN + GRU with aux / hybrid with aux / raw without aux, 1 seed (full table) | `python Track3/validate_cnn.py --mode cnn --aux 1.0` / `--mode hybrid --aux 1.0` / `--mode cnn` | 43.2 / 43.5 / 43.3 | 42.3 / 39.6 / 44.1 | 42.7 / 41.5 / 43.7 |
| Nov 11 | Events GRU + aux, variants h=128 / L=2 / ep=30 / do=0.3 / no event features | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/full_table.npz --configs "cols=all,aux=1.0,h=128;cols=all,aux=1.0,L=2;cols=all,aux=1.0,ep=30;cols=all,aux=1.0,do=0.3;aux=1.0"`, 3 seeds | 42.3 / 43.0 / 43.4 / 43.1 / 43.2 | 39.6 / 39.6 / 39.6 / 40.2 / 41.8 | 41.0 / 41.3 / 41.5 / 41.7 / 42.5 |
| Nov 11 | Events GRU, aux weight 0 / 0.3 / 1 / 3 | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/full_table.npz --grid aux`, 3 seeds | 44.1 / 43.4 / 42.8 / 42.4 | 40.5 / 40.0 / 39.9 / 40.5 | 42.3 / 41.7 / 41.4 / 41.4 |
| Nov 11 | Blend: events GRU + raw CNN + hybrid CNN | mean of saved out-of-fold predictions | 42.1 | 39.3 | 40.7 |
| Nov 11 | Raw CNN + GRU / hybrid CNN + GRU, 1 seed (event_table rows) | `python Track3/validate_cnn.py --mode cnn` / `--mode hybrid` (version of commit before `--aux`) | 44.2 / 44.8 | 44.0 / 39.6 | 44.1 / 42.2 |
| Nov 11 | Events GRU + 30-s snapping (experiment; all / onset<900 only) | post-hoc on `cols=all__all.npz` | 43.0 / 43.0 | 39.3 / 39.4 | 41.1 / 41.2 |
| Nov 11 | GRU baseline / + all event features, 540 nights | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/event_table.npz --rows all --configs "cols=;cols=all"`, 3 seeds | 44.2 / 44.1 | 42.1 / 40.5 | 43.2 / 42.3 |
| Nov 11 | GRU + fm bands / + spindle,theta,KC / + aperiodic,alpha / + SEM,blink, 412 nights | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/event_table.npz --rows train --configs "cols=fm_logpow+fm_relpow+fm_theta+fm_slow;cols=fm_sp+fm_th+fm_kc;cols=fm_ap+fm_al+post_ap+post_al;cols=sem+blink"`, 3 seeds | 45.5 / 45.2 / 45.2 / 45.4 | 40.4 / 40.6 / 40.4 / 41.1 | 43.0 / 42.9 / 42.8 / 43.3 |
| Nov 11 | GRU baseline / + all event features, 412 nights | `python Track3/sweep_gru.py --table tracks/sleep_onset/data/event_table.npz --rows train --configs "cols=;cols=all"`, 3 seeds | 45.1 / 44.6 | 41.3 / 39.5 | 43.2 / 42.1 |
| Nov 11 | GRU default (h64, L1, do0.2, 20 ep) | `python Track3/sweep_gru.py --grid epochs`, 3 seeds | 45.1 | 41.3 | 43.2 |
| Nov 11 | GRU ep=10 / 15 / 25 / 30 | same command | 46.6 / 45.4 / 45.3 / 45.5 | 44.6 / 42.9 / 40.3 / 39.7 | 45.6 / 44.2 / 42.8 / 42.6 |
| Nov 11 | GRU h=32 / h=128 / L=2 | `python Track3/sweep_gru.py --grid arch`, 3 seeds | 45.7 / 45.2 / 44.2 | 43.3 / 39.8 / 41.0 | 44.5 / 42.5 / 42.6 |
| Nov 11 | GRU do=0.1 / 0.3 / 0.4 | same command | 44.9 / 45.5 / 46.0 | 40.8 / 42.0 / 42.8 | 42.8 / 43.8 / 44.4 |
| Nov 11 | GRU wd=0 / wd=0.1 | same command | 45.1 / 45.1 | 41.3 / 41.4 | 43.2 / 43.3 |
| Nov 11 | GRU h=128,do=0.4 / h=32,do=0.1 | same command | 45.4 / 45.3 | 40.5 / 43.0 | 43.0 / 44.2 |
| Nov 11 | GRU + context columns (inp=ctx; +do0.4; +h128,do0.4) | `python Track3/sweep_gru.py --grid inputs`, 3 seeds | 50.5 / 51.8 / 52.8 | 46.1 / 48.0 / 49.5 | 48.3 / 49.9 / 51.2 |
| Nov 11 | GRU target log1p / ordinal / ordinal h=128 | `python Track3/sweep_gru.py --grid target`, 3 seeds | 45.6 / 45.3 / 44.7 | 44.1 / 43.0 / 40.8 | 44.9 / 44.1 / 42.8 |
| Nov 11 | GRU default on 25% / 50% / 75% of training sleepers | `python Track3/sweep_gru.py --grid data`, 3 seeds | 52.2 / 48.1 / 45.7 | 52.3 / 49.1 / 43.3 | 52.2 / 48.6 / 44.5 |
| Nov 11 | gru@20 | GRU CV, 5 folds, 1 seed | 45.5 | 39.1 | 42.3 |
| Nov 11 | blend@20 (GBM+GRU) | GRU CV, 5 folds, 1 seed | 45.6 | 41.8 | 43.7 |
| Nov 11 | gru@40 | GRU CV, 5 folds, 1 seed | 48.9 | 40.3 | 44.6 |
| Nov 11 | gru@80 | GRU CV, 5 folds, 1 seed | 53.1 | 41.7 | 47.4 |
| Nov 11 | now+elapsed (Physio-GBM) | Sealed-1, Codabench | | | 50.64 |
| Nov 11 | now+elapsed | Local CV, `--quick`, Mac | 52.5 | 49.4 | 50.9 |
| Nov 11 | full | Local CV, `--quick`, Mac | 56.6 | 48.7 | 52.7 |
| Nov 9 | constant | Local CV, 5 folds | 62.0 | 62.4 | 62.2 |
| Nov 9 | elapsed_only | Local CV, 5 folds | 56.5 | 55.7 | 56.1 |
| Nov 9 | now_only | Local CV, 5 folds | 52.3 | 50.7 | 51.5 |
| Nov 9 | now+elapsed | Local CV, 5 folds | 51.5 | 49.3 | 50.4 |
| Nov 9 | full | Local CV, 5 folds | 54.0 | 50.1 | 52.1 |

Sealed leaderboard columns: W-bMAE macro (ranked: mean of seen and unseen
groups), W-bMAE (mean over all recordings), bMAE (bins weighted equally), MAE
(all windows pooled), Duration (s). Sealed-1: 50.64, 49.93, 127.63, 253.33,
869.13.
