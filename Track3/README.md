# Track 03 starter: physiology features + gradient boosting

A complete, uploadable starting point for the Sleep Onset track. It follows
the official submission contract (`Solver` class, streamed one-window
inference, `reset_state()` between recordings) and has been run through the
competition's own benchopt harness and streaming evaluator.

| File | What it is |
|---|---|
| `submission.py` | The model. Features, context tracker, training, and the `Solver` Codabench loads. This plus `weights.joblib` is your ZIP. |
| `validate.py` | Local cross-validation that mimics sealed scoring: unseen-sleeper score, seen-sleeper score, and their average. Compares model variants so you can see where the signal comes from. |
| `smoke_test.py` | End-to-end check on synthetic "falling asleep" data. Runs in under a minute, no download needed. |

## The model in brief

1. **Per-window features** (stateless, ~40 numbers). Band powers (delta, theta, alpha, sigma, beta, 30-45 Hz muscle), relative powers, spectral entropy, 95% edge frequency, theta/alpha and slow/fast ratios, line length. Each is averaged over the valid channels of a pair (posterior TP9/TP10, frontal AF7/AF8), so a dropped channel weakens the pair instead of breaking it. Plus eye-movement proxies (horizontal AF7-AF8 difference, frontal blink/large-deflection rate) and a valid-channel count.
2. **Context tracker** (causal memory). Elapsed time; running averages over 30 s, 2 min and 10 min; each feature's change relative to the first 3 minutes of the same night (a within-recording baseline, the ML equivalent of baseline-correcting each subject); and a short-vs-long trend. The same code runs at training and inference, so there is no train/test mismatch.
3. **Regressor.** scikit-learn `HistGradientBoostingRegressor` with absolute-error loss and per-window weights chosen so the training loss **equals W-bMAE** (bins 10/5/3/1, recordings weighted equally). It handles missing values (NaN) natively, which is how dropout is represented.

Only numpy, scipy and scikit-learn are used. All ship in the Codabench image, which installs nothing at evaluation time.

## Steps

Run everything from the root of a clone of
`https://github.com/neural-interfaces26/2026-competition`.

```bash
# 0. One-time setup
benchopt install tracks/sleep_onset --config tracks/sleep_onset/training.yml -y
benchopt prepare tracks/sleep_onset --config tracks/sleep_onset/training.yml   # ~1.1 GB download

# 1. Check the pipeline (synthetic data, ~1 min)
python /path/to/smoke_test.py

# 2. Train on the public Muse data and export a submission folder
cp /path/to/submission.py tracks/sleep_onset/solvers/physio_gbm.py
benchopt run tracks/sleep_onset --config tracks/sleep_onset/training.yml -s Physio-GBM
#    -> tracks/sleep_onset/outputs/Physio-GBM/{submission.py, weights.joblib}
#    -> feature_table.npz in the current folder (for step 3; NOT for the ZIP)

# 3. Experiment: seen/unseen cross-validation on the cached features
python /path/to/validate.py --table feature_table.npz --quick   # fast pass
python /path/to/validate.py --table feature_table.npz           # full

# 4. Re-run inference-only from the exported folder, exactly as Codabench will
D=tracks/sleep_onset/outputs/Physio-GBM
COMPET_SUBMISSION_DIR=$D benchopt run tracks/sleep_onset -d Interaxon2026Muse -s $D/submission.py

# 5. Package: files at the ZIP root, nothing else
zip -j my_submission.zip $D/submission.py $D/weights.joblib
```

Step 3 recomputes nothing: features are cached once in step 2. If you change
the feature code, rerun step 2 to rebuild the cache.

## Before you spend a sealed submission

Sealed submissions are capped at 1 per day and 5 total, and their error logs are hidden. So a crash costs you a slot and you won't see why.

- **Match the scikit-learn version.** `weights.joblib` is a pickle, and pickles can break across scikit-learn versions. The image (`tools/Dockerfile`, Python 3.12) installs scikit-learn unpinned from `requirements.txt`, so it gets whatever was current when the image was built. Train with a recent scikit-learn on Python 3.12, and confirm the exact version on Discord before your first sealed upload.
- **Always do step 4** on the exact folder you will zip.
- **Watch the training log.** A line saying some recordings "don't tile 0, 5, 10 s" means onsets aren't what the code expects (units or gaps), which would make the elapsed-time features wrong. It should not appear on the Muse data.
- **Runtime is not a concern.** Inference measured about 5 ms per window, roughly 9 minutes for all 157 public hours, against the 80-minute limit.

## Where to take it next

`validate.py` prints an ablation table. Use it to decide what to try:

- **If `full` barely beats `now+elapsed`**, the context features aren't helping: try longer time constants or a slope (linear trend over the last N minutes) instead of EMAs.
- **If the unseen score is much worse than seen**, between-person differences dominate: lean harder on baseline-relative features and drop absolute power features.
- **Feature ideas with a physiological rationale:**
  - Spindle detection (sigma bursts 0.5–2 s long) rather than raw sigma power.
  - K-complex-like slow transients.
  - Alpha peak frequency and its slowing.
  - Slow-eye-movement detection on AF7–AF8 over longer buffers (the 5-s window limits resolution below about 0.4 Hz).
- **Model ideas:**
  - Predict in log-time (`log1p(seconds)`) and convert back.
  - A small GRU on top of the per-window features.
  - Average a few seeds for stability (also helps the ±2σ reproducibility audit).

## Caveats

- Tested on synthetic data and on the competition's `Simulated` dataset through the official harness. **Not yet run on the real Muse recordings**, which I couldn't download in my workspace. The first real run is where surprises would appear.
- Thresholds (flat < 0.5 µV, saturated > 1500 µV peak-to-peak, blink > 100 µV) are sensible defaults for raw Muse data, not tuned values. Check them against a few real recordings.
