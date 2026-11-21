# Nocturne: method description (Track 03, Sleep Onset)

Version of Nov 17, 2026 (compute section updated Nov 21). It describes the hc10cv submission (ten members) and
says how the earlier sealed submissions differ from it.

| Submission | Tag | Members | Sealed score |
| --- | --- | --- | --- |
| sealed-2, Nocturne | `sealed-2` | 5, full-night training | 37.16 (41.0 after the Nov 16 change) |
| sealed-3 | `sealed-3` | 7: 5 head-cut + 2 full-night CNNs | 34.75 |
| sealed-4 | `sealed-4` | the 5 head-cut members | 34.82 |
| sealed-5 | `sealed-5` | 10: sealed-3 + 3 GRUs trained with a feature-prediction loss | 34.46 |
| sealed-6, hc10cv | `sealed-6` | 10: as sealed-5, the feature GRUs with stream contrast, three with covariance inputs | 34.40 |

Each tag holds the exact code and configuration behind its weights.

## Summary

Nocturne predicts the seconds remaining until the first N2 epoch from each
5-s window of 4-channel Muse EEG. It is the plain mean of ten recurrent
models:

- six read physiological features computed from the signal;
- four read the raw signal through a small convolutional encoder.

Every model carries a GRU state through the recording. It uses only the
current and past windows of that recording, and the time elapsed since its
first delivered window.

The models are trained for the sealed protocol of Nov 16, in which each
stream starts minutes into the recording. Every training night is presented
with a random part of its beginning removed.

**Local cross-validation** (folds grouped by sleeper; test nights streamed
without their first 120 / 300 / 600 s):

| Cut | 120 s | 300 s | 600 s |
| --- | --- | --- | --- |
| W-bMAE, s | 36.27 | 33.52 | 33.29 |
| Unseen sleepers | 37.2 | 34.6 | 33.6 |
| Seen sleepers | 35.3 | 32.5 | 33.0 |

## Inputs

All inputs are computed causally from raw microvolts (TP9, AF7, AF8, TP10,
128 Hz). The stream is not filtered or scaled outside the model.

1. **Window features (40).**
   - Band powers (delta, theta, alpha, sigma, beta, 30-45 Hz), relative
     powers, spectral entropy, 95 % spectral edge, theta/alpha and slow/fast
     ratios, line length and amplitude.
   - Each averaged over the valid channels of the posterior pair (TP9, TP10)
     and of the frontal pair (AF7, AF8). A channel is invalid in a window if
     it is flat, saturated or non-finite.
   - Low-frequency power of AF7 - AF8 and of the frontal mean, rate of large
     frontal deflections, number of valid channels.
2. **Event features (41), from the last 30 s of signal** (shorter at the
   start of a stream).
   - On the fronto-mastoid derivations AF8 - TP9 and AF7 - TP10: band powers;
     spindle proxies (sigma power relative to broadband, burst count and
     duration); a theta-burst proxy; K-complex proxies (largest slow
     peak-to-peak, negative peak, sharpest slope); aperiodic slope and
     offset; alpha peak height and frequency.
   - Slow-eye-movement power of AF7 - AF8 at 0.1-0.5 Hz, and blink counts.
3. **Sleep-stage log-probabilities (5).** A small CNN pretrained on external
   polysomnography (see External data) classifies the current window of
   [AF8 - TP9, AF7 - TP10] into W, N1, N2, N3 and REM. It never saw Muse
   labels.
4. **Covariance features (70; members `dist256v`, `dist256L2v`, `dist384v`).**
   - For each of 7 bands (0.5-2, 2-4, 4-8, 8-12, 12-16, 16-30 and 30-45 Hz):
     the real part of the 4 x 4 cross-spectral matrix of the current window
     (Hann taper), shrunk towards a scaled identity (5 %).
   - Whitened with a fixed matrix per band: the inverse square root of the
     log-Euclidean mean of that band over all public windows. It is computed
     without labels, stored in weights.pt and is the same for every
     recording.
   - Mapped to the tangent space with the matrix logarithm: upper triangle,
     off-diagonals x sqrt(2), 10 numbers per band.
5. **Elapsed time.** Windows received so far x 5 s, as log(1 + t/60)/3 and
   t/1500.

Features 1-4 are scaled with a median and interquartile range fitted on the
training windows, clipped to +/-5, and missing values set to 0.

**Stream contrast (all six feature GRUs).** Each scaled feature is given
twice: as it is, and minus its exponential moving average over the stream
so far (time constant 24 windows, 2 min). The average starts at the first
delivered window, so it uses only the current recording's past.

## Models

| Member | Inputs | Network | Output |
| --- | --- | --- | --- |
| dist256v | 1-5 + contrast | GRU, 1 layer, hidden 256, dropout 0.35 | distribution |
| dist256L2v | 1-5 + contrast | GRU, 2 layers, hidden 256, dropout 0.35 | distribution |
| dist384v | 1-5 + contrast | GRU, 1 layer, hidden 384, dropout 0.4 | distribution |
| dist256nc | 1-3, 5 + contrast | as dist256v, trained with the prediction loss | distribution |
| dist256L2nc | 1-3, 5 + contrast | as dist256L2v, trained with the prediction loss | distribution |
| dist384nc | 1-3, 5 + contrast | as dist384v, trained with the prediction loss | distribution |
| cnn_hmc | raw [AF8 - TP9, AF7 - TP10] + elapsed time | CNN encoder (4 conv blocks, 64-d embedding) + GRU, hidden 64 | seconds |
| cnn_boas | raw [AF7 - TP9, AF8 - TP9] + elapsed time | same, different pretrained encoder | seconds |
| cnn_hmc_full | as cnn_hmc | as cnn_hmc, full-night training (sealed-2) | seconds |
| cnn_boas_full | as cnn_boas | as cnn_boas, full-night training (sealed-2) | seconds |

- **Distribution output.**
  - The feature GRUs output a 121-class distribution over the remaining time
    in 5-s steps (0, 5, ..., 595 s and "600 s or more"), trained with
    cross-entropy.
  - The prediction is the value that minimises the expected W-bMAE under
    that distribution. Each candidate remaining time implies an onset time,
    hence how many windows of the night fall in each metric bin and the
    weight of an error there; the minimiser is a weighted median.
- **Feature-prediction loss (`n` members, training only).** A linear head
  predicts the mean scaled features of the next 6 windows from the GRU
  state: smooth-L1 loss, weight 2. The head is not saved and not used at
  inference.
- **Raw-signal models.**
  - They output 600 x sigmoid. They are trained with an absolute-error loss
    whose per-window weights make it equal to W-bMAE on the training set.
  - The encoders start from pretrained weights and are fine-tuned at 0.3 x
    the learning rate.
  - In the head-cut CNNs, zero-padded windows are kept out of the encoder's
    batch normalisation during training, and an all-zero window gets a zero
    embedding at inference.
- **Auxiliary head.**
  - Every public recording file continues for 300 s after its `n2_onset`
    marker (60 windows; the official stream stops at onset).
    `Track3/build_full_table.py` reads the public files directly and keeps
    those windows for training.
  - Every member has a second output trained to say whether a window lies
    after the onset marker. Those windows have zero weight in the
    time-to-onset loss.
  - Neither the windows nor the second output is used at inference, and
    recording length is never an input.
- **Head-cut training (Nov 16 protocol).**
  - At every pass over the data, each training night loses its first
    U(0, 300) s (feature GRUs) or U(0, 600) s (head-cut CNNs), keeping at
    least 2 windows before onset.
  - Elapsed time and the stream contrast restart at the first kept window.
    The event features of the first five kept windows are recomputed from
    the shorter signal buffer a late-starting stream would have
    (`Track3/build_warm_table.py`). The CNNs' metric weights are recomputed
    for the windows that remain.
  - The cut range was fixed before any sealed result and not tuned to the
    leaderboard: in cross-validation, cut ranges of 0-5, 1-7, 3-5.5 and
    0-10 min give the same scores within 0.1 s.
- **Ensemble.** Each member is the mean of 3 seeds (0, 1, 2). The final
  prediction is the unweighted mean of the ten members, clipped to
  [0, 600] s.

**Training.**
- AdamW, learning rate 2e-3, weight decay 1e-2, cosine schedule, 20 epochs,
  gradient clipping at 1.0.
- Batches of 32 nights for the feature GRUs and 16 for the CNNs.
- All settings were chosen in sleeper-grouped cross-validation on cut
  streams and are fixed in `Track3/train_final.py`.
- The submitted weights are trained on all 540 public nights.

## What the model does not use

- No sleeper or recording identity, recording length or future endpoint.
- No statistic of a whole recording, in training or at inference. The
  covariance whitening matrices are fixed constants computed once from the
  public training windows, without labels. The stream contrast uses only
  the past of the current stream.
- No regularity of how recordings were annotated or packaged:
  - predictions are not snapped to the 30-s staging grid; the 5-s output
    grid of the feature GRUs is the window step;
  - no input can resolve the position within a 30-s epoch, since the
    elapsed-time inputs are smooth functions of t;
  - the length of the sealed head cut is neither known nor estimated by
    the model.
- The only non-EEG input is the time elapsed since the first delivered
  window, which the rules allow.

## External data

| Corpus | Licence | Use |
| --- | --- | --- |
| Haaglanden Medisch Centrum sleep staging database v1.1 (PhysioNet), 151 whole-night PSGs, AASM scoring | CC BY 4.0 | A window encoder pretrained on 5-class sleep staging from [F4-M1, E1-M2], the closest PSG matches to the Muse fronto-mastoid derivations. Used for the stage-probability features and as the initial encoder of the HMC CNNs |
| Bitbrain Open Access Sleep (BOAS), OpenNeuro ds005555 / NEMAR on005555, 128 nights from 108 adults, forehead headband recorded with PSG, stages by majority vote of 3 scorers | CC0 | A window encoder pretrained on 5-class sleep staging from the headband channels. Used as the initial encoder of the BOAS CNNs |

Neither corpus contributes onset streams or onset labels to the submitted
models. No other external data, pretrained model or foundation model is
used. The competition data is the public Muse release (NEMAR nm000287
v1.0.0); the sealed data was never accessed.

## Compute

Hardware: one desktop PC (Intel i9-14900KF, one NVIDIA RTX 3080 10 GB).

| Step | Time |
| --- | --- |
| Pretraining the HMC window encoder, 8 epochs | 80 s (measured, GPU) |
| Pretraining the BOAS window encoder, 8 epochs | 59 s (measured, GPU) |
| Muse feature tables and raw-window cache, 540 nights | 84 s (measured, 12 CPU processes) |
| Late-start event features (`build_warm_table.py`) | 415 s (measured, 14 CPU processes) |
| Covariance features (`build_cov_table.py`) | about 3 min (one CPU process) |
| Head-cut CNNs, 2 x 3 seeds | about 3 min (measured, GPU) |
| Full-night CNNs (from sealed-2), 2 x 3 seeds | about 2 min (GPU) |
| Six feature GRUs, 3 seeds each | 695 s (measured, 6 CPU processes) |
| Converting HMC and BOAS to 5-s windows | about 20 s and 50 s (measured on a MacBook, CPU) |
| Inference on Codabench | hc10cv (sealed-6) took 2210 s for the sealed set (sealed-3: 1748 s); 20-24 ms per window locally on one CPU thread |

**Final fit per submission** (540 public nights, 3 seeds per member; wall
time on the PC above, from the training logs; GRUs in parallel CPU processes,
CNNs on the GPU). Each later submission reuses the steps before it, so the
right-hand column is what that submission added.

| Submission | Trained for it | Added wall time |
| --- | --- | --- |
| sealed-1, Physio-GBM | Feature table, one gradient-boosting fit | 1.7 min (84 s features + 18 s fit, re-timed Nov 21; the original fit on a MacBook was not timed) |
| sealed-2, Nocturne | HMC and BOAS encoders; three full-night feature GRUs and two full-night CNNs | 12.9 min (139 s pretraining + 636 s fit) |
| sealed-3, hc7 | Late-start event features; five members retrained on head-cut nights (the two full-night CNNs reused) | 17.2 min (415 s + 614 s) |
| sealed-4, hc | Nothing new: the five head-cut members of sealed-3 | 0 |
| sealed-5, hc10 | Three feature GRUs with the feature-prediction loss | 10.9 min (655 s) |
| sealed-6, hc10cv | Covariance features; six feature GRUs with stream contrast (the four CNNs reused) | 14.6 min (about 180 s + 695 s) |

Rebuilding hc10cv from the raw data, only the steps its members need, in
sequence: about 29 min wall time, of which about 6 min on the GPU, and about
3 CPU-hours summed over processes (late-start event features 1.6, the six
GRUs 1.2).

**Development** (all cross-validation, sweeps and rejected experiments,
Nov 10-20, estimated from the logs, not metered): about 100-200 CPU-hours
and 10-20 GPU-hours (RTX 3080), plus a few hours on a MacBook before
Nov 13.

Model size: 62.3 MB of weights.

## Reproducibility

**Code.**
- `tracks/sleep_onset/solvers/nocturne.py`: inference, self-contained.
- `Track3/train_final.py --variant hc`: training.
- `Track3/package_final.py --pack hc10cv`: packaging and checks.
- `Track3/README.md`: the full sequence from raw data to the ZIP.

Seeds are fixed throughout.

**Determinism.**
- The six feature GRUs train on one CPU thread each and reproduce exactly.
- The CNN members train on a GPU; their cross-validation score varies by
  about 0.5 s per member between runs with the same seeds.
- The HMC encoder was pretrained on an Apple GPU, so retraining it on other
  hardware gives close but not identical weights. A rerun on the RTX 3080
  reached the same held-out staging accuracy (HMC 0.71, kappa 0.62; BOAS
  0.79, kappa 0.66).
