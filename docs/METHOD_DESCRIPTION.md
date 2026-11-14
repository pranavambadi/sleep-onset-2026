# Nocturne: method description (Track 03, Sleep Onset)

Draft of Nov 14, 2026. Sealed score 37.16 (submitted Nov 13).

Code: tag `sealed-2` is the exact code and configuration behind the
submitted weights. To rebuild, use commit `ec1c3a5` or later: the rebuild
instructions in `Track3/README.md` at the tag list 10 pretraining epochs for
the two window encoders, where 8 were used. No code or weight differs.

## Summary

Nocturne predicts the seconds remaining until the first N2 epoch from each
5-s window of 4-channel Muse EEG. It is the plain mean of five recurrent
models. Three read hand-built physiological features and two read the raw
signal through a small convolutional encoder. Every model carries a GRU state
through the recording and uses only the current and past windows of that
recording, plus the time elapsed since its first window.

Local cross-validation with folds grouped by sleeper: W-bMAE 38.1 s
(unseen sleepers 38.8, seen sleepers 37.5).

## Inputs

All inputs are computed causally from raw microvolts (TP9, AF7, AF8, TP10,
128 Hz). There is no filtering or scaling of the stream outside the model.

1. **Window features (40).** Band powers (delta, theta, alpha, sigma, beta,
   30-45 Hz), relative powers, spectral entropy, 95% spectral edge,
   theta/alpha and slow/fast ratios, line length and amplitude, averaged over
   the valid channels of the posterior pair (TP9, TP10) and the frontal pair
   (AF7, AF8); low-frequency power of AF7 - AF8 and of the frontal mean;
   rate of large frontal deflections; number of valid channels. A channel is
   invalid in a window if it is flat, saturated or non-finite.
2. **Event features (41) from the last 30 s of signal.**
   On the fronto-mastoid derivations AF8 - TP9 and AF7 - TP10: band powers,
   spindle proxies (sigma power relative to broadband, burst count and
   duration), a theta-burst proxy, K-complex proxies (largest slow
   peak-to-peak, negative peak, sharpest slope), aperiodic slope and offset,
   alpha peak height and frequency. Slow-eye-movement power of AF7 - AF8 at
   0.1-0.5 Hz, and blink counts.
3. **Sleep-stage log-probabilities (5).** A small CNN pretrained on external
   polysomnography (see External data) classifies the current window of
   [AF8 - TP9, AF7 - TP10] into W, N1, N2, N3, REM. Its five
   log-probabilities are used as features. It never saw Muse labels.
4. **Elapsed time.** Windows received so far x 5 s, as log(1 + t/60)/3 and
   t/1500.

Features are scaled with a median and interquartile range fitted on training
windows, clipped to +/-5, and missing values are set to 0.

## Models

| Member | Input | Network | Output |
| --- | --- | --- | --- |
| dist256 | features 1-4 | GRU, 1 layer, hidden 256, dropout 0.35 | distribution |
| dist256L2 | features 1-4 | GRU, 2 layers, hidden 256, dropout 0.35 | distribution |
| dist384 | features 1-4 | GRU, 1 layer, hidden 384, dropout 0.4 | distribution |
| cnn_hmc | raw [AF8 - TP9, AF7 - TP10] + elapsed time | CNN encoder (4 conv blocks, 64-d embedding) + GRU, hidden 64 | seconds |
| cnn_boas | raw [AF7 - TP9, AF8 - TP9] + elapsed time | same, different pretrained encoder | seconds |

- **Distribution output.** The three feature GRUs output a 121-class
  distribution over the remaining time in 5-s steps (0, 5, ..., 595 s and
  "600 s or more"), trained with cross-entropy. The prediction is the value
  that minimises the expected W-bMAE under that distribution: each candidate
  remaining time implies an onset time, hence the number of windows of that
  night in each metric bin and the weight of an error; the minimiser is a
  weighted median.
- **Raw-signal models.** The CNN members output 600 x sigmoid and are
  trained with an absolute-error loss whose per-window weights make it equal
  to W-bMAE on the training set. The encoders start from pretrained weights
  and are fine-tuned at 0.3 x the learning rate.
- **Auxiliary head.** Every public recording file continues for 300 s after
  its `n2_onset` marker (60 windows per night; the official stream stops at
  onset). `Track3/build_full_table.py` reads the public files directly and
  keeps those windows for training. All five members have a second output
  trained to say whether a window lies after the onset marker. Those windows
  have zero weight in the time-to-onset loss, and neither they nor the
  second output are used at inference. Recording length is never an input.
  In cross-validation this auxiliary task improves the main feature GRU
  from 40.4 to 39.1.
- **Ensemble.** Each member is the mean of 3 seeds (0, 1, 2). The final
  prediction is the unweighted mean of the five members, clipped to
  [0, 600] s.

Training: AdamW, learning rate 2e-3, weight decay 1e-2, cosine schedule,
20 epochs, gradient clipping at 1.0; batch 32 nights for the feature GRUs and
16 for the CNN members. All settings were chosen in sleeper-grouped
cross-validation and are fixed in `Track3/train_final.py`. The submitted
weights are trained on all 540 public nights.

## What the model does not use

- No sleeper or recording identity, recording length or future endpoint.
- No statistic of a whole recording, in training or inference.
- No regularity of how recordings were annotated or packaged. Predictions
  are not snapped to the 30-s staging grid; the 5-s output grid of the
  feature GRUs is the window step.
- The only non-EEG input is the time elapsed since the first window of the
  recording, which the rules allow.

## External data

| Corpus | Licence | Use |
| --- | --- | --- |
| Haaglanden Medisch Centrum sleep staging database v1.1 (PhysioNet), 151 whole-night PSGs, AASM scoring | CC BY 4.0 | Pretraining a window encoder on 5-class sleep staging from [F4-M1, E1-M2], the closest PSG matches to the Muse fronto-mastoid derivations. Used as the stage-probability features and as the initial encoder of cnn_hmc |
| Bitbrain Open Access Sleep (BOAS), OpenNeuro ds005555 / NEMAR on005555, 128 nights from 108 adults, forehead headband recorded with PSG, stages by majority vote of 3 scorers | CC0 | Pretraining a window encoder on 5-class sleep staging from the headband channels. Used as the initial encoder of cnn_boas |

Neither corpus contributes onset streams or onset labels. No other external
data, pretrained model or foundation model is used. The competition data is
the public Muse release (NEMAR nm000287 v1.0.0); the sealed data was never
accessed.

## Compute

Hardware: one desktop PC (Intel i9-14900KF, one NVIDIA RTX 3080 10 GB).

| Step | Measured or estimated |
| --- | --- |
| Pretraining the HMC window encoder, 8 epochs | 80 s (measured, GPU) |
| Pretraining the BOAS window encoder, 8 epochs | 59 s (measured, GPU) |
| Muse feature tables and raw-window cache, 540 nights | 84 s (measured, 12 CPU processes) |
| Final training of the five members, 3 seeds each | 11 min (measured, GPU + 3 CPU processes) |
| Converting HMC to 5-s windows | about 20 s (measured on a MacBook, CPU) |
| Converting BOAS to 5-s windows | about 50 s (measured on a MacBook, CPU) |
| Stage-probability columns (`pretrain_psg_seq.py`) | not timed; a few minutes of GPU |
| Inference on Codabench | 1960 s for the sealed set (14 ms per window locally on one CPU thread; no GPU needed) |

In total well under one GPU-hour.

Model size: 29.6 MB of weights in total.

## Reproducibility

Code: `tracks/sleep_onset/solvers/nocturne.py` (inference, self-contained),
`Track3/train_final.py` (training), `Track3/package_final.py` (packaging and
checks). The full sequence from raw data to the submitted ZIP is in
`Track3/README.md`. Seeds are fixed throughout.

The three feature GRUs train on one CPU thread and reproduce exactly. The two
CNN members train on a GPU and their cross-validation score varies by about
0.5 s per member between runs with the same seeds. The HMC encoder was
pretrained on an Apple GPU, so retraining it on other hardware gives close
but not identical weights: a rerun on the RTX 3080 reached the same held-out
staging accuracy (HMC 0.71, kappa 0.62; BOAS 0.79, kappa 0.66).
