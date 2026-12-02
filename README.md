# Sleep onset from a four-channel headband (Track 3, EEG/EMG Foundation Challenge 2026)

My entry to Track 3 (Sleep Onset) of the EEG/EMG Foundation Challenge 2026.
Every 5 s the model reads one window of four-channel home Muse EEG (TP9, AF7,
AF8, TP10) and predicts the seconds left until the first N2 epoch.

Best sealed score: **34.40 s** W-bMAE (sealed-6, `hc10cv`: a blend of
distributional feature GRUs and CNN + GRU members, trained on nights with the
opening minutes removed). Constant-prediction baseline: 60.7 s.

## What is here

- `docs/METHOD_DESCRIPTION.md`: the method, external data and compute.
- `docs/CHANGELOG.md`: every experiment, its result and the command that
  produced it, newest first, including the ideas that did not work.
- `Track3/`: training, validation, packaging and diagnostic tools;
  `Track3/README.md` gives the rebuild sequence for the submitted blend.
- `tracks/sleep_onset/solvers/`: the submitted solvers: `physio_gbm.py`
  (sealed-1), `nocturne.py` (sealed-2 to sealed-6), `physio_gru.py` (an
  earlier GRU).
- Tags `sealed-1` to `sealed-6`: the code behind each sealed submission.

## Running it

This repo holds only my own files. They run inside a checkout of the
organizers' benchmark (`neural-interfaces26/2026-competition`), which provides
`benchmark_utils/`, the Track 3 objective and the data loader. Copy `Track3/`
and the three solvers into that checkout at the same paths, install its
requirements, and run commands from its root as described in
`Track3/README.md`.

## Data

Nothing in this repo contains data, features or trained weights.

- Competition data: NEMAR `nm000287` (Interaxon Muse home recordings),
  CC BY-NC-SA 4.0. Download it from NEMAR; it is not redistributed here.
- External corpora used for pretraining: HMC (CC BY 4.0) and BOAS (CC0).
  Sleep-EDF (ODC-By) was tested and not used in the submissions.

## Notes

Developed with Claude Code as a coding assistant (see the commit trailers).

## Licence

Code and documentation in this repo: MIT (see `LICENSE`). The licence does
not cover the competition data or the external corpora, which keep their
own licences.
