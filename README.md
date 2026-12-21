# How Early Is the League Decided? — code and data

Calibration of season-outcome forecasts (title, top 4, bottom 3) across 16 European football
divisions, 2012-13 to 2025-26, with every setting tuned on 2007-08 to 2011-12.

Authors: Sajjad Foroughi, Kambiz Razminia.

This repository contains the code and data for the paper *How Early Is the League Decided?
Calibration of Season-Outcome Forecasts Across 16 European Football Divisions* (under review).
See `CITATION.cff` for how to cite it.

## What is in this folder

| Folder / file | Contents |
|---|---|
| `season_study/` | All code for the paper; `season_study/README.md` documents every phase and result in detail |
| `season_study/data/` | The match dataset, tuned settings and all forecasts (so the analysis can be rerun without the long simulations) |
| `season_study/results/` | Every table (CSV) and figure (PNG) behind the paper |
| `predictor/` | Shared modelling code: Dixon-Coles model, market-implied ratings, simulation, data loaders. Also a Premier League match predictor (`predictor/README.md`) |
| `predictor/data/` | Cached raw downloads from football-data.co.uk (`leagues/`) and Understat xG (`xg/`) |
| `paper_experiments.py`, `paper_results/` | Earlier Premier League match study; Appendix A of the paper comes from it |

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

pyarrow 26 or newer is needed: the `*_nr.parquet` files were written with it.

Run every command from this folder (the one that contains `predictor/` and `season_study/`).

## Reproducing the paper

The results are already in `season_study/results/`. To recompute only the tables and figures
from the saved forecasts (minutes):

```bash
python season_study/analyse.py
python season_study/stakes.py
python season_study/recalibrate.py
python season_study/ml_recalibrate.py
python season_study/compare_stage1.py
python season_study/compare_stage2.py
python season_study/revision_checks.py      # tier tests, Shin-fix slopes, Holm across stages, PIT
python season_study/no_next_round.py        # robustness: no odds set after the cut-off
```

To rerun everything from the raw data, in order (under two hours on a 100-core machine; `POOL=<n>`
sets the workers of `run_forecasts.py` and `drift_ml.py`; the tuning scripts use 100, which also runs on
smaller machines, only slower):

```bash
python season_study/build_dataset.py            # dataset from the cached downloads
python season_study/tune.py                     # main settings, tuning seasons only
python season_study/run_forecasts.py            # five forecasters, test seasons
python season_study/run_forecasts.py --tuning   # same on the tuning seasons
python season_study/analyse.py                  # Sections 6-8
python season_study/stakes.py                   # Section 9: stakes and favourite bias
python season_study/tune_fix.py                 # Section 9: Shin + stretch fix
python season_study/run_forecasts.py --fix
python season_study/recalibrate.py              # Section 9: recalibration
python season_study/ml_recalibrate.py           # Appendix B
python season_study/tune_stage1.py              # Section 10, stage 1
python season_study/run_forecasts.py --stage1
python season_study/compare_stage1.py
python season_study/drift_ml.py                 # Section 10, learned drift
python season_study/tune_stage2.py              # Section 10, stage 2
python season_study/run_forecasts.py --stage2
python season_study/compare_stage2.py
python season_study/revision_checks.py
```

The robustness run without next-round odds (about 4 hours on 2 cores) writes its own `_nr` files:

```bash
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage1
NEXT_ROUND_ODDS=0 python season_study/drift_ml.py
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage2
python season_study/no_next_round.py
```

`POOL=<n>` sets the number of worker processes for these runs (default 100).

Random seeds are fixed, so the numbers in the paper are reproduced exactly.

## Data sources

- Results and betting odds: football-data.co.uk (https://www.football-data.co.uk/data.php)
- Expected goals (Premier League, Appendix A only): Understat, via the worldfootballR_data project

The raw data belong to their providers and are included only so the results can be reproduced;
see their sites for terms of use. The MIT licence in `LICENSE` covers the code.

## Citation

If you use this code, please cite the paper (details in `CITATION.cff`, updated on publication).
