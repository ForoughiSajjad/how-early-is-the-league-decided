# Season-outcome study

Working title: *How early is the league decided? Calibration of season-outcome forecasts
across European football divisions.*

## Phase 1: data (done)

```bash
python season_study/build_dataset.py
```

Downloads every division-season from football-data.co.uk (cached in `predictor/data/leagues/`)
and writes `season_study/data/`:

- `matches.csv`: every match of every complete division-season, with pre-match and closing
  market probabilities (overround removed by normalisation).
- `coverage.csv`: one row per division-season with the checks below.

**Divisions (16):** England 1-5 (E0, E1, E2, E3, EC), Germany 1-2, Spain 1-2, Italy 1-2,
France 1-2, Netherlands, Portugal, Turkey. All play a plain double round robin, so the final table
is decided by the league matches alone. Scotland, Belgium and Greece are left out because a split
or a championship play-off decides their final standings.

**Seasons:** 2005-06 to 2025-26. A division-season is kept only if every pair of teams met exactly
once each way. That gives 322 kept and 14 left out: 7 cut short in 2019-20 or 2020-21 by COVID, and
7 with matches missing from the source.

| Period | Division-seasons | Matches | Pre-match odds | Closing odds |
|---|---|---|---|---|
| Tuning, 2005-06 to 2011-12 | 107 | 43,674 | 99.9% | none |
| Test, 2012-13 to 2025-26 | 215 | 87,000 | 99.9% | 99.9% |

**Outcomes** are defined by position in the table built from results: 1st, top 4, bottom 3.
This keeps leagues with promotion or relegation play-offs comparable. Points deductions are not in the
source, so the "true" table is the results table. That is a stated limitation, and it applies equally to
every forecaster.

Team names are consistent across divisions of the same country. That will let ratings for promoted
teams use their results in the division below (phase 2).

## Phase 2: forecasters (done)

`season_study/forecasters.py` turns any cut-off in a division-season into final-position
probabilities (teams × positions) by simulating the remaining matches (100 rating draws × 50 seasons).

| Forecaster | Team strengths |
|---|---|
| `equal` | all teams equal (division's average goal rates and home advantage); only the current table matters |
| `results` | Dixon-Coles from results, fixed |
| `results_u` | the same, redrawn per batch from the Laplace approximation of the rating uncertainty |
| `market` | Dixon-Coles fitted on goal rates implied by closing odds (pre-match odds before 2012-13), incl. the next round's odds |
| `market_u` | the same, with rating uncertainty |

Ratings are fitted on all divisions of a country together, so a promoted team starts from its
results in the division below. Cut-offs are 0, 1/8, …, 7/8 of the season's matches.

```bash
python season_study/tune.py
```

chooses every setting on the 76 tuning division-seasons from 2007-08 to 2011-12 and writes
`data/settings.json`:

| Setting | Results ratings | Market ratings | Chosen by |
|---|---|---|---|
| Time decay ξ (half-life) | 0.0019 (~1 year) | 0.04 (~17 days) | match RPS |
| Ridge | 0.5 | 0.001 | match RPS |
| Uncertainty scale | 1.5 | 0.1 | ranked probability score of final positions |

Full grids are in `data/tuning_ratings.csv` and `data/tuning_uncertainty.csv`.

## Phase 3: forecasts (done)

```bash
python season_study/run_forecasts.py
```

Runs all five forecasters at the eight cut-offs of each of the 215 test division-seasons
(2012-13 to 2025-26): 1,720 forecasts, about 2½ minutes on 100 cores. Writes
`data/forecasts.parquet` with 176,200 rows, one per division-season, cut-off, forecaster and team.
Each row holds the probability of every final position (`p1`, `p2`, …), the expected points,
points and position at the cut-off, and the actual final position and points. Seeds are fixed,
so reruns give the same numbers.

## Phase 4: analysis (done)

```bash
python season_study/analyse.py
```

Writes `season_study/results/`: `scores.csv`, `significance.csv` (bootstrap over division-seasons,
Holm-corrected), `calibration_slopes.csv`, `reliability.csv` (isotonic curves and the Brier
miscalibration term), `skill_by_division_type.csv`, and figures `fig1`–`fig4`.
The smallest p-value the bootstrap can show is 1/10,000, which becomes 0.024 after Holm
correction over 240 tests.

## Late-season title underconfidence: investigation

`season_study/stakes.py` (outputs `results/stakes_*.csv`). Late in the season every forecaster's title
probabilities are too cautious (recalibration slope about 1.3 at 3/4 and 7/8 of the season).

| Test (last quarter of the season, closing odds as benchmark) | Effect, points per match | p |
|---|---|---|
| Opponent has nothing at stake vs something, same odds (title-race sides) | +0.04 | 0.34 |
| Same, all sides | between −0.02 and +0.04 | > 0.28 |
| Title-race side vs other sides, same odds | +0.04 | 0.02 (one test, no correction) |
| Heavy favourites (over 2.0 expected points) vs closing odds | +0.06 | (all season: +0.08 early, +0.05 mid) |

Reading: an opponent's lack of motivation is priced by the market. The main pattern is a
favourite-longshot bias that holds all season: big favourites beat their normalised closing odds by
about 0.05–0.08 points per match. Early in the season it is hidden by uncertainty about team strength.
Late in the season it builds up over the remaining matches, so leaders win more often than simulated.
Title contenders may get a small extra boost on top (+0.04, not robust to multiple testing).

### Testing a fix: Shin odds and stretched ratings

`season_study/tune_fix.py` chooses, on the tuning seasons only, how to remove the margin from the odds
(plain or Shin) and a stretch factor for rating gaps. It picks Shin with stretch 1.05 for market ratings
and no stretch (1.0) for results ratings, and writes `data/settings_fix.json`.
`python season_study/run_forecasts.py --fix` reruns the market forecasters with it
(`data/forecasts_fix.parquet`).

Result: the fix barely moves the late-season title calibration (slope 1.22 → 1.17 at 3/4 of the season,
1.30 → 1.26 at 7/8). Before the season it makes the market forecasts overconfident and significantly
worse (RPS +0.0018). The favourite bias in single-match odds is real, but it does not explain the
late-season title underconfidence. The main analysis keeps the original settings (`data/settings.json`).

### Recalibration learned on the tuning seasons

```bash
python season_study/run_forecasts.py --tuning   # forecasts for 2007-08 to 2011-12
python season_study/recalibrate.py
```

A logistic recalibration (logit q = a + b·logit p) per forecaster, cut-off and event is learned on the
76 tuning division-seasons and applied to the 215 test division-seasons, renormalised within each league
(one champion, four top-4 places, three bottom-3 places). Outputs: `results/recalibration_*.csv`,
`results/fig5_recalibration.png`.

- **The late-season title effect replicates.** On 2007-08 to 2011-12, a period not used for the first finding,
  the fitted slope for P(title) at 3/4 and 7/8 of the season is 1.4–1.6 for every forecaster.
- **Recalibration fixes it on the test seasons** (results + uncertainty, 3/4: slope 1.39 → 0.99; 7/8: 1.36 → 0.93),
  but the score gain is small (Brier 3–6% better) and not significant after Holm correction, because
  few titles are still open that late.
- **It never makes a forecast significantly worse.** It significantly improves forecasts without rating uncertainty
  before the season (bottom 3 and top 4: Brier 3–6% better, log score 5–10%) and the equal-strength baseline.
  For the forecasters with uncertainty it adds little: they are already close to calibrated.

### Machine-learning recalibration (season by season)

```bash
python season_study/ml_recalibrate.py   # needs forecasts.parquet and forecasts_tuning.parquet
```

Does a flexible learned correction find miscalibration the simulation misses? For each test season,
every correction is trained only on earlier seasons (expanding window from 2007-08: 76 division-seasons
for 2012-13, 276 for 2025-26). Corrections of `results_u` and `market_u`:

- `logistic`: logit q = a + b·logit p per cut-off and event, refitted every season
- `gbm_base`: gradient boosting (scikit-learn `HistGradientBoostingClassifier`) on logit p, share of the season, tier, division size
- `gbm_state`: plus the table: points gap to the line that decides the event / points still available, position, points left, expected points to come
- `gbm_table`: plus the other forecaster's probability (results vs market)

Boosting is monotone in logit p, with fixed settings (300 trees, depth 3, learning rate 0.03, 200 rows per leaf).
Outputs: `results/ml_recalibration_{scores,tests,pooled,slopes}.csv`, `results/fig6_ml_recalibration.png`,
`results/ml_recalibration_log.txt`. Formal tests are pooled over cut-offs (78 tests, Holm); the per-cut-off
cells (576 tests) cannot reach Holm significance with 10,000 bootstrap draws and are descriptive.

- **The table adds nothing.** `gbm_state` never beats `logistic`; for market ratings it is slightly worse
  (bottom 3: +0.4% Brier, Holm p = 0.04). All corrections bring the late title slope to about 1, without a significant score gain.
- **The only gain is learning to use the market.** Adding the market probability improves results ratings by
  5–7% (Holm p = 0.008), but the result equals the market forecaster alone (−0.3% to +0.1%, n.s.).

### Stage 1: better pre-season information and a results / market blend

```bash
python season_study/tune_stage1.py            # tuning seasons only -> data/settings_stage1.json
python season_study/run_forecasts.py --stage1 # test seasons -> data/forecasts_stage1.parquet
python season_study/compare_stage1.py         # results/stage1_*.csv, fig7_stage1.png
```

Suggested by the expert panel (statistics, ML, data science): the gains are in the information that goes
into the ratings, not in post-processing. Three changes, all tuned on 2007-08 to 2011-12:

| Change | Tuned value |
|---|---|
| Off-season carry-over: decay runs on in-season days (`ActiveDate`); each summer keeps a share `carry` of a match's weight. Before, a 17-day half-life on calendar days left last season's odds about 2% weight after the break | market carry 0.1, results carry 0.75 |
| Teams new to the data start from the mean rating of the teams they replace (bottom of last season's table), plus a shift in strength; teams with no games get rating spread | results shift +0.3, sd 0.15; market: no change chosen |
| Blend of ratings w·market + (1−w)·results, w per cut-off, top / lower divisions, with uncertainty | w = 0.6 / 0.5 before the season, 0.8–1.0 after |

Forecasters `results_s1`, `market_s1`, `blend_s1` (all with rating uncertainty). Results on the 215 test
division-seasons:

- **The blend improves pre-season forecasts significantly:** position RPS 2.0% better than `market_u`
  (Holm p = 0.022), 2.6% in top divisions and 0.8% in lower ones. From 1/8 of the season on it equals the market forecaster.
- **Carry-over alone gives a small, non-significant gain** for market ratings before the season (RPS −0.35%),
  but fixes their pre-season bottom-3 calibration (slope 0.79 → 0.93).
- **Priors for new teams change nothing measurable** (results ratings, RPS ±0.0%).
- Pooled over all cut-offs, no stage-1 change is significant (blend vs `market_u`: −0.39%, Holm p = 0.06): the gain is pre-season only.

### Stage 2: team strength drifts during the season

```bash
python season_study/drift_ml.py               # ratings at every cut-off, drift models, data/drift_paths.parquet
python season_study/tune_stage2.py            # tuning seasons -> data/settings_stage2.json
python season_study/run_forecasts.py --stage2 # test seasons -> data/forecasts_stage2.parquet
python season_study/compare_stage2.py         # results/stage2_*.csv, fig8_stage2.png
```

The stage-1 forecasters hold each team's strength fixed for the rest of the season (plus static
rating uncertainty). Stage 2 lets it move from round to round in the simulation:

- **2a, random walk** (`results_rw`, `market_rw`, `blend_rw`): strength (attack − defence) takes a random
  step each future round. Step sd and static scale tuned together on 2007–11 by position RPS:
  results 0.08 per round with scale 0.75 (was 1.5), market 0.06 with 0.1, blend 0.045 with 0.5.
- **2b, learned drift** (`market_ml`): `drift_ml.py` fits stage-1 ratings at every cut-off and at the
  end of every season from 2007-08, and learns the change in each team's market strength from a cut-off
  to every later point (215,000 rows), with gradient boosting for the mean and for the variance.
  Models are trained season by season on earlier seasons only. The simulation uses the predicted mean and
  variance for every future round, with no static rating uncertainty; the variance is multiplied by 3,
  tuned on 2009–11 (the learned variance of market moves understates the uncertainty in true strength).

**Native test** (2012–2025, Gaussian log score of the change in market strength): boosting beats a random
walk by 8% in squared error and 0.072 nats in log score, and a linear model by 4% (Holm p < 0.001 for all).
Most useful inputs: current strength (strong teams fall back), the results − market gap (market ratings
move towards results ratings), points per game.

**Season forecasts** (215 test division-seasons, Holm):

| Comparison | Position RPS, pooled | Before the season |
|---|---|---|
| `market_ml` vs `market_u` (original best) | −0.56%, p = 0.007 | −2.44%* |
| `market_ml` vs `market_s1` | −0.41%, p = 0.007 | −2.09%* |
| `market_ml` vs `market_rw` | −0.24%, n.s. | −1.56%* |
| `results_rw` vs `results_s1` | −0.30%, p = 0.004 (title Brier −1.1%, log −1.7%) | −0.29% |
| `blend_rw` vs `market_u` | −0.53%, p = 0.002 | −2.29%* |
| `market_ml` vs `blend_rw` | −0.04%, n.s. | −0.15% |

- The learned drift is the best single forecaster, significantly better than the original market forecaster
  over the whole season. It matches the hand-tuned blend: it learns from the results − market gap where
  market ratings will go, which is what the blend does by hand.
- Random-walk drift helps results ratings at every cut-off (significant at 1/2 and 5/8) and lets their static
  uncertainty scale fall from 1.5 to 0.75.
- **Drift does not explain the late-season title underconfidence**: title slopes at 3/4 stay at 1.23–1.32.

## Revision before submission

```bash
python season_study/revision_checks.py      # tier tests, Shin-fix slopes, Holm across stages, PIT check
```

**Robustness: no odds set after the cut-off** (reviewer request). The market forecasters normally also fit the
closing odds of the next n/2 matches. With `NEXT_ROUND_ODDS=0` they use only the odds of matches already
played; every output then gets an `_nr` suffix, so the main results are untouched (about 4 hours on 2 cores):

```bash
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage1
NEXT_ROUND_ODDS=0 python season_study/drift_ml.py
NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage2
python season_study/no_next_round.py         # results/revision_no_next_round*.csv
```

`POOL=<n>` sets the number of worker processes (default 100).
