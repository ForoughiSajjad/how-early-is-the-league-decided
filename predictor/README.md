# Premier League predictor

Run from the project folder (the folder that contains `predictor/`):

```bash
python -m predictor predict                                # upcoming fixtures
python -m predictor predict --home Arsenal --away Chelsea  # one match
python -m predictor ratings                                # team attack/defence
python -m predictor simulate                               # rest-of-season table
python -m predictor backtest                               # accuracy by season
```

Data downloads automatically from football-data.co.uk into `predictor/data/`
(the current season is refreshed every run). xG for 2014-15 to 2024-25 comes from Understat
shot data, stored in `predictor/data/xg/understat_epl_matches.csv`; 2025-26 is missing
(only 40 matches) and 2026-27 xG comes from football-data.co.uk. Results go to `predictor/output/`.

## How it works

1. **Dixon-Coles** (`dixon_coles.py`): each team has an attack and a defence rating, plus
   home advantage. Older matches count less (half-life about a year). Ratings are fitted
   half on goals and half on expected goals (xG) wherever xG is known (`xg.py`). It gives a full
   scoreline probability table, so H/D/A, expected goals, over 2.5 and both-teams-to-score.
2. **Features** (`features.py`): Elo rating gap, recent form (goals, shots on target, points),
   rest days and the Dixon-Coles probabilities. All computed only from earlier matches.
3. **Outcome model** (`model.py`): logistic regression on those features, optionally with
   the bookmaker odds as extra inputs.
4. **Backtest** (`backtest.py`): every season from 2018 is predicted by models trained
   only on the 6 seasons before it. Dixon-Coles is refitted every week.

## Backtest, 2018-19 to 2026-27 so far (3,140 matches)

| Model | Accuracy | Log-loss | RPS |
|---|---|---|---|
| Historical H/D/A rates | 43.9% | 1.068 | 0.234 |
| Dixon-Coles (goals + xG) | 54.0% | 0.971 | 0.200 |
| Logistic regression | 53.1% | 0.973 | 0.200 |
| Gradient boosting | 51.2% | 1.008 | 0.207 |
| Logistic regression + odds | 53.9% | 0.966 | 0.198 |
| Bookmaker average odds | 54.8% | 0.960 | 0.197 |

Adding xG improved Dixon-Coles from RPS 0.2013 to 0.2003; the models that use odds did not change.
Lower log-loss and RPS are better. Bookmakers are the bar to beat; anything far above ~55%
accuracy on Premier League results usually means future information leaked in.
