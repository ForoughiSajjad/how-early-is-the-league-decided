"""Walk-forward backtest: each season is predicted by models trained only on earlier seasons."""
import numpy as np
import pandas as pd

from .model import OutcomeModel, scores

DC_COLS = ["dc_pH", "dc_pD", "dc_pA"]
MKT_COLS = ["mkt_pH", "mkt_pD", "mkt_pA"]


def backtest(feats, test_seasons, train_years=6):
    """Per-season and overall scores for each approach."""
    rows = []
    preds = []
    for season in test_seasons:
        train = feats[(feats["Season"] < season) & (feats["Season"] >= season - train_years)]
        test = feats[(feats["Season"] == season)].dropna(subset=DC_COLS + MKT_COLS)
        if test.empty:
            continue
        approaches = {
            "base_rates": np.tile(train["FTR"].value_counts(normalize=True)[["H", "D", "A"]], (len(test), 1)),
            "dixon_coles": test[DC_COLS].to_numpy(),
            "ml_logreg": OutcomeModel("logreg").fit(train).predict_proba(test),
            "ml_gbm": OutcomeModel("gbm").fit(train).predict_proba(test),
            "ml_logreg+odds": OutcomeModel("logreg", use_market=True).fit(train).predict_proba(test),
            "bookmakers": test[MKT_COLS].to_numpy(),
        }
        for name, p in approaches.items():
            rows.append({"season": season, "model": name, "n": len(test), **scores(p, test["FTR"])})
            preds.append(pd.DataFrame(p, index=test.index, columns=["pH", "pD", "pA"]).assign(model=name))
    per_season = pd.DataFrame(rows)
    overall = (per_season.assign(**{c: per_season[c] * per_season["n"] for c in ("accuracy", "log_loss", "rps")})
               .groupby("model", sort=False)[["n", "accuracy", "log_loss", "rps"]].sum())
    overall[["accuracy", "log_loss", "rps"]] = overall[["accuracy", "log_loss", "rps"]].div(overall["n"], axis=0)
    return per_season, overall, pd.concat(preds)
