"""Experiments for the paper: last five Premier League seasons + 2026-27 projection.

    python paper_experiments.py

Writes everything to paper_results/.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from predictor.backtest import backtest
from predictor.data import current_season_start, load_results
from predictor.dixon_coles import DixonColes
from predictor.features import build_features
from predictor.market import add_market_rates, market_dc
from predictor.model import compare, rps_each
from predictor.simulate import league_table, simulate_season

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "paper_results"
SEASONS = list(range(current_season_start() - 5, current_season_start()))  # last five finished
NOW = current_season_start()
TRAIN_YEARS = 6
CHECKPOINTS = {"pre-season": 0, "after 10 rounds": 100, "after 19 rounds": 190}
N_SIMS = 10000
# (model A, model B) pairs tested for a difference in mean per-match loss
COMPARISONS = [
    ("ml_logreg+odds", "bookmakers"),
    ("dixon_coles", "bookmakers"),
    ("ml_logreg", "dixon_coles"),
    ("ml_logreg+odds", "ml_logreg"),
    ("dixon_coles", "dixon_coles (goals only)"),
    ("ml_logreg", "ml_logreg (goals only)"),
    ("ml_logreg+odds", "ml_logreg+odds (goals only)"),
]


def label(year):
    return f"{year}-{(year + 1) % 100:02d}"


def export_data(results):
    cols = ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
            "HS", "AS", "HST", "AST", "mkt_pH", "mkt_pD", "mkt_pA"]
    five = results[results["Season"].isin(SEASONS)][cols].assign(Season=lambda d: d["Season"].map(label))
    five.to_csv(OUT / f"premier_league_{label(SEASONS[0])}_to_{label(SEASONS[-1])}.csv", index=False)
    summary = five.groupby("Season").agg(
        matches=("FTR", "size"),
        home_win=("FTR", lambda s: (s == "H").mean()),
        draw=("FTR", lambda s: (s == "D").mean()),
        away_win=("FTR", lambda s: (s == "A").mean()),
        goals_per_match=("FTHG", lambda s: (s + five.loc[s.index, "FTAG"]).mean()),
    )
    return summary


def calibration(preds, results, model, bins=10):
    p = preds[preds["model"] == model]
    y = results.loc[p.index, "FTR"]
    rows = []
    for col, outcome in (("pH", "H"), ("pD", "D"), ("pA", "A")):
        b = pd.cut(p[col], np.linspace(0, 1, bins + 1))
        g = pd.DataFrame({"pred": p[col], "hit": (y == outcome).astype(float), "bin": b}).groupby("bin", observed=True)
        for _, grp in g:
            if len(grp) >= 20:
                rows.append({"outcome": outcome, "predicted": grp["pred"].mean(),
                             "observed": grp["hit"].mean(), "n": len(grp)})
    return pd.DataFrame(rows)


def significance(preds, results):
    """Paired tests of per-match RPS and log-loss, standard errors clustered by match week."""
    y = results.loc[preds.index.unique(), "FTR"]
    week = results.loc[y.index, "Date"].dt.to_period("W").astype(str)
    loss = {}
    for name, p in preds.groupby("model"):
        probs = p.loc[y.index, ["pH", "pD", "pA"]].to_numpy()
        hit = probs[np.arange(len(y)), y.map({"H": 0, "D": 1, "A": 2}).to_numpy()]
        loss[name] = {"rps": rps_each(probs, y), "log_loss": -np.log(np.clip(hit, 1e-12, 1))}
    rows = []
    for a, b in COMPARISONS:
        for metric in ("rps", "log_loss"):
            rows.append({"model_a": a, "model_b": b, "metric": metric,
                         **compare(loss[a][metric], loss[b][metric], week)})
    return pd.DataFrame(rows)


def table_backtest(results):
    """Predict each past season's final table from three points in the season."""
    rows, detail = [], []
    for season in SEASONS:
        games = results[results["Season"] == season].reset_index(drop=True)
        teams = sorted(set(games["HomeTeam"]))
        final = league_table(games, teams)
        final_pos = pd.Series(np.arange(1, 21), index=final.index)
        prev = results[results["Season"] == season - 1]
        prev_pos = pd.Series(np.arange(1, len(prev_tab := league_table(prev)) + 1), index=prev_tab.index)
        for name, n_played in CHECKPOINTS.items():
            played = games.iloc[:n_played]
            ref = games["Date"].iloc[n_played] if n_played else games["Date"].iloc[0]
            dc = DixonColes().fit(results, ref)
            sim, _ = simulate_season(dc, played, n_sims=N_SIMS, teams=teams)
            pred_pos = sim["exp_pos"].rank(method="first")
            # same simulation, but team ratings implied by the betting odds up to the next round
            mdc = market_dc(results, ref, games.iloc[n_played:n_played + 10])
            msim, _ = simulate_season(mdc, played, n_sims=N_SIMS, teams=teams)
            mkt_pos = msim["exp_pos"].rank(method="first")
            # naive baseline: current table, or last season's table (promoted teams last) pre-season
            if n_played:
                naive = pd.Series(np.arange(1, 21), index=league_table(played, teams).index)
            else:
                naive = prev_pos.reindex(teams).fillna(99).rank(method="first")
            champ = final.index[0]
            relegated = list(final.index[-3:])
            rows.append({
                "season": label(season), "checkpoint": name,
                "spearman_model": spearmanr(pred_pos[teams], final_pos[teams]).statistic,
                "spearman_naive": spearmanr(naive[teams], final_pos[teams]).statistic,
                "spearman_market": spearmanr(mkt_pos[teams], final_pos[teams]).statistic,
                "points_mae": (sim["exp_pts"] - final["pts"].reindex(sim.index)).abs().mean(),
                "points_mae_market": (msim["exp_pts"] - final["pts"].reindex(msim.index)).abs().mean(),
                "champion": champ,
                "p_title_champion": sim.loc[champ, "p_title"],
                "p_title_champion_market": msim.loc[champ, "p_title"],
                "model_favourite": sim["p_title"].idxmax(),
                "market_favourite": msim["p_title"].idxmax(),
                "relegated_in_model_bottom3": len(set(relegated) & set(sim.index[-3:])),
                "relegated_in_market_bottom3": len(set(relegated) & set(msim.index[-3:])),
                "mean_p_relegated_of_relegated": sim.loc[relegated, "p_relegated"].mean(),
            })
            for t in teams:
                detail.append({"season": label(season), "checkpoint": name, "team": t,
                               "pred_pos": pred_pos[t], "exp_pts": sim.loc[t, "exp_pts"],
                               "final_pos": final_pos[t], "final_pts": final.loc[t, "pts"],
                               "p_title": sim.loc[t, "p_title"], "p_relegated": sim.loc[t, "p_relegated"],
                               "mkt_pred_pos": mkt_pos[t], "mkt_exp_pts": msim.loc[t, "exp_pts"]})
    return pd.DataFrame(rows), pd.DataFrame(detail)


def main():
    OUT.mkdir(exist_ok=True)
    results = load_results(first_season=SEASONS[0] - TRAIN_YEARS - 2)

    summary = export_data(results)
    summary.to_csv(OUT / "data_summary.csv")
    print(summary.round(3), "\n")

    feats = build_features(results, SEASONS[0] - TRAIN_YEARS)
    per_season, overall, preds = backtest(feats, SEASONS + [NOW], TRAIN_YEARS)
    per_season["season"] = per_season["season"].map(label)
    per_season.to_csv(OUT / "match_backtest_by_season.csv", index=False)
    finished = per_season[per_season["season"] != label(NOW)]
    five = finished.assign(**{c: finished[c] * finished["n"] for c in ("accuracy", "log_loss", "rps")}) \
        .groupby("model", sort=False)[["n", "accuracy", "log_loss", "rps"]].sum()
    five[["accuracy", "log_loss", "rps"]] = five[["accuracy", "log_loss", "rps"]].div(five["n"], axis=0)
    five.to_csv(OUT / "match_backtest_five_seasons.csv")
    print(five.round(4), "\n")
    print(per_season.pivot(index="season", columns="model", values="accuracy").round(3), "\n")

    pred_five = preds[results.loc[preds.index, "Season"].isin(SEASONS).to_numpy()]

    # the same backtest with Dixon-Coles fitted on goals only, to measure what xG adds
    feats_goals = build_features(results, SEASONS[0] - TRAIN_YEARS, dc_kwargs={"xg_weight": 0.0})
    _, overall_goals, preds_goals = backtest(feats_goals, SEASONS, TRAIN_YEARS)
    overall_goals.to_csv(OUT / "match_backtest_five_seasons_goals_only.csv")
    keep = ["dixon_coles", "ml_logreg", "ml_logreg+odds"]
    preds_goals = preds_goals[preds_goals["model"].isin(keep)]
    preds_goals = preds_goals.assign(model=preds_goals["model"] + " (goals only)")
    sig = significance(pd.concat([pred_five, preds_goals]), results)
    sig.to_csv(OUT / "significance.csv", index=False)
    print(sig.round(5).to_string(), "\n")
    calib = pd.concat([calibration(pred_five, results, m).assign(model=m)
                       for m in ("ml_logreg+odds", "dixon_coles")])
    calib.to_csv(OUT / "calibration.csv", index=False)
    joined = results.join(pred_five[pred_five["model"] == "ml_logreg+odds"], how="inner")
    pick = joined[["pH", "pD", "pA"]].to_numpy().argmax(1)
    print("draws predicted:", int((pick == 1).sum()), "of", len(joined),
          "| actual draws:", int((joined["FTR"] == "D").sum()), "\n")
    joined.to_csv(OUT / "match_predictions_five_seasons.csv", index=False)

    tables, detail = table_backtest(add_market_rates(results))
    tables.to_csv(OUT / "table_backtest.csv", index=False)
    detail.to_csv(OUT / "table_backtest_detail.csv", index=False)
    print(tables.round(3).to_string(), "\n")
    with pd.option_context("display.width", 250):
        print(tables.groupby("checkpoint", sort=False).mean(numeric_only=True).round(3).T, "\n")

    now = results[results["Season"] == NOW]
    dc = DixonColes().fit(results, results["Date"].max() + pd.Timedelta(days=1))
    proj, n_left = simulate_season(dc, now, n_sims=N_SIMS)
    proj.to_csv(OUT / f"projection_{label(NOW)}.csv")
    print(f"{label(NOW)}: {len(now)} played, {n_left} simulated")
    print(proj.round(3).to_string())
    json.dump({"matches_played_now": len(now), "last_result_date": str(results["Date"].max().date()),
               "home_adv": float(np.exp(dc.home_adv)), "rho": float(dc.rho)},
              open(OUT / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
