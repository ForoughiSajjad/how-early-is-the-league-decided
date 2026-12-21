"""Premier League predictor.

Run from the folder that contains `predictor/`:

    python -m predictor predict              # upcoming fixtures
    python -m predictor predict --home Arsenal --away Chelsea
    python -m predictor ratings              # current team strengths
    python -m predictor simulate             # rest-of-season table
    python -m predictor backtest             # how good is it, season by season
"""
import argparse
import math
import warnings
from pathlib import Path

import pandas as pd

from .backtest import backtest
from .data import current_season_start, load_fixtures, load_results
from .dixon_coles import DixonColes
from .features import build_features
from .model import OutcomeModel
from .simulate import simulate_season

TRAIN_YEARS = 6
OUT_DIR = Path(__file__).resolve().parent / "output"


def _fit_dc(results):
    return DixonColes().fit(results, results["Date"].max() + pd.Timedelta(days=1))


def cmd_predict(args):
    results = load_results(first_season=current_season_start() - TRAIN_YEARS - 2)
    if args.home:
        fixtures = pd.DataFrame({"Date": [results["Date"].max() + pd.Timedelta(days=1)],
                                 "HomeTeam": [args.home], "AwayTeam": [args.away],
                                 "mkt_pH": [float("nan")], "mkt_pD": [float("nan")], "mkt_pA": [float("nan")]})
        known = set(results["HomeTeam"])
        for t in (args.home, args.away):
            if t not in known:
                print(f"warning: '{t}' not in data; treated as a newly promoted team. Known: {sorted(known)}")
    else:
        fixtures = load_fixtures()
        if fixtures.empty:
            print("No upcoming Premier League fixtures published yet.")
            return

    start = current_season_start() - TRAIN_YEARS
    feats = build_features(results, start, fixtures)
    train, upcoming = feats.iloc[:-len(fixtures)], feats.iloc[-len(fixtures):]
    ml = OutcomeModel("logreg").fit(train).predict_proba(upcoming)
    has_odds = upcoming["mkt_pH"].notna().all()
    if has_odds:
        ml_odds = OutcomeModel("logreg", use_market=True).fit(train).predict_proba(upcoming)

    dc = _fit_dc(results)
    rows = []
    for k, m in enumerate(upcoming.itertuples(index=False)):
        p = dc.predict(m.HomeTeam, m.AwayTeam)
        final = ml_odds[k] if has_odds else ml[k]
        row = {
            "date": m.Date.date(), "match": f"{m.HomeTeam} v {m.AwayTeam}",
            "H": final[0], "D": final[1], "A": final[2],
            "pick": "HDA"[final.argmax()],
            "xG": f"{p['xG_home']:.2f}-{p['xG_away']:.2f}", "score": p["likely_score"],
            "over2.5": p["p_over_2_5"], "btts": p["p_btts"],
            "dc_H": p["pH"], "dc_D": p["pD"], "dc_A": p["pA"],
        }
        if has_odds:
            row.update(mkt_H=m.mkt_pH, mkt_D=m.mkt_pD, mkt_A=m.mkt_pA)
        rows.append(row)
    out = pd.DataFrame(rows)
    print(f"Final H/D/A = logistic regression on Dixon-Coles + Elo + form"
          f"{' + bookmaker odds' if has_odds else ''} (trained on {TRAIN_YEARS} seasons).")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    _save(out, "predictions.csv")


def cmd_ratings(args):
    results = load_results(first_season=current_season_start() - 4)
    dc = _fit_dc(results)
    teams = set(results.loc[results["Season"] == current_season_start(), "HomeTeam"])
    print(f"Home advantage: x{math.exp(dc.home_adv):.2f} goals.  "
          "attack > 0 scores more than average; defence < 0 concedes less.")
    print(dc.ratings().loc[lambda d: d.index.isin(teams)].round(3).to_string())


def cmd_simulate(args):
    results = load_results(first_season=current_season_start() - 4)
    season = results[results["Season"] == current_season_start()]
    table, n_left = simulate_season(_fit_dc(results), season, n_sims=args.sims)
    print(f"{len(season)} matches played, {n_left} simulated x {args.sims}.")
    pct = ["p_title", "p_top4", "p_top5", "p_relegated"]
    shown = table.copy()
    shown[pct] = (shown[pct] * 100).round(1)
    print(shown.round(1).to_string())
    _save(table, "season_simulation.csv")


def cmd_backtest(args):
    results = load_results(first_season=args.first - TRAIN_YEARS - 2)
    feats = build_features(results, args.first - TRAIN_YEARS)
    per_season, overall, preds = backtest(feats, range(args.first, current_season_start() + 1), TRAIN_YEARS)
    print("Overall (lower log_loss / rps is better):")
    print(overall.round(4).to_string())
    print("\nRPS by season:")
    print(per_season.pivot(index="season", columns="model", values="rps").round(4).to_string())
    _save(per_season, "backtest_by_season.csv")
    _save(results.join(preds, how="inner"), "backtest_predictions.csv")


def _save(df, name):
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(OUT_DIR / name, index=False)
    print(f"\nsaved {OUT_DIR / name}")


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    parser = argparse.ArgumentParser(prog="python -m predictor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="predict upcoming fixtures or one match")
    p.add_argument("--home")
    p.add_argument("--away")
    p.set_defaults(func=cmd_predict)
    sub.add_parser("ratings", help="current team strengths").set_defaults(func=cmd_ratings)
    p = sub.add_parser("simulate", help="simulate the rest of the season")
    p.add_argument("--sims", type=int, default=10000)
    p.set_defaults(func=cmd_simulate)
    p = sub.add_parser("backtest", help="walk-forward evaluation")
    p.add_argument("--first", type=int, default=2018, help="first test season (start year)")
    p.set_defaults(func=cmd_backtest)
    args = parser.parse_args()
    if args.cmd == "predict" and bool(args.home) != bool(args.away):
        parser.error("give both --home and --away")
    args.func(args)


if __name__ == "__main__":
    main()
