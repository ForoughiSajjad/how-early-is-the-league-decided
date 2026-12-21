"""Phase 1 of the season-outcome study: one clean match table for all divisions.

    python season_study/build_dataset.py

Writes to season_study/data/:
  matches.csv    every match of every division-season used in the study
  coverage.csv   one row per division-season with completeness and odds checks
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.leagues import LEAGUES, load_all  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
TEST_FROM = 2012  # 2012-13: first season with closing odds; earlier seasons are for tuning only


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    matches, checks = load_all()
    checks["country"] = checks["Div"].map(lambda d: LEAGUES[d][0])
    checks["division"] = checks["Div"].map(lambda d: LEAGUES[d][1])
    checks["tier"] = checks["Div"].map(lambda d: LEAGUES[d][2])
    checks["period"] = (checks["Season"] >= TEST_FROM).map({True: "test", False: "tuning"})
    checks["complete"] = checks["complete"].astype(bool)
    checks.to_csv(OUT / "coverage.csv", index=False)

    # keep complete double round robins only; incomplete ones are listed in coverage.csv
    keep = checks.loc[checks["complete"], ["Div", "Season"]]
    matches = matches.merge(keep, on=["Div", "Season"])
    matches.to_csv(OUT / "matches.csv", index=False)

    dropped = checks[~checks["complete"]]
    print(f"{len(keep)} complete division-seasons, {len(matches):,} matches")
    print(f"{len(dropped)} left out:")
    print(dropped.reindex(columns=["Div", "Season", "teams", "matches", "expected", "duplicate_pairs", "note"])
          .to_string(index=False))
    kept = checks[checks["complete"]]
    print("\nby period:")
    print(kept.groupby("period").agg(league_seasons=("Div", "size"), matches=("matches", "sum"),
                                     prematch_odds=("prematch_odds", "mean"),
                                     closing_odds=("closing_odds", "mean")).round(3))
    print("\nby division:")
    print(kept.groupby(["Div", "division"]).agg(seasons=("Season", "size"), teams=("teams", "median"),
                                                closing_odds_test=("closing_odds", lambda s: s[kept.loc[s.index, "period"] == "test"].mean()))
          .round(3).to_string())


if __name__ == "__main__":
    main()
