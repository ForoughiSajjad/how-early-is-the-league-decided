"""Match-level expected goals (xG) for the Premier League.

Source: Understat shot data, mirrored by the worldfootballR_data project
(https://github.com/JaseZiv/worldfootballR_data, release `understat_shots`).
Understat itself was offline when this was built, so the shots were converted once
into `data/xg/understat_epl_matches.csv` with `convert_understat_rds` (needs `pyreadr`).
The current season's xG comes from football-data.co.uk instead (columns HxG/AxG).
"""
from pathlib import Path

import pandas as pd

XG_CSV = Path(__file__).resolve().parent / "data" / "xg" / "understat_epl_matches.csv"
RDS_URL = ("https://github.com/JaseZiv/worldfootballR_data/releases/download/"
           "understat_shots/epl_shot_data.rds")

# Understat name -> football-data.co.uk name (others are identical)
TEAM_NAMES = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Queens Park Rangers": "QPR", "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves",
}


def convert_understat_rds(rds_path, out_path=XG_CSV):
    """Shot-level Understat .rds -> one row per match with xG and non-penalty xG per side."""
    import pyreadr

    shots = pyreadr.read_r(str(rds_path))[None]
    shots = shots[shots["result"] != "OwnGoal"]
    shots = shots.assign(
        h_a=shots["h_a"].fillna(shots["home_away"]),  # column was renamed from 2022-23 on
        npxg=shots["xG"].where(shots["situation"] != "Penalty", 0.0))
    side = shots.pivot_table(index="match_id", columns="h_a", values=["xG", "npxg"],
                             aggfunc="sum", fill_value=0.0)
    matches = shots.groupby("match_id")[["season", "date", "home_team", "away_team"]].first()
    out = pd.DataFrame({
        "Season": matches["season"].astype(int),
        "Date": pd.to_datetime(matches["date"]).dt.normalize(),
        "HomeTeam": matches["home_team"].replace(TEAM_NAMES),
        "AwayTeam": matches["away_team"].replace(TEAM_NAMES),
        "HxG": side[("xG", "h")], "AxG": side[("xG", "a")],
        "HnpxG": side[("npxg", "h")], "AnpxG": side[("npxg", "a")],
    }).sort_values("Date")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(out_path, index=False)
    return out


def add_xg(results):
    """Fill HxG/AxG from Understat where football-data.co.uk has none.

    Matched on home team, away team and season; dates can differ by a day between sources.
    """
    if not XG_CSV.exists():
        print(f"warning: {XG_CSV} missing; run convert_understat_rds on {RDS_URL}")
        return results
    xg = pd.read_csv(XG_CSV, usecols=["Season", "HomeTeam", "AwayTeam", "HxG", "AxG"])
    xg = xg.rename(columns={"HxG": "us_HxG", "AxG": "us_AxG"})
    out = results.merge(xg, on=["Season", "HomeTeam", "AwayTeam"], how="left")
    out.index = results.index
    for col in ("HxG", "AxG"):
        out[col] = out[col].fillna(out[f"us_{col}"])
    return out.drop(columns=["us_HxG", "us_AxG"])
