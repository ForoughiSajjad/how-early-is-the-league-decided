"""Results and odds for many European divisions, for the season-outcome study.

Only divisions whose final table is decided by a plain double round robin are used
(every team plays every other team once at home and once away). Leagues with a
split or a championship play-off stage (Scotland, Belgium, Greece) are left out.
"""
import time

import numpy as np
import pandas as pd
import requests

from .data import BASE_URL, DATA_DIR, ODDS_SOURCES, _clean, _download, _market_probs, season_code

LEAGUE_DIR = DATA_DIR / "leagues"

# football-data.co.uk code -> (country, division name, tier)
LEAGUES = {
    "E0": ("England", "Premier League", 1),
    "E1": ("England", "Championship", 2),
    "E2": ("England", "League One", 3),
    "E3": ("England", "League Two", 4),
    "EC": ("England", "National League", 5),
    "D1": ("Germany", "Bundesliga", 1),
    "D2": ("Germany", "2. Bundesliga", 2),
    "SP1": ("Spain", "La Liga", 1),
    "SP2": ("Spain", "Segunda Division", 2),
    "I1": ("Italy", "Serie A", 1),
    "I2": ("Italy", "Serie B", 2),
    "F1": ("France", "Ligue 1", 1),
    "F2": ("France", "Ligue 2", 2),
    "N1": ("Netherlands", "Eredivisie", 1),
    "P1": ("Portugal", "Primeira Liga", 1),
    "T1": ("Turkey", "Super Lig", 1),
}

FIRST_SEASON = 2005   # 2005-06: first season with average odds for every division
LAST_SEASON = 2025    # 2025-26: last finished season

# Closing odds (set just before kick-off), best source first; available from 2012-13
CLOSING_SOURCES = [("AvgCH", "AvgCD", "AvgCA"), ("PSCH", "PSCD", "PSCA"), ("B365CH", "B365CD", "B365CA")]

COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]


def _closing_probs(raw):
    return _market_probs(raw, CLOSING_SOURCES)


def _inverse_odds(raw, sources):
    """1/odds for H, D, A from the first source that has them (margin still included)."""
    inv = np.full((len(raw), 3), np.nan)
    for cols in sources:
        if not set(cols) <= set(raw.columns):
            continue
        odds = raw[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy()
        fill = np.isnan(inv).any(axis=1) & ~np.isnan(odds).any(axis=1)
        inv[fill] = 1.0 / odds[fill]
    return inv


def load_league_season(league, year, pause=0.5):
    """One division-season, cleaned: results, pre-match and closing market probabilities."""
    path = LEAGUE_DIR / f"{league}_{season_code(year)}.csv"
    if not path.exists():
        try:
            _download(BASE_URL.format(code=season_code(year), league=league), path)
        except requests.RequestException as e:
            print(f"warning: could not download {league} {season_code(year)}: {e}")
            return None
        time.sleep(pause)  # be gentle with the server
    raw = pd.read_csv(path, encoding="latin1", on_bad_lines="skip")
    if raw.empty or "HomeTeam" not in raw:
        return None
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
    df = _clean(raw, COLUMNS)
    df["mkt_close_pH"], df["mkt_close_pD"], df["mkt_close_pA"] = _closing_probs(raw).T
    # raw inverse odds, kept so other ways of removing the margin (e.g. Shin's) can be applied
    df["inv_pre_H"], df["inv_pre_D"], df["inv_pre_A"] = _inverse_odds(raw, ODDS_SOURCES).T
    df["inv_close_H"], df["inv_close_D"], df["inv_close_A"] = _inverse_odds(raw, CLOSING_SOURCES).T
    df["HomeTeam"], df["AwayTeam"] = df["HomeTeam"].str.strip(), df["AwayTeam"].str.strip()
    return df.assign(Div=league, Season=year)


def check_season(df):
    """Is this a complete double round robin? Returns a dict of checks for one division-season."""
    teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    n = len(teams)
    played = df.dropna(subset=["FTHG", "FTAG"])
    pairs = played.groupby(["HomeTeam", "AwayTeam"]).size()
    return {
        "teams": n,
        "matches": len(played),
        "expected": n * (n - 1),
        "duplicate_pairs": int((pairs > 1).sum()),
        "missing_results": len(df) - len(played),
        "complete": len(played) == n * (n - 1) and (pairs == 1).all(),
        "prematch_odds": float(df["mkt_pH"].notna().mean()),
        "closing_odds": float(df["mkt_close_pH"].notna().mean()),
        "shots_on_target": float(df["HST"].notna().mean()),
    }


def load_all(first=FIRST_SEASON, last=LAST_SEASON, leagues=LEAGUES):
    """All division-seasons, plus one row of checks for each."""
    frames, checks = [], []
    for league in leagues:
        for year in range(first, last + 1):
            df = load_league_season(league, year)
            if df is None:
                checks.append({"Div": league, "Season": year, "complete": False, "note": "no file"})
                continue
            frames.append(df)
            checks.append({"Div": league, "Season": year, **check_season(df)})
    matches = pd.concat(frames, ignore_index=True)
    matches = matches.sort_values(["Div", "Date", "HomeTeam"], kind="stable").reset_index(drop=True)
    return matches, pd.DataFrame(checks)
