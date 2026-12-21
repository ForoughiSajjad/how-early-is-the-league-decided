"""Download and load Premier League results from football-data.co.uk."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .xg import add_xg

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

# Columns we keep. Missing ones (e.g. xG in old seasons) become NaN.
KEEP = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "HS", "AS", "HST", "AST", "HxG", "AxG"]

# Pre-match average odds changed name over the years; first match wins.
ODDS_SOURCES = [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA"),
                ("B365H", "B365D", "B365A")]


def season_code(start_year):
    """2023 -> '2324'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start(today=None):
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def _download(url, path, force=False):
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def _market_probs(raw, sources=ODDS_SOURCES):
    """Normalised (overround removed) implied probabilities from average odds."""
    probs = np.full((len(raw), 3), np.nan)
    for cols in sources:
        if not set(cols) <= set(raw.columns):
            continue
        odds = raw[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy()
        fill = np.isnan(probs).any(axis=1) & ~np.isnan(odds).any(axis=1)
        probs[fill] = 1.0 / odds[fill]
    return probs / probs.sum(axis=1, keepdims=True)


def _clean(raw, columns):
    raw = raw.dropna(subset=["HomeTeam", "AwayTeam"])
    df = raw.reindex(columns=columns).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df["mkt_pH"], df["mkt_pD"], df["mkt_pA"] = _market_probs(raw).T
    return df


def load_results(first_season=2010, last_season=None, league="E0", refresh_current=True):
    """All finished matches from `first_season` (start year) to `last_season`, sorted by date."""
    last_season = last_season or current_season_start()
    frames = []
    for year in range(first_season, last_season + 1):
        code = season_code(year)
        path = DATA_DIR / f"{league}_{code}.csv"
        force = refresh_current and year == current_season_start()
        try:
            _download(BASE_URL.format(code=code, league=league), path, force=force)
        except requests.RequestException as e:
            if not path.exists():
                print(f"warning: could not download {league} {code}: {e}")
                continue
        raw = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
        frames.append(_clean(raw, KEEP).assign(Season=year))
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["FTHG", "FTAG"]).sort_values(["Date", "HomeTeam"], kind="stable")
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype(int)
    return add_xg(df.reset_index(drop=True))


def load_fixtures(league="E0"):
    """Upcoming fixtures (with pre-match odds) published by football-data.co.uk."""
    path = _download(FIXTURES_URL, DATA_DIR / "fixtures.csv", force=True)
    raw = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
    return _clean(raw[raw["Div"] == league], ["Date", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
