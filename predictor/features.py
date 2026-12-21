"""Pre-match features. Every value for a match uses only matches played before it."""
from collections import defaultdict

import numpy as np
import pandas as pd

from .dixon_coles import DixonColes

ELO_START = 1500
ELO_PROMOTED = 1420   # rating given to a team we have never seen
ELO_K = 20
ELO_HOME = 60
ELO_CARRY = 0.8       # keep 80% of the distance from 1500 between seasons
FORM_ALPHA = 0.15     # EWMA weight of the newest match (~ last 6-8 games)

FORM_STATS = ["gf", "ga", "sotf", "sota", "pts"]

FEATURES = (["elo_diff"]
            + [f"{side}_{s}" for side in ("home", "away") for s in FORM_STATS]
            + ["home_rest", "away_rest", "dc_pH", "dc_pD", "dc_pA", "dc_xg_home", "dc_xg_away"])
MARKET_FEATURES = ["mkt_pH", "mkt_pD", "mkt_pA"]


def _elo_update(r_home, r_away, gh, ga):
    expected = 1 / (1 + 10 ** ((r_away - r_home - ELO_HOME) / 400))
    actual = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
    margin = np.log(abs(gh - ga) + 1) + 1  # bigger wins move ratings more
    delta = ELO_K * margin * (actual - expected)
    return r_home + delta, r_away - delta


def elo_and_form(matches):
    """Elo difference, EWMA form and rest days for each row of `matches`.

    Rows with missing goals (future fixtures) get features but do not update state.
    """
    elo = {}
    form = defaultdict(dict)
    last_played = {}
    season_of = {}
    rows = []
    for m in matches.itertuples(index=False):
        for team in (m.HomeTeam, m.AwayTeam):
            if team not in elo:
                elo[team] = ELO_PROMOTED
            elif season_of.get(team) != m.Season:
                elo[team] = ELO_START + ELO_CARRY * (elo[team] - ELO_START)
            season_of[team] = m.Season

        row = {"elo_diff": elo[m.HomeTeam] + ELO_HOME - elo[m.AwayTeam]}
        for side, team in (("home", m.HomeTeam), ("away", m.AwayTeam)):
            for s in FORM_STATS:
                row[f"{side}_{s}"] = form[team].get(s, np.nan)
            rest = (m.Date - last_played[team]).days if team in last_played else 14
            row[f"{side}_rest"] = min(rest, 14)
        rows.append(row)

        if pd.isna(m.FTHG):
            continue
        gh, ga = m.FTHG, m.FTAG
        elo[m.HomeTeam], elo[m.AwayTeam] = _elo_update(elo[m.HomeTeam], elo[m.AwayTeam], gh, ga)
        pts_h = 3 if gh > ga else 1 if gh == ga else 0
        pts_a = 3 if ga > gh else 1 if gh == ga else 0
        for team, new in ((m.HomeTeam, dict(gf=gh, ga=ga, sotf=m.HST, sota=m.AST, pts=pts_h)),
                          (m.AwayTeam, dict(gf=ga, ga=gh, sotf=m.AST, sota=m.HST, pts=pts_a))):
            for s, v in new.items():
                if pd.isna(v):
                    continue
                old = form[team].get(s)
                form[team][s] = v if old is None else (1 - FORM_ALPHA) * old + FORM_ALPHA * v
            last_played[team] = m.Date
    return pd.DataFrame(rows, index=matches.index)


def _dc_columns(dc, frame):
    preds = [dc.predict(h, a) for h, a in zip(frame["HomeTeam"], frame["AwayTeam"])]
    return pd.DataFrame({
        "dc_pH": [p["pH"] for p in preds], "dc_pD": [p["pD"] for p in preds],
        "dc_pA": [p["pA"] for p in preds],
        "dc_xg_home": [p["xG_home"] for p in preds], "dc_xg_away": [p["xG_away"] for p in preds],
    }, index=frame.index)


def walk_forward_dc(matches, start_season, **dc_kwargs):
    """Dixon-Coles probabilities for every match from `start_season` on.

    The model is refitted once per week using only earlier matches.
    """
    target = matches[matches["Season"] >= start_season]
    week = target["Date"].dt.to_period("W")
    out = []
    for _, group in target.groupby(week, sort=True):
        dc = DixonColes(**dc_kwargs).fit(matches, group["Date"].min())
        out.append(_dc_columns(dc, group))
    return pd.concat(out)


def build_features(results, start_season, fixtures=None, dc_kwargs=None):
    """Feature table for results from `start_season` on, plus optional upcoming fixtures."""
    dc_kwargs = dc_kwargs or {}
    allm = results if fixtures is None else pd.concat(
        [results, fixtures.assign(Season=results["Season"].max())], ignore_index=True)
    feats = elo_and_form(allm)
    out = allm.join(feats)
    dc = walk_forward_dc(results, start_season, **dc_kwargs)
    if fixtures is not None:
        dc_now = DixonColes(**dc_kwargs).fit(results, results["Date"].max() + pd.Timedelta(days=1))
        dc = pd.concat([dc, _dc_columns(dc_now, out.iloc[len(results):])])
    out = out.join(dc)
    return out[out["Season"] >= start_season]
