"""Season-outcome forecasters: each turns a cut-off point in a division-season into a matrix of
final-position probabilities (teams x positions).

Forecasters
  equal      every team equally strong; only the current table and home advantage matter
  results    Dixon-Coles ratings from results, held fixed through the simulation
  results_u  the same, with rating uncertainty (ratings redrawn for each batch of simulations)
  market     ratings implied by closing odds (pre-match odds before 2012-13), held fixed
  market_u   the same, with rating uncertainty

Stage 1 forecasters (better pre-season information; settings from tune_stage1.py)
  results_s1  results_u with off-season carry-over and learned priors for teams new to the data
  market_s1   market_u with the same: last season's odds keep weight over the summer break
  blend_s1    ratings w * market + (1 - w) * results, w tuned for each cut-off and for top / lower
              divisions, with rating uncertainty

Stage 2 forecasters: team strength drifts during the rest of the season
  results_rw, market_rw, blend_rw   the stage-1 forecasters plus a random walk in each team's strength
              (attack - defence) from round to round, sd tuned on the tuning seasons (tune_stage2.py)
  market_ml   market_s1 point ratings plus a learned distribution of how each team's market rating will
              move (drift_ml.py): mean and spread for every future round, from a model trained on earlier
              seasons only

Ratings are fitted on every division of the country together, so a promoted team's rating
starts from its results (or odds) in the division below.
"""
import os
import sys
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.dixon_coles import MAX_GOALS, DixonColes  # noqa: E402
from predictor.leagues import LEAGUES  # noqa: E402
from predictor.market import implied_rates  # noqa: E402
from predictor.simulate import league_table, remaining_fixtures  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
FRACS = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
_K = np.arange(MAX_GOALS + 1)
_LOGFACT = gammaln(_K + 1)


@dataclass
class Settings:
    """Model settings; the defaults are replaced by values tuned on 2005-06 to 2011-12."""
    results_xi: float = 0.0019
    results_ridge: float = 2.0
    market_xi: float = 0.02
    market_ridge: float = 0.05
    results_scale: float = 1.0          # multiplies the Laplace standard deviations (results ratings)
    market_scale: float = 1.0           # the same for market ratings
    results_stretch: float = 1.0        # multiplies rating gaps between teams (> 1 favours favourites more)
    market_stretch: float = 1.0
    market_odds: str = "basic"          # how the bookmaker margin is removed: "basic" or "shin"
    # stage 1 (None = off, the original forecasters)
    results_carry: float = None         # weight kept per off-season; decay then runs on in-season days only
    market_carry: float = None
    results_new_shift: float = None     # prior for teams new to the data: the teams they replace, + shift
    market_new_shift: float = None
    new_team_sd: float = 0.0            # rating sd for teams with no games at all (results, with uncertainty)
    blend_weights: dict = None          # {"top": [w per cut-off], "lower": [...]}: weight on market ratings
    blend_scale: float = 1.0            # multiplies both uncertainty scales inside the blend
    # stage 2: sd per round of a random walk in each team's strength (attack - defence)
    results_drift: float = 0.0
    market_drift: float = 0.0
    blend_drift: float = 0.0
    ml_var_scale: float = 1.0           # multiplies the learned drift variance (market_ml)
    n_draws: int = 100                  # rating draws per forecast
    sims_per_draw: int = 50             # seasons simulated per draw

    @classmethod
    def tuned(cls, path=None, **overrides):
        """Settings chosen by tune.py (and tune_fix.py) on the tuning seasons, if they have been run."""
        path = Path(path) if path else DATA / "settings.json"
        values = json.loads(path.read_text()) if path.exists() else {}
        return cls(**{**values, **overrides})


def country_matches(matches, div):
    """All matches of the divisions in the same country as `div`."""
    country = LEAGUES[div][0]
    return matches[matches["Div"].map(lambda d: LEAGUES[d][0]) == country]


def _rates(rows):
    return [implied_rates(h, a) if not (np.isnan(h) or np.isnan(a)) else (np.nan, np.nan) for h, a in rows]


def _implied_rates_cached(m, ph, pa, cache):
    if cache.exists():
        return pd.read_csv(cache)
    from multiprocessing import Pool
    chunks = np.array_split(np.column_stack([ph, pa]), 64)
    with Pool(32) as pool:
        rates = pd.DataFrame(np.vstack([np.array(c) for c in pool.map(_rates, chunks)]), columns=["lh", "la"])
    rates.to_csv(cache, index=False)
    return rates


def _active_dates(m):
    """Dates with the off-seasons cut out, per country: the first match of a season follows the last
    match of the previous one by a day."""
    country = m["Div"].map(lambda d: LEAGUES[d][0]).rename("country")
    span = m.groupby([country, m["Season"]])["Date"].agg(["min", "max"])
    gap = (span["min"] - span.groupby(level=0)["max"].shift()).dt.days.fillna(1).clip(lower=1) - 1
    shift = gap.groupby(level=0).cumsum()
    days = shift.reindex(pd.MultiIndex.from_arrays([country, m["Season"]])).to_numpy()
    return m["Date"] - pd.to_timedelta(days, unit="D")


def load_matches():
    """The phase-1 match table plus market-implied goal rates (cached).

    `lh`, `la` remove the bookmaker margin by plain normalisation, `lh_shin`, `la_shin` by Shin's
    method. Both use closing odds where they exist (2012-13 on) and pre-match odds otherwise.
    """
    from predictor.market import shin_probs
    m = pd.read_csv(DATA / "matches.csv", parse_dates=["Date"])
    basic = _implied_rates_cached(m, m["mkt_close_pH"].fillna(m["mkt_pH"]).to_numpy(),
                                  m["mkt_close_pA"].fillna(m["mkt_pA"]).to_numpy(), DATA / "implied_rates.csv")
    inv = np.where(m[["inv_close_H"]].notna().to_numpy(),
                   m[["inv_close_H", "inv_close_D", "inv_close_A"]].to_numpy(),
                   m[["inv_pre_H", "inv_pre_D", "inv_pre_A"]].to_numpy())
    cache = DATA / "implied_rates_shin.csv"
    shin = shin_probs(inv) if not cache.exists() else np.zeros((len(m), 3))
    shin_rates = _implied_rates_cached(m, shin[:, 0], shin[:, 2], cache)
    return m.assign(lh=basic["lh"].to_numpy(), la=basic["la"].to_numpy(),
                    lh_shin=shin_rates["lh"].to_numpy(), la_shin=shin_rates["la"].to_numpy(),
                    ActiveDate=_active_dates(m))


def _time_args(country, ref_date, season, carry):
    """(active_ref, season) for DixonColes.fit when off-season carry-over is on."""
    if carry is None:
        return None, None
    rows = country[country["Season"] == season]
    return ref_date - (rows["Date"] - rows["ActiveDate"]).iloc[0], season


def fit_results(country, ref_date, s, season=None, priors=None):
    dc = DixonColes(xi=s.results_xi, ridge=s.results_ridge, xg_weight=0.0, carry=s.results_carry)
    return dc.fit(country, ref_date, priors, *_time_args(country, ref_date, season, s.results_carry))


def new_team_priors(dc, country, div, season, teams, shift):
    """Priors for the division's teams with no games in the last four seasons of the country's data.

    They replace the bottom teams of last season's table (relegated out of the data), so they start
    from those teams' mean rating, moved by `shift` in overall strength (attack - defence)."""
    recent = country[(country["Season"] < season) & (country["Season"] >= season - 4)]
    seen = set(recent["HomeTeam"]) | set(recent["AwayTeam"])
    new = [t for t in teams if t not in seen]
    prev = country[(country["Div"] == div) & (country["Season"] == season - 1)]
    if not new or prev.empty:
        return {}
    table = league_table(prev, sorted(set(prev["HomeTeam"]) | set(prev["AwayTeam"])))
    gone = [t for t in table.index[::-1] if t not in teams and t in dc.attack][:len(new)]
    if not gone:
        return {}
    att = np.mean([dc.attack[t] for t in gone]) + shift / 2
    dfn = np.mean([dc.defence[t] for t in gone]) - shift / 2
    return {t: (att, dfn) for t in new}


def fit_with_priors(fit, country, div, season, teams, shift):
    """fit(priors) once; if `shift` is set and the division has new teams, refit with their priors."""
    dc = fit(None)
    if shift is None:
        return dc
    priors = new_team_priors(dc, country, div, season, teams, shift)
    return fit(priors) if priors else dc


def fit_market(country, ref_date, next_round, s, season=None, priors=None):
    """Dixon-Coles on market-implied goal rates (columns lh/la), including the next round's odds."""
    m = country[country["Date"] < ref_date]
    if next_round is not None and len(next_round):
        m = pd.concat([m, next_round.assign(Date=ref_date - pd.Timedelta(days=1), FTHG=0, FTAG=0)])
    lh, la = ("lh_shin", "la_shin") if s.market_odds == "shin" else ("lh", "la")
    m = m.dropna(subset=[lh]).assign(HxG=lambda d: d[lh], AxG=lambda d: d[la])
    dc = DixonColes(xi=s.market_xi, ridge=s.market_ridge, xg_weight=1.0, carry=s.market_carry)
    return dc.fit(m, ref_date, priors, *_time_args(country, ref_date, season, s.market_carry))


def _team_params(dc, draws, teams, rng=None, sd=0.0):
    """Attack / defence arrays (draws x teams) and home advantage (draws) for the division's teams.
    Teams the fit has never seen take their prior, spread by `sd` (except draw 0, the point fit)."""
    n = len(dc.teams)
    idx = {t: i for i, t in enumerate(dc.teams)}
    att = np.empty((len(draws), len(teams)))
    dfn = np.empty_like(att)
    for j, t in enumerate(teams):
        if t in idx:
            att[:, j], dfn[:, j] = draws[:, idx[t]], draws[:, n + idx[t]]
        else:
            att[:, j], dfn[:, j] = dc._params(t)
            if sd > 0:
                att[1:, j] += rng.normal(0, sd, len(draws) - 1)
                dfn[1:, j] += rng.normal(0, sd, len(draws) - 1)
    return att, dfn, draws[:, 2 * n]


class Blend:
    """Ratings w * market + (1 - w) * results for one division's teams, drawn from both fits."""

    def __init__(self, dc_results, dc_market, w, teams, s):
        self.parts = ((dc_results, s.results_scale, s.new_team_sd, 1 - w), (dc_market, s.market_scale, 0.0, w))
        self.teams = list(teams)
        self.rho = w * dc_market.rho + (1 - w) * dc_results.rho

    def sample_params(self, n_draws, rng, scale):
        total = 0
        for dc, base, sd, weight in self.parts:
            draws = dc.sample_params(n_draws, rng, base * scale)
            att, dfn, home = _team_params(dc, draws, self.teams, rng, sd if scale > 0 else 0.0)
            total = total + weight * np.column_stack([att, dfn, home])
        return total


def blend_weight(s, div, frac):
    return s.blend_weights["top" if LEAGUES[div][2] == 1 else "lower"][FRACS.index(frac)]


def stretch(att, dfn, k):
    """Widen (k > 1) or narrow the gaps between the division's teams, keeping its average level."""
    if k == 1.0:
        return att, dfn
    ma, md = att.mean(axis=-1, keepdims=True), dfn.mean(axis=-1, keepdims=True)
    return ma + k * (att - ma), md + k * (dfn - md)


def _drift_scores(log_lh, log_la, rho, rng):
    """Sampled home and away goals for (fixtures x sims) arrays of log goal rates."""
    lh, la = np.clip(np.exp(log_lh), 0.05, 6.0), np.clip(np.exp(log_la), 0.05, 6.0)
    ph = np.exp(np.log(lh)[..., None] * _K - lh[..., None] - _LOGFACT)
    pa = np.exp(np.log(la)[..., None] * _K - la[..., None] - _LOGFACT)
    mat = ph[..., :, None] * pa[..., None, :]
    mat[..., 0, 0] *= 1 - lh * la * rho
    mat[..., 0, 1] *= 1 + lh * rho
    mat[..., 1, 0] *= 1 + la * rho
    mat[..., 1, 1] *= 1 - rho
    cdf = np.cumsum(mat.reshape(*lh.shape, -1), axis=-1)
    cdf /= cdf[..., -1:]
    cell = np.minimum((rng.random(lh.shape)[..., None] > cdf).sum(-1), cdf.shape[-1] - 1)
    return np.divmod(cell, MAX_GOALS + 1)


def simulate_positions(dc, played, teams, s, rng, uncertainty=False, equal=False, drift=None, rounds=None):
    """Final-position probabilities (teams x positions) and expected points, by simulation.

    `drift`: (mu, sd), each teams x future rounds: the mean shift in a team's strength (attack - defence)
    by each future round, and the sd of its round-to-round change. `rounds`: {(home, away): future round}."""
    table = league_table(played, teams).reindex(teams).fillna(0)
    fixtures = remaining_fixtures(played, teams)
    idx = {t: i for i, t in enumerate(teams)}
    hi = np.array([idx[h] for h, _ in fixtures], dtype=int)
    ai = np.array([idx[a] for _, a in fixtures], dtype=int)
    n_teams, n_fix = len(teams), len(fixtures)

    if isinstance(dc, Blend):
        scale, k, sd = (s.blend_scale if uncertainty else 0.0), 1.0, 0.0
    elif dc.xg_weight == 1.0:
        scale, k, sd = (s.market_scale if uncertainty else 0.0), s.market_stretch, 0.0
    else:
        scale, k, sd = (s.results_scale if uncertainty else 0.0), s.results_stretch, s.new_team_sd * uncertainty
    draws = dc.sample_params(s.n_draws, rng, scale)
    att, dfn, home = _team_params(dc, draws, teams, rng, sd)
    if equal:  # keep the division's average goal level, drop the differences between teams
        att[:] = att.mean(axis=1, keepdims=True)
        dfn[:] = dfn.mean(axis=1, keepdims=True)
    else:
        att, dfn = stretch(att, dfn, k)
    rho = dc.rho
    if drift is not None:
        rnd = np.array([rounds[f] for f in fixtures], dtype=int)

    S = s.sims_per_draw
    counts = np.zeros((n_teams, n_teams))
    pts_total = np.zeros(n_teams)
    base = table[["pts", "gd", "gf"]].to_numpy(float)
    for d in range(len(draws)):
        pts = np.repeat(base[:, [0]], S, axis=1)
        gd = np.repeat(base[:, [1]], S, axis=1)
        gf = np.repeat(base[:, [2]], S, axis=1)
        if n_fix and drift is not None:
            mu, sd = drift
            path = mu[:, :, None] + np.cumsum(rng.normal(0.0, 1.0, (n_teams, mu.shape[1], S)) * sd[:, :, None], 1)
            delta = (path[hi, rnd] - path[ai, rnd]) / 2   # strength split equally into attack and defence
            gh, ga = _drift_scores((home[d] + att[d, hi] + dfn[d, ai])[:, None] + delta,
                                   (att[d, ai] + dfn[d, hi])[:, None] - delta, rho, rng)
        elif n_fix:
            # clipped so that extreme rating draws cannot overflow the score matrix
            lh = np.clip(np.exp(home[d] + att[d, hi] + dfn[d, ai]), 0.05, 6.0)
            la = np.clip(np.exp(att[d, ai] + dfn[d, hi]), 0.05, 6.0)
            ph = np.exp(np.outer(np.log(lh), _K) - lh[:, None] - _LOGFACT)
            pa = np.exp(np.outer(np.log(la), _K) - la[:, None] - _LOGFACT)
            mat = ph[:, :, None] * pa[:, None, :]
            mat[:, 0, 0] *= 1 - lh * la * rho
            mat[:, 0, 1] *= 1 + lh * rho
            mat[:, 1, 0] *= 1 + la * rho
            mat[:, 1, 1] *= 1 - rho
            cdf = np.cumsum(mat.reshape(n_fix, -1), axis=1)
            cdf /= cdf[:, -1:]
            u = rng.random((n_fix, S))
            cell = np.minimum((u[:, :, None] > cdf[:, None, :]).sum(-1), cdf.shape[1] - 1)
            gh, ga = np.divmod(cell, MAX_GOALS + 1)
        if n_fix:
            hp = np.where(gh > ga, 3, np.where(gh == ga, 1, 0))
            ap = np.where(ga > gh, 3, np.where(gh == ga, 1, 0))
            np.add.at(pts, hi, hp)
            np.add.at(pts, ai, ap)
            np.add.at(gd, hi, gh - ga)
            np.add.at(gd, ai, ga - gh)
            np.add.at(gf, hi, gh)
            np.add.at(gf, ai, ga)
        key = pts * 1e6 + gd * 1e3 + gf + rng.random(pts.shape) * 1e-3
        order = np.argsort(-key, axis=0)                    # positions x sims -> team
        np.add.at(counts, (order, np.arange(n_teams)[:, None]), 1)
        pts_total += pts.mean(axis=1)
    probs = pd.DataFrame(counts / counts.sum(axis=1, keepdims=True), index=teams,
                         columns=np.arange(1, n_teams + 1))
    return probs, pd.Series(pts_total / len(draws), index=teams)


def future_rounds(games, n_played, teams):
    """{(home, away): round of the rest of the season, 0 = next}, from the order of the fixture list."""
    half = len(teams) // 2
    rest = games.iloc[n_played:]
    return {(h, a): i // half for i, (h, a) in enumerate(zip(rest["HomeTeam"], rest["AwayTeam"]))}


def random_walk(teams, rounds, sd):
    n_rounds = max(rounds.values()) + 1 if rounds else 1
    return np.zeros((len(teams), n_rounds)), np.full((len(teams), n_rounds), sd)


_ML_PATHS = None


def ml_drift(div, season, frac, teams, rounds, var_scale=1.0):
    """Learned (mu, sd) drift arrays for market_ml, from data/drift_paths.parquet (drift_ml.py)."""
    global _ML_PATHS
    if _ML_PATHS is None:
        _ML_PATHS = pd.read_parquet(DATA / ("drift_paths_nr.parquet" if os.environ.get("NEXT_ROUND_ODDS", "1") == "0" else "drift_paths.parquet")).set_index(["Div", "Season", "frac"]).sort_index()
    d = _ML_PATHS.loc[(div, season, frac)]
    n_rounds = max(rounds.values()) + 1 if rounds else 1
    mu = d.pivot(index="team", columns="round", values="mu").reindex(index=teams, columns=range(n_rounds))
    var = d.pivot(index="team", columns="round", values="var").reindex(index=teams, columns=range(n_rounds))
    mu, var = mu.ffill(axis=1).fillna(0).to_numpy(), var.ffill(axis=1).fillna(0).to_numpy()
    var = np.maximum.accumulate(var * var_scale, axis=1)
    return mu, np.sqrt(np.diff(var, axis=1, prepend=0.0))


def cutoff(games, frac):
    """Matches played at a cut-off (`frac` of the season), the cut-off date and the next round."""
    n_played = int(round(frac * len(games)))
    teams = sorted(set(games["HomeTeam"]))
    round_size = len(teams) // 2
    ref = games["Date"].iloc[n_played]
    if os.environ.get("NEXT_ROUND_ODDS", "1") == "0":  # robustness check: only odds of matches already played
        round_size = 0
    return games.iloc[:n_played], ref, games.iloc[n_played:n_played + round_size]


def forecast(matches, div, season, frac, s, rng, which=("equal", "results", "results_u", "market", "market_u")):
    """Position probabilities from each forecaster for one division-season at one cut-off."""
    games = matches[(matches["Div"] == div) & (matches["Season"] == season)].sort_values("Date", kind="stable")
    games = games.reset_index(drop=True)
    teams = sorted(set(games["HomeTeam"]))
    played, ref, next_round = cutoff(games, frac)
    country = country_matches(matches, div)
    out = {}
    if {"equal", "results", "results_u"} & set(which):
        dc = fit_results(country, ref, s)
        for name, kw in (("equal", {"equal": True}), ("results", {}), ("results_u", {"uncertainty": True})):
            if name in which:
                out[name] = simulate_positions(dc, played, teams, s, rng, **kw)
    if {"market", "market_u"} & set(which):
        mdc = fit_market(country, ref, next_round, s)
        for name, kw in (("market", {}), ("market_u", {"uncertainty": True})):
            if name in which:
                out[name] = simulate_positions(mdc, played, teams, s, rng, **kw)
    r1 = m1 = None
    if {"results_s1", "blend_s1"} & set(which):
        r1 = fit_with_priors(lambda p: fit_results(country, ref, s, season, p),
                             country, div, season, teams, s.results_new_shift)
        if "results_s1" in which:
            out["results_s1"] = simulate_positions(r1, played, teams, s, rng, uncertainty=True)
    if {"market_s1", "blend_s1"} & set(which):
        m1 = fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p),
                             country, div, season, teams, s.market_new_shift)
        if "market_s1" in which:
            out["market_s1"] = simulate_positions(m1, played, teams, s, rng, uncertainty=True)
    if "blend_s1" in which:
        blend = Blend(r1, m1, blend_weight(s, div, frac), teams, s)
        out["blend_s1"] = simulate_positions(blend, played, teams, s, rng, uncertainty=True)
    if {"results_rw", "market_rw", "blend_rw", "market_ml"} & set(which):
        rounds = future_rounds(games, len(played), teams)
        r1 = r1 or fit_with_priors(lambda p: fit_results(country, ref, s, season, p),
                                   country, div, season, teams, s.results_new_shift)
        m1 = m1 or fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p),
                                   country, div, season, teams, s.market_new_shift)
        rw = lambda sd: dict(drift=random_walk(teams, rounds, sd), rounds=rounds)  # noqa: E731
        if "results_rw" in which:
            out["results_rw"] = simulate_positions(r1, played, teams, s, rng, True, **rw(s.results_drift))
        if "market_rw" in which:
            out["market_rw"] = simulate_positions(m1, played, teams, s, rng, True, **rw(s.market_drift))
        if "blend_rw" in which:
            blend = Blend(r1, m1, blend_weight(s, div, frac), teams, s)
            out["blend_rw"] = simulate_positions(blend, played, teams, s, rng, True, **rw(s.blend_drift))
        if "market_ml" in which:
            out["market_ml"] = simulate_positions(m1, played, teams, s, rng, False, rounds=rounds,
                                                  drift=ml_drift(div, season, frac, teams, rounds, s.ml_var_scale))
    return out, teams
