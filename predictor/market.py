"""Team ratings implied by the betting market instead of by results.

Each match's average odds are turned into the pair of Poisson goal rates that reproduce
the market's home-win and away-win probabilities. Dixon-Coles fitted on those rates
(as it is on xG) gives the market's view of every team, which can then drive a season simulation.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import poisson

from .dixon_coles import MAX_GOALS, DixonColes

_K = np.arange(MAX_GOALS + 1)


def _outcome_probs(lh, la):
    mat = np.outer(poisson.pmf(_K, lh), poisson.pmf(_K, la))
    return np.tril(mat, -1).sum(), np.triu(mat, 1).sum()


def shin_probs(inverse_odds):
    """Shin's (1993) method: margin removed assuming some bettors have inside information.

    Unlike plain normalisation, it takes more of the margin off longshots than off favourites.
    `inverse_odds` is (n, k) of 1/odds; returns (n, k) probabilities summing to one.
    """
    pi = np.asarray(inverse_odds, float)
    out = np.full_like(pi, np.nan)
    for r, row in enumerate(pi):
        if np.isnan(row).any():
            continue
        total = row.sum()
        if total <= 1:  # no margin to remove
            out[r] = row / total
            continue
        probs = lambda z: (np.sqrt(z ** 2 + 4 * (1 - z) * row ** 2 / total) - z) / (2 * (1 - z))  # noqa: E731
        z = brentq(lambda z: probs(z).sum() - 1, 0.0, 0.4)
        out[r] = probs(z)
    return out


def implied_rates(p_home, p_away):
    """Poisson goal rates (home, away) whose outcome probabilities match the market's."""
    def gap(logr):
        ph, pa = _outcome_probs(*np.exp(logr))
        return [ph - p_home, pa - p_away]
    return np.exp(least_squares(gap, np.log([1.5, 1.2]), bounds=([-3, -3], [2, 2])).x)


def add_market_rates(results):
    """Columns mkt_lh / mkt_la: market-implied expected goals for each match with odds."""
    out = results.copy()
    rates = np.full((len(out), 2), np.nan)
    ok = out[["mkt_pH", "mkt_pA"]].notna().all(axis=1).to_numpy()
    rates[ok] = [implied_rates(h, a) for h, a in out.loc[ok, ["mkt_pH", "mkt_pA"]].to_numpy()]
    out["mkt_lh"], out["mkt_la"] = rates.T
    return out


def market_dc(results, ref_date, next_round=None):
    """Dixon-Coles fitted on market-implied goal rates of matches before `ref_date`.

    `next_round` (matches about to be played) adds the market's freshest view: their
    odds are set before kick-off, so they are known at the cut-off.
    """
    m = results[results["Date"] < ref_date]
    if next_round is not None:
        m = pd.concat([m, next_round.assign(Date=ref_date - pd.Timedelta(days=1), FTHG=0, FTAG=0)])
    m = m.dropna(subset=["mkt_lh"]).assign(HxG=lambda d: d["mkt_lh"], AxG=lambda d: d["mkt_la"])
    # odds already look forward, so recent ones dominate: half-life ~35 days, almost no ridge
    # (tuned on 2016-20 to reproduce each week's odds from earlier ones; mean error 2.4 points)
    return DixonColes(xi=0.02, ridge=0.05, xg_weight=1.0).fit(m, ref_date)
