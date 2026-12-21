"""Choose every model setting on the tuning seasons (2007-08 to 2011-12) only.

    python season_study/tune.py

1. results ratings: time decay and ridge, by match-level RPS
2. market ratings: time decay and ridge, by match-level RPS (pre-match odds; no closing odds yet)
3. rating uncertainty: one scale for each, by the ranked probability score of final positions

Ratings are refitted at the eight season cut-offs and predict the matches up to the next one.
Writes season_study/data/settings.json and season_study/data/tuning_*.csv.
"""
import itertools
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecasters import (DATA, Settings, country_matches, cutoff, fit_market, fit_results,  # noqa: E402
                         load_matches, simulate_positions)

TUNE_SEASONS = range(2007, 2012)   # 2005-06 and 2006-07 only supply history
FRACS = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
RESULTS_GRID = list(itertools.product([0.001, 0.0019, 0.003, 0.005], [0.5, 1.0, 2.0, 4.0]))
MARKET_GRID = list(itertools.product([0.01, 0.02, 0.04, 0.07, 0.1], [0.001, 0.01, 0.05, 0.2]))
SCALES = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]

MATCHES = None


def _init():
    global MATCHES
    MATCHES = load_matches()


def _league_seasons():
    cov = pd.read_csv(DATA / "coverage.csv")
    keep = cov[cov["complete"] & cov["Season"].isin(TUNE_SEASONS)]
    return list(zip(keep["Div"], keep["Season"]))


def _games(div, season):
    g = MATCHES[(MATCHES["Div"] == div) & (MATCHES["Season"] == season)].sort_values("Date", kind="stable")
    return g.reset_index(drop=True)


def _rps(probs, results):
    y = np.eye(3)[pd.Series(results).map({"H": 0, "D": 1, "A": 2}).to_numpy()]
    return np.sum((np.cumsum(probs, 1) - np.cumsum(y, 1))[:, :2] ** 2, axis=1) / 2


def match_rps(job):
    """Sum and count of match RPS for one division-season and one (source, xi, ridge)."""
    div, season, source, xi, ridge = job
    games = _games(div, season)
    country = country_matches(MATCHES, div)
    s = Settings(results_xi=xi, results_ridge=ridge, market_xi=xi, market_ridge=ridge)
    total, count = 0.0, 0
    bounds = [int(round(f * len(games))) for f in FRACS] + [len(games)]
    for f, (lo, hi) in zip(FRACS, zip(bounds, bounds[1:])):
        _, ref, next_round = cutoff(games, f)
        dc = fit_results(country, ref, s) if source == "results" else fit_market(country, ref, next_round, s)
        block = games.iloc[lo:hi]
        preds = [dc.predict(h, a) for h, a in zip(block["HomeTeam"], block["AwayTeam"])]
        p = np.array([[q["pH"], q["pD"], q["pA"]] for q in preds])
        r = _rps(p, block["FTR"])
        total, count = total + r.sum(), count + len(r)
    return source, xi, ridge, total, count


def position_rps(probs, final_pos):
    """Mean over teams of the ranked probability score of the final-position distribution."""
    cum = np.cumsum(probs.to_numpy(), axis=1)
    truth = (np.arange(1, probs.shape[1] + 1)[None, :] >= final_pos.reindex(probs.index).to_numpy()[:, None])
    return np.mean(np.sum((cum - truth) ** 2, axis=1) / (probs.shape[1] - 1))


def scale_score(job):
    """Position RPS for each uncertainty scale, one division-season, one cut-off, one source."""
    from predictor.simulate import league_table
    div, season, frac, source, s = job
    games = _games(div, season)
    teams = sorted(set(games["HomeTeam"]))
    final = league_table(games, teams)
    final_pos = pd.Series(np.arange(1, len(teams) + 1), index=final.index)
    played, ref, next_round = cutoff(games, frac)
    country = country_matches(MATCHES, div)
    dc = fit_results(country, ref, s) if source == "results" else fit_market(country, ref, next_round, s)
    rng = np.random.default_rng(zlib.crc32(f"{div}{season}{frac}".encode()))
    rows = []
    for scale in SCALES:
        s2 = Settings(**{**s.__dict__, "results_scale": scale, "market_scale": scale, "n_draws": 40})
        probs, _ = simulate_positions(dc, played, teams, s2, rng, uncertainty=scale > 0)
        rows.append({"Div": div, "Season": season, "frac": frac, "source": source, "scale": scale,
                     "position_rps": position_rps(probs, final_pos)})
    return rows


def main():
    ls = _league_seasons()
    print(f"tuning on {len(ls)} division-seasons")
    with Pool(80, initializer=_init) as pool:
        jobs = [(d, y, "results", xi, r) for d, y in ls for xi, r in RESULTS_GRID]
        jobs += [(d, y, "market", xi, r) for d, y in ls for xi, r in MARKET_GRID]
        res = pd.DataFrame(pool.map(match_rps, jobs, chunksize=4),
                           columns=["source", "xi", "ridge", "total", "count"])
        grid = res.groupby(["source", "xi", "ridge"])[["total", "count"]].sum()
        grid["rps"] = grid["total"] / grid["count"]
        grid.reset_index().to_csv(DATA / "tuning_ratings.csv", index=False)
        best = grid["rps"].groupby("source").idxmin()
        print(grid["rps"].unstack("ridge").round(5))
        (_, rxi, rr), (_, mxi, mr) = best["results"], best["market"]
        s = Settings(results_xi=rxi, results_ridge=rr, market_xi=mxi, market_ridge=mr)
        print("chosen:", s)

        jobs = [(d, y, f, src, s) for d, y in ls for f in FRACS for src in ("results", "market")]
        sc = pd.DataFrame([r for rows in pool.map(scale_score, jobs, chunksize=2) for r in rows])
        sc.to_csv(DATA / "tuning_uncertainty.csv", index=False)
        table = sc.groupby(["source", "scale"])["position_rps"].mean().unstack("scale")
        print(table.round(5))
        best_scale = table.idxmin(axis=1)

    settings = {"results_xi": float(rxi), "results_ridge": float(rr),
                "market_xi": float(mxi), "market_ridge": float(mr),
                "results_scale": float(best_scale["results"]), "market_scale": float(best_scale["market"])}
    (DATA / "settings.json").write_text(json.dumps(settings, indent=1))
    print("settings:", settings)


if __name__ == "__main__":
    main()
