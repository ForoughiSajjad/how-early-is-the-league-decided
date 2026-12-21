"""Tune the favourite-bias fix on the tuning seasons (2007-08 to 2011-12) only.

    python season_study/tune_fix.py

For results ratings, market ratings from plainly normalised odds, and market ratings from Shin-normalised
odds, choose the stretch factor k (rating gaps multiplied by k) that minimises match-level RPS at the
eight cut-offs. Writes data/settings_fix.json: data/settings.json plus results_stretch,
market_stretch and market_odds.
"""
import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402
from forecasters import DATA, Settings, country_matches, cutoff, fit_market, fit_results  # noqa: E402

STRETCHES = [0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.4]
SETUPS = {"results": ("results", "basic"), "market_basic": ("market", "basic"), "market_shin": ("market", "shin")}


def stretched(dc, teams, k):
    out = copy.copy(dc)
    known = [t for t in teams if t in dc.attack]
    ma = np.mean([dc.attack[t] for t in known])
    md = np.mean([dc.defence[t] for t in known])
    out.attack = {**dc.attack, **{t: ma + k * (dc.attack[t] - ma) for t in known}}
    out.defence = {**dc.defence, **{t: md + k * (dc.defence[t] - md) for t in known}}
    return out


def job_rps(job):
    div, season, setup = job
    source, odds = SETUPS[setup]
    s = Settings.tuned(market_odds=odds)
    games = tune._games(div, season)
    teams = sorted(set(games["HomeTeam"]))
    country = country_matches(tune.MATCHES, div)
    bounds = [int(round(f * len(games))) for f in tune.FRACS] + [len(games)]
    totals = np.zeros((len(STRETCHES), 2))
    count = 0
    for f, (lo, hi) in zip(tune.FRACS, zip(bounds, bounds[1:])):
        _, ref, next_round = cutoff(games, f)
        dc = fit_results(country, ref, s) if source == "results" else fit_market(country, ref, next_round, s)
        block = games.iloc[lo:hi]
        y = block["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        for i, k in enumerate(STRETCHES):
            d2 = stretched(dc, teams, k)
            preds = [d2.predict(h, a) for h, a in zip(block["HomeTeam"], block["AwayTeam"])]
            p = np.array([[q["pH"], q["pD"], q["pA"]] for q in preds])
            totals[i, 0] += tune._rps(p, block["FTR"]).sum()
            totals[i, 1] += -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).sum()
        count += len(block)
    return setup, totals, count


def main():
    ls = tune._league_seasons()
    jobs = [(d, y, setup) for d, y in ls for setup in SETUPS]
    with Pool(80, initializer=tune._init) as pool:
        res = pool.map(job_rps, jobs, chunksize=2)
    rows = []
    for setup in SETUPS:
        tot = sum(t for s_, t, _ in res if s_ == setup)
        n = sum(c for s_, _, c in res if s_ == setup)
        for k, (rps, ll) in zip(STRETCHES, tot / n):
            rows.append({"setup": setup, "stretch": k, "rps": rps, "log_loss": ll})
    grid = pd.DataFrame(rows)
    grid.to_csv(DATA / "tuning_stretch.csv", index=False)
    print(grid.pivot(index="stretch", columns="setup", values="rps").round(5))
    print(grid.pivot(index="stretch", columns="setup", values="log_loss").round(5))
    best = grid.loc[grid.groupby("setup")["rps"].idxmin()].set_index("setup")
    settings = json.loads((DATA / "settings.json").read_text())
    path = DATA / "settings_fix.json"
    settings["results_stretch"] = float(best.loc["results", "stretch"])
    use_shin = best.loc["market_shin", "rps"] < best.loc["market_basic", "rps"]
    settings["market_odds"] = "shin" if use_shin else "basic"
    settings["market_stretch"] = float(best.loc["market_shin" if use_shin else "market_basic", "stretch"])
    path.write_text(json.dumps(settings, indent=1))
    print("settings:", settings)


if __name__ == "__main__":
    main()
