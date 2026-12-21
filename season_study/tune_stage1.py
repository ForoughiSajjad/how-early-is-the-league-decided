"""Stage 1: tune the better pre-season information on the tuning seasons (2007-08 to 2011-12) only.

    python season_study/tune_stage1.py

A. Off-season carry-over: time decay on in-season days, and a weight `carry` kept per off-season,
   with the decay re-tuned (match-level RPS; results and market ratings separately).
B. Teams new to the data: prior = mean rating of the teams they replace + a shift (match-level RPS
   of the matches these teams play).
C. Blend w * market + (1 - w) * results ratings: w for each cut-off, top and lower divisions
   (match-level RPS of the matches up to the next cut-off).
D. Rating uncertainty: scales for results_s1 (with the spread of teams with no games) and market_s1,
   then the scale of the blend (ranked probability score of final positions).

Writes season_study/data/settings_stage1.json and data/tuning_stage1_*.csv.
"""
import itertools
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402
from forecasters import (DATA, FRACS, Blend, Settings, country_matches, cutoff, fit_market,  # noqa: E402
                         fit_results, fit_with_priors, load_matches, new_team_priors, simulate_positions)
from predictor.dixon_coles import MAX_GOALS  # noqa: E402
from predictor.leagues import LEAGUES  # noqa: E402

CARRY = {"results": [None, 0.5, 0.75, 1.0], "market": [None, 0.03, 0.1, 0.25, 0.5, 1.0]}
XI = {"results": [0.001, 0.0019, 0.003], "market": [0.02, 0.04, 0.07]}
SHIFTS = [None, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6]
WEIGHTS = np.round(np.linspace(0, 1, 11), 1)
RESULTS_SCALES = [1.0, 1.5, 2.0]
NEW_SD = [0.0, 0.15, 0.3]
MARKET_SCALES = [0.0, 0.1, 0.2, 0.35, 0.5]
BLEND_SCALES = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]
_K = np.arange(MAX_GOALS + 1)


def _init():
    tune.MATCHES = load_matches()


def _setup(div, season):
    games = tune._games(div, season)
    return games, sorted(set(games["HomeTeam"])), country_matches(tune.MATCHES, div)


def _fit(source, country, ref, next_round, s, season, priors=None):
    if source == "results":
        return fit_results(country, ref, s, season, priors)
    return fit_market(country, ref, next_round, s, season, priors)


def _blocks(games):
    bounds = [int(round(f * len(games))) for f in FRACS] + [len(games)]
    return zip(FRACS, zip(bounds, bounds[1:]))


def _probs(lh, la, rho):
    """Home / draw / away probabilities from Dixon-Coles goal rates."""
    from scipy.special import gammaln
    ph = np.exp(np.outer(np.log(lh), _K) - lh[:, None] - gammaln(_K + 1))
    pa = np.exp(np.outer(np.log(la), _K) - la[:, None] - gammaln(_K + 1))
    mat = ph[:, :, None] * pa[:, None, :]
    mat[:, 0, 0] *= 1 - lh * la * rho
    mat[:, 0, 1] *= 1 + lh * rho
    mat[:, 1, 0] *= 1 + la * rho
    mat[:, 1, 1] *= 1 - rho
    mat /= mat.sum(axis=(1, 2), keepdims=True)
    lower = np.tril(np.ones((len(_K), len(_K)), bool), -1)
    return np.column_stack([mat[:, lower].sum(1), np.trace(mat, axis1=1, axis2=2), mat[:, lower.T].sum(1)])


def _rates(dc, block):
    p = np.array([dc._params(t) for t in pd.concat([block["HomeTeam"], block["AwayTeam"]])])
    n = len(block)
    return p[:n, 0], p[:n, 1], p[n:, 0], p[n:, 1], dc.home_adv, dc.rho


# ---------- A. carry-over and decay ----------

def job_carry(job):
    div, season, source, xi, carry = job
    games, _, country = _setup(div, season)
    s = Settings.tuned(**{f"{source}_xi": xi, f"{source}_carry": carry})
    total = 0.0
    for f, (lo, hi) in _blocks(games):
        _, ref, next_round = cutoff(games, f)
        dc = _fit(source, country, ref, next_round, s, season)
        block = games.iloc[lo:hi]
        p = np.array([[q["pH"], q["pD"], q["pA"]] for q in (dc.predict(h, a) for h, a in
                                                              zip(block["HomeTeam"], block["AwayTeam"]))])
        total += tune._rps(p, block["FTR"]).sum()
    return source, xi, carry, total, len(games)


# ---------- B. priors for teams new to the data ----------

def job_shift(job):
    """Match RPS of the new teams' matches, for every shift, refitting once per shift."""
    div, season, source, s = job
    games, teams, country = _setup(div, season)
    out = {sh: [0.0, 0] for sh in SHIFTS}
    for f, (lo, hi) in _blocks(games):
        _, ref, next_round = cutoff(games, f)
        base = _fit(source, country, ref, next_round, s, season)
        block = games.iloc[lo:hi]
        for sh in SHIFTS:
            priors = {} if sh is None else new_team_priors(base, country, div, season, teams, sh)
            if sh is not None and not priors:
                return None   # no team new to the data in this division-season
            new = list(priors) if priors else None
            dc = _fit(source, country, ref, next_round, s, season, priors) if priors else base
            if new is None:
                new = [t for t in teams if t not in _seen(country, season)]
            b = block[block["HomeTeam"].isin(new) | block["AwayTeam"].isin(new)]
            if b.empty:
                continue
            p = np.array([[q["pH"], q["pD"], q["pA"]] for q in (dc.predict(h, a) for h, a in
                                                                  zip(b["HomeTeam"], b["AwayTeam"]))])
            out[sh][0] += tune._rps(p, b["FTR"]).sum()
            out[sh][1] += len(b)
    return source, out


def _seen(country, season):
    recent = country[(country["Season"] < season) & (country["Season"] >= season - 4)]
    return set(recent["HomeTeam"]) | set(recent["AwayTeam"])


# ---------- C. blend weights ----------

def job_blend(job):
    div, season, s = job
    games, teams, country = _setup(div, season)
    group = "top" if LEAGUES[div][2] == 1 else "lower"
    rows = []
    for f, (lo, hi) in _blocks(games):
        _, ref, next_round = cutoff(games, f)
        r1 = fit_with_priors(lambda p: fit_results(country, ref, s, season, p), country, div, season, teams,
                             s.results_new_shift)
        m1 = fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p), country, div, season,
                             teams, s.market_new_shift)
        block = games.iloc[lo:hi]
        R, M = _rates(r1, block), _rates(m1, block)
        for w in WEIGHTS:
            ah, dh, aa, da, home, rho = [w * m + (1 - w) * r for r, m in zip(R, M)]
            lh, la = np.exp(home + ah + da), np.exp(aa + dh)
            rows.append({"group": group, "frac": f, "w": w, "n": len(block),
                         "rps": tune._rps(_probs(lh, la, rho), block["FTR"]).sum()})
    return rows


# ---------- D. uncertainty scales ----------

def job_scales(job):
    div, season, frac, stage, s = job
    games, teams, country = _setup(div, season)
    from predictor.simulate import league_table
    final = league_table(games, teams)
    final_pos = pd.Series(np.arange(1, len(teams) + 1), index=final.index)
    played, ref, next_round = cutoff(games, frac)
    rng = np.random.default_rng(zlib.crc32(f"{div}{season}{frac}".encode()))
    r1 = fit_with_priors(lambda p: fit_results(country, ref, s, season, p), country, div, season, teams,
                         s.results_new_shift)
    m1 = fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p), country, div, season,
                         teams, s.market_new_shift)
    rows = []

    def score(name, setting, dc, s2):
        probs, _ = simulate_positions(dc, played, teams, s2, rng, uncertainty=True)
        rows.append({"Div": div, "Season": season, "frac": frac, "forecaster": name, "setting": setting,
                     "position_rps": tune.position_rps(probs, final_pos)})

    base = {**s.__dict__, "n_draws": 40}
    if stage == 1:
        for sc, sd in itertools.product(RESULTS_SCALES, NEW_SD):
            score("results_s1", f"{sc}|{sd}", r1, Settings(**{**base, "results_scale": sc, "new_team_sd": sd}))
        for sc in MARKET_SCALES:
            score("market_s1", f"{sc}", m1, Settings(**{**base, "market_scale": sc}))
    else:
        w = s.blend_weights["top" if LEAGUES[div][2] == 1 else "lower"][FRACS.index(frac)]
        for sc in BLEND_SCALES:
            s2 = Settings(**{**base, "blend_scale": sc})
            score("blend_s1", f"{sc}", Blend(r1, m1, w, teams, s2), s2)
    return rows


def main():
    t = time.time()
    ls = tune._league_seasons()
    base = Settings.tuned()
    out = {}
    with Pool(100, initializer=_init) as pool:
        # A
        jobs = [(d, y, src, xi, c) for d, y in ls for src in CARRY for xi in XI[src] for c in CARRY[src]]
        res = pd.DataFrame(pool.map(job_carry, jobs, chunksize=2), columns=["source", "xi", "carry", "total", "n"])
        res["carry"] = res["carry"].map(lambda c: "off" if c is None or pd.isna(c) else str(c))
        grid = res.groupby(["source", "xi", "carry"], dropna=False)[["total", "n"]].sum()
        grid["rps"] = grid["total"] / grid["n"]
        grid = grid.reset_index()
        grid.to_csv(DATA / "tuning_stage1_carry.csv", index=False)
        print("A. match RPS by decay and carry-over\n", grid.pivot_table(index=["source", "xi"], columns="carry",
                                                                       values="rps").round(5), flush=True)
        for src in CARRY:
            g = grid[grid.source == src]
            b = g.loc[g["rps"].idxmin()]
            out[f"{src}_xi"] = float(b["xi"])
            out[f"{src}_carry"] = None if b["carry"] == "off" else float(b["carry"])
        print("chosen:", out, f"{time.time() - t:.0f}s", flush=True)

        # B
        s = Settings.tuned(**out)
        jobs = [(d, y, src, s) for d, y in ls for src in CARRY]
        res = [r for r in pool.map(job_shift, jobs, chunksize=1) if r is not None]
        rows = [{"source": src, "shift": "none" if sh is None else str(sh), "total": v[0], "n": v[1]}
                for src, o in res for sh, v in o.items()]
        sh = pd.DataFrame(rows).groupby(["source", "shift"])[["total", "n"]].sum()
        sh["rps"] = sh["total"] / sh["n"]
        sh = sh.reset_index()
        sh.to_csv(DATA / "tuning_stage1_shift.csv", index=False)
        print("B. match RPS of teams new to the data, by prior shift\n",
              sh.pivot(index="shift", columns="source", values="rps").round(5), flush=True)
        for src in CARRY:
            g = sh[sh.source == src]
            b = g.loc[g["rps"].idxmin(), "shift"]
            out[f"{src}_new_shift"] = None if b == "none" else float(b)
        print("chosen:", out, f"{time.time() - t:.0f}s", flush=True)

        # C
        s = Settings.tuned(**out)
        bl = pd.DataFrame([r for rows in pool.map(job_blend, [(d, y, s) for d, y in ls], chunksize=1) for r in rows])
        bl = bl.groupby(["group", "frac", "w"])[["rps", "n"]].sum()
        bl["rps"] = bl["rps"] / bl["n"]
        bl = bl.reset_index()
        bl.to_csv(DATA / "tuning_stage1_blend.csv", index=False)
        piv = bl.pivot_table(index=["group", "frac"], columns="w", values="rps")
        print("C. match RPS by weight on market ratings\n", piv.round(5), flush=True)
        out["blend_weights"] = {g: [float(piv.loc[(g, f)].idxmin()) for f in FRACS] for g in ("top", "lower")}
        print("chosen:", out["blend_weights"], f"{time.time() - t:.0f}s", flush=True)

        # D
        s = Settings.tuned(**out)
        jobs = [(d, y, f, 1, s) for d, y in ls for f in FRACS]
        sc = pd.DataFrame([r for rows in pool.map(job_scales, jobs, chunksize=1) for r in rows])
        tab = sc.groupby(["forecaster", "setting"])["position_rps"].mean()
        print("D1. position RPS\n", tab.round(5), flush=True)
        rs, sd = tab["results_s1"].idxmin().split("|")
        out.update(results_scale=float(rs), new_team_sd=float(sd), market_scale=float(tab["market_s1"].idxmin()))
        s = Settings.tuned(**out)
        jobs = [(d, y, f, 2, s) for d, y in ls for f in FRACS]
        sc2 = pd.DataFrame([r for rows in pool.map(job_scales, jobs, chunksize=1) for r in rows])
        tab2 = sc2.groupby("setting")["position_rps"].mean()
        print("D2. blend position RPS\n", tab2.round(5), flush=True)
        out["blend_scale"] = float(tab2.idxmin())
        pd.concat([sc, sc2]).to_csv(DATA / "tuning_stage1_uncertainty.csv", index=False)

    settings = {**json.loads((DATA / "settings.json").read_text()), **out}
    (DATA / "settings_stage1.json").write_text(json.dumps(settings, indent=1))
    print("settings:", settings, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
