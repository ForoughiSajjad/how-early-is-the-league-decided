"""Stage 2b: learn how each team's market rating moves during the season (machine learning).

    python season_study/drift_ml.py            # ratings, models, evaluation, paths for the simulation

1. Ratings: for every complete division-season from 2007-08, fit the stage-1 results and market ratings
   at the eight cut-offs and at the end of the season. A team's strength is attack - defence, relative
   to its division's mean (data/drift_ratings.parquet).
2. Target: the change in a team's market strength from a cut-off to every later cut-off (or the end).
   Future closing odds give a dense, low-noise target: ~170,000 (team, cut-off, horizon) rows.
3. Models, trained season by season on earlier seasons only (expanding window from 2007-08):
     random walk   mean 0, variance a + b * horizon
     linear        mean linear in (strength, results - market gap) x horizon; variance as random walk
     boosting      gradient boosting for the mean (squared error) and for the variance (Poisson loss on
                   squared out-of-fold residuals), with strength, results - market gap, the last eighth's
                   change, the change since last season's end, points per game, horizon, cut-off, tier,
                   division size and whether the team is new to the division
   Scored by the Gaussian log score of the change on the next season (results/drift_ml_*.csv).
4. Paths: the boosting model's mean and variance for every future round of every forecast, for
   market_ml (data/drift_paths.parquet), from 2009-10 on (two seasons of training at least).
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import OUT, holm  # noqa: E402
from forecasters import (DATA, FRACS, Settings, country_matches, cutoff, fit_market, fit_results,  # noqa: E402
                         fit_with_priors, load_matches)
from predictor.leagues import LEAGUES  # noqa: E402
from predictor.simulate import league_table  # noqa: E402

POINTS = FRACS + [1.0]
FIRST, FIRST_PATHS, FIRST_TEST = 2007, 2009, 2012
FEATURES = ["rel_m", "gap", "trend", "since_last", "ppg_rel", "h", "frac", "tier", "n_teams", "new"]
N_BOOT = 10_000
SUFFIX = "_nr" if os.environ.get("NEXT_ROUND_ODDS", "1") == "0" else ""  # robustness run: own files
MATCHES = SETTINGS = None


def _init():
    global MATCHES, SETTINGS
    MATCHES = load_matches()
    SETTINGS = Settings.tuned(DATA / "settings_stage1.json")


def _strength(dc, teams):
    o = np.array([dc._params(t)[0] - dc._params(t)[1] for t in teams])
    return o - o.mean()


def ratings_job(job):
    div, season = job
    s = SETTINGS
    games = MATCHES[(MATCHES["Div"] == div) & (MATCHES["Season"] == season)].sort_values("Date", kind="stable")
    games = games.reset_index(drop=True)
    teams = sorted(set(games["HomeTeam"]))
    country = country_matches(MATCHES, div)
    rows = []
    for f in POINTS:
        if f < 1:
            played, ref, next_round = cutoff(games, f)
        else:
            played, ref, next_round = games, games["Date"].max() + pd.Timedelta(days=1), games.iloc[:0]
        r1 = fit_with_priors(lambda p: fit_results(country, ref, s, season, p), country, div, season, teams,
                             s.results_new_shift)
        m1 = fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p), country, div, season,
                             teams, s.market_new_shift)
        table = league_table(played, teams).reindex(teams)
        ppg = (table["pts"] / table["played"].replace(0, np.nan)).to_numpy()
        rows.append(pd.DataFrame({"Div": div, "Season": season, "frac": f, "team": teams,
                                  "rel_m": _strength(m1, teams), "rel_r": _strength(r1, teams),
                                  "ppg_rel": ppg - np.nanmean(ppg) if len(played) else np.nan}))
    return pd.concat(rows)


def build_ratings():
    cov = pd.read_csv(DATA / "coverage.csv")
    keep = cov[cov["complete"] & (cov["Season"] >= FIRST)]
    jobs = list(zip(keep["Div"], keep["Season"]))
    with Pool(int(os.environ.get("POOL", 100)), initializer=_init) as pool:
        r = pd.concat(pool.map(ratings_job, jobs, chunksize=1), ignore_index=True)
    r.to_parquet(DATA / f"drift_ratings{SUFFIX}.parquet", index=False)
    return r


def features(r):
    """One row per (team, cut-off) with the features, and the pairs (cut-off -> later point) with targets."""
    r = r.sort_values(["Div", "Season", "team", "frac"]).copy()
    r["gap"] = r["rel_r"] - r["rel_m"]
    r["trend"] = r.groupby(["Div", "Season", "team"])["rel_m"].diff()
    r.loc[r["frac"] == 0, "trend"] = np.nan
    end = r[r["frac"] == 1.0].set_index(["Div", "Season", "team"])["rel_m"]
    last = end.rename(lambda y: y + 1, level="Season")   # last season's end, same division
    idx = pd.MultiIndex.from_frame(r[["Div", "Season", "team"]])
    r["since_last"] = r["rel_m"].to_numpy() - last.reindex(idx).to_numpy()
    r["new"] = np.isnan(last.reindex(idx).to_numpy()).astype(float)
    r["tier"] = r["Div"].map(lambda d: LEAGUES[d][2])
    r["n_teams"] = r.groupby(["Div", "Season", "frac"])["team"].transform("size")
    r["unit"] = r["Div"] + "_" + r["Season"].astype(str)
    now = r[r["frac"] < 1.0]
    later = r[["Div", "Season", "team", "frac", "rel_m"]].rename(columns={"frac": "frac_to", "rel_m": "rel_to"})
    pairs = now.merge(later, on=["Div", "Season", "team"])
    pairs = pairs[pairs["frac_to"] > pairs["frac"]].copy()
    pairs["h"] = pairs["frac_to"] - pairs["frac"]
    pairs["y"] = pairs["rel_to"] - pairs["rel_m"]
    return now, pairs.reset_index(drop=True)


def gbm(loss="squared_error"):
    return HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=100, l2_regularization=1.0, random_state=0)


class Models:
    """The three drift models fitted on one training set."""

    def fit(self, tr):
        X, y, h = tr[FEATURES].to_numpy(float), tr["y"].to_numpy(), tr["h"].to_numpy()
        # random walk: variance a + b h by least squares on squared changes
        self.rw = np.linalg.lstsq(np.column_stack([np.ones_like(h), h]), y ** 2, rcond=None)[0]
        # linear mean
        L = self._lin(tr)
        self.lin = np.linalg.lstsq(L, y, rcond=None)[0]
        res = y - L @ self.lin
        self.lin_var = np.linalg.lstsq(np.column_stack([np.ones_like(h), h]), res ** 2, rcond=None)[0]
        # boosting: mean, then variance from out-of-fold residuals (folds by division-season)
        self.mean = gbm().fit(X, y)
        oof = np.empty_like(y)
        for a, b in GroupKFold(5).split(X, y, tr["unit"]):
            oof[b] = gbm().fit(X[a], y[a]).predict(X[b])
        self.var = gbm("poisson").fit(X, (y - oof) ** 2)
        return self

    @staticmethod
    def _lin(d):
        h = d["h"].to_numpy()
        return np.column_stack([h, d["rel_m"].to_numpy() * h, d["gap"].to_numpy() * h])

    def predict(self, d):
        h = d["h"].to_numpy()
        floor = 1e-5
        out = {"random_walk": (np.zeros(len(d)), np.maximum(self.rw[0] + self.rw[1] * h, floor)),
               "linear": (self._lin(d) @ self.lin, np.maximum(self.lin_var[0] + self.lin_var[1] * h, floor))}
        X = d[FEATURES].to_numpy(float)
        out["boosting"] = (self.mean.predict(X), np.maximum(self.var.predict(X), floor))
        return out


def season_job(args):
    season, pairs, now = args
    models = Models().fit(pairs[pairs["Season"] < season])
    test = pairs[pairs["Season"] == season]
    scores = []
    for name, (mu, var) in models.predict(test).items():
        y = test["y"].to_numpy()
        scores.append(pd.DataFrame({"unit": test["unit"].to_numpy(), "frac": test["frac"].to_numpy(),
                                    "h": test["h"].to_numpy(), "model": name, "sq": (y - mu) ** 2,
                                    "nll": 0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)}))
    # paths for the simulation: every future round of every cut-off
    rows = []
    cur = now[now["Season"] == season]
    for (div, frac), d in cur.groupby(["Div", "frac"]):
        n = int(d["n_teams"].iloc[0])
        total = 2 * (n - 1)
        left = int(round(total * (1 - frac)))
        rep = d.loc[d.index.repeat(left)].copy()
        rep["round"] = np.tile(np.arange(left), len(d))
        rep["h"] = (rep["round"] + 1) / total
        mu, var = models.predict(rep)["boosting"]
        rows.append(rep[["Div", "Season", "frac", "team", "round"]].assign(mu=mu, var=var))
    return pd.concat(scores), pd.concat(rows)


def evaluate(sc, rng):
    """Mean log score and squared error per division-season; paired bootstrap between models."""
    u = sc.groupby(["unit", "model"])[["nll", "sq"]].mean().unstack("model")
    rows = []
    for metric in ("nll", "sq"):
        for a, b in (("boosting", "random_walk"), ("boosting", "linear"), ("linear", "random_walk")):
            d = (u[(metric, a)] - u[(metric, b)]).to_numpy()
            boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
            p = max(2 * min((boot >= 0).mean(), (boot <= 0).mean()), 1 / N_BOOT)
            rows.append({"metric": metric, "A": a, "B": b, "diff": d.mean(),
                         "rel": d.mean() / abs(u[(metric, b)].mean()),
                         "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    return res


def main():
    t = time.time()
    path = DATA / f"drift_ratings{SUFFIX}.parquet"
    r = pd.read_parquet(path) if path.exists() else build_ratings()
    print(f"ratings: {len(r):,} rows, {r.groupby(['Div', 'Season']).ngroups} division-seasons, {time.time() - t:.0f}s",
          flush=True)
    now, pairs = features(r)
    print(f"pairs: {len(pairs):,}", flush=True)
    seasons = sorted(s for s in pairs["Season"].unique() if s >= FIRST_PATHS)
    with Pool(min(len(seasons), int(os.environ.get("POOL", 100)))) as pool:
        out = pool.map(season_job, [(s, pairs, now) for s in seasons])
    scores = pd.concat([o[0] for o in out], ignore_index=True)
    paths = pd.concat([o[1] for o in out], ignore_index=True)
    paths.to_parquet(DATA / f"drift_paths{SUFFIX}.parquet", index=False)
    test = scores[scores["unit"].str[-4:].astype(int) >= FIRST_TEST]
    summary = test.groupby(["model", "h"])[["nll", "sq"]].mean().unstack("model")
    summary.to_csv(OUT / f"drift_ml_by_horizon{SUFFIX}.csv")
    res = evaluate(test, np.random.default_rng(41))
    res.to_csv(OUT / f"drift_ml_tests{SUFFIX}.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nTest seasons 2012-13 to 2025-26: mean Gaussian log score (lower = better) and squared error by model")
    print(test.groupby("model")[["nll", "sq"]].mean().round(5))
    print("\nBy horizon (log score)")
    print(summary["nll"].round(4))
    print("\nPaired bootstrap over division-seasons")
    print(res.round(5).to_string(index=False))
    m = Models().fit(pairs[pairs["Season"] < FIRST_TEST])
    from sklearn.inspection import permutation_importance
    te = pairs[pairs["Season"] == FIRST_TEST]
    imp = permutation_importance(m.mean, te[FEATURES].to_numpy(float), te["y"].to_numpy(), n_repeats=5,
                                 random_state=0)
    print("\nPermutation importance of the mean model (2012-13, trained on 2007-11):")
    print(pd.Series(imp.importances_mean, FEATURES).sort_values(ascending=False).round(6))
    print(f"\n{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
