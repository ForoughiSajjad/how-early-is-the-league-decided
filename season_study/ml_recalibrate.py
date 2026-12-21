"""Machine-learning recalibration of season-outcome probabilities, learned season by season.

    python season_study/run_forecasts.py --tuning   # forecasts for 2007-08 to 2011-12 (once)
    python season_study/ml_recalibrate.py

Question: is the miscalibration left in the simulated probabilities (e.g. late-season title
forecasts that are too cautious) something a model can learn from the league table, or is it noise?

For each test season S, every correction is trained on all division-seasons before S only
(2007-08 onwards: an expanding window, so nothing from season S or later is ever seen). Corrections:
  logistic   logit q = a + b * logit p, one map per cut-off and event (as in recalibrate.py,
             but refitted every season on the expanding window)
  gbm_base   gradient boosting on logit p, share of the season played, tier and division size
  gbm_state  gbm_base plus the state of the table: points gap to the line that decides the event
             (leader, 4th/5th place, relegation line) scaled by the points still available, the
             team's position, points still available and expected points still to come
  gbm_table  gbm_state plus the other forecaster's probability (results vs market: do they
             disagree?), which makes it a learned combination of the two forecasters
Both boosted models are forced to increase with logit p, so they correct the forecast instead of
replacing it. They use fixed, conservative settings chosen before seeing any test result.
As in recalibrate.py, corrected probabilities are shifted within each division-season so they still
add up (one champion, four top-4 places, three bottom-3 places).

Scores are compared with a bootstrap over division-seasons, Holm-corrected over all comparisons.
Writes season_study/results/ml_recalibration_*.csv and fig6_ml_recalibration.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import EPS, EVENTS, NAMES, OUT, _logit, holm, load, recalibration  # noqa: E402
from recalibrate import N_BOOT, TOTALS  # noqa: E402

FORECASTERS = {"results_u": "market_u", "market_u": "results_u"}   # forecaster -> the other one
METHODS = ["raw", "logistic", "gbm_base", "gbm_state", "gbm_table"]
BASE = ["logit_p", "frac", "tier", "n_teams"]
STATE = BASE + ["gap", "pos_share", "pts_left", "exp_gain"]
TABLE = STATE + ["logit_other"]
COMPARISONS = [("logistic", "raw"), ("gbm_base", "logistic"), ("gbm_state", "logistic"), ("gbm_state", "gbm_base"),
               ("gbm_table", "gbm_state"), ("gbm_table", "raw")]
FIRST_TEST = 2012


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=200,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def features(f):
    """One row per (forecaster, division-season, cut-off, team) with the features for every event."""
    f = f[f["forecaster"].isin(FORECASTERS)].copy()
    n = f["n_teams"]
    per_team_left = (n * (n - 1) - f["matches_played"]) * 2 / n
    f["pts_left"] = per_team_left * 3
    f["exp_gain"] = (f["exp_pts"] - f["pts_now"]) / f["pts_left"].clip(lower=1)
    f["pos_share"] = (f["pos_now"] - 1) / (n - 1)
    # points at each table position, for the gap to the line that decides each event
    key = ["unit", "frac", "forecaster"]
    ranked = f.sort_values(key + ["pos_now"])
    pts_at = ranked.groupby(key)["pts_now"].apply(np.array)
    lines = {"title": lambda n: 1, "top4": lambda n: 4, "bot3": lambda n: n - 3}
    other = f.set_index(["forecaster", "unit", "frac", "team"])
    for e, k_of in lines.items():
        gap = np.empty(len(f))
        for i, (u, fr, fc, pos, pts, nt) in enumerate(zip(f["unit"], f["frac"], f["forecaster"], f["pos_now"],
                                                          f["pts_now"], n)):
            table = pts_at[(u, fr, fc)]
            k = k_of(nt)
            # inside the group (positions 1..k): lead over the first team outside; outside: gap to the k-th team
            gap[i] = pts - (table[k] if pos <= k else table[k - 1])
        sign = -1 if e == "bot3" else 1   # for bottom 3, being above the line is bad news for the event
        f[f"gap_{e}"] = sign * gap / f["pts_left"].clip(lower=1)
        idx = pd.MultiIndex.from_arrays([f["forecaster"].map(FORECASTERS), f["unit"], f["frac"], f["team"]])
        f[f"other_{e}"] = other[f"p_{e}"].reindex(idx).to_numpy()
    return f


def design(d, e, cols):
    X = d.assign(logit_p=_logit(d[f"p_{e}"].to_numpy()), gap=d[f"gap_{e}"],
                 logit_other=_logit(d[f"other_{e}"].to_numpy()))
    return X[cols].to_numpy(float)


def renormalise(x, units, total):
    """Shift logits within each division-season so the probabilities add up to `total`."""
    q = np.empty(len(x))
    for idx in pd.Series(np.arange(len(x))).groupby(units.to_numpy()).groups.values():
        xi = x[idx]
        c = brentq(lambda c: (1 / (1 + np.exp(-(xi + c)))).sum() - total, -40, 40)
        q[idx] = 1 / (1 + np.exp(-(xi + c)))
    return q


def correct(train, test, e):
    """Logits from each correction for the test rows (one forecaster, one event)."""
    y = train[f"y_{e}"].to_numpy(int)
    out = {"raw": _logit(test[f"p_{e}"].to_numpy())}
    lg = np.empty(len(test))
    for fr, idx in test.groupby("frac").groups.items():
        tr = train[train["frac"] == fr]
        a, b = recalibration(tr[f"p_{e}"].to_numpy(), tr[f"y_{e}"].to_numpy(float))
        lg[test.index.get_indexer(idx)] = a + b * _logit(test.loc[idx, f"p_{e}"].to_numpy())
    out["logistic"] = lg
    for name, cols in (("gbm_base", BASE), ("gbm_state", STATE), ("gbm_table", TABLE)):
        model = gbm().set_params(monotonic_cst=[1] + [0] * (len(cols) - 1))
        model.fit(design(train, e, cols), y)
        p = model.predict_proba(design(test, e, cols))[:, 1]
        out[name] = _logit(p)
    return out


def run(f):
    """Corrected probabilities q_<method>_<event> for every test row, learned on earlier seasons only."""
    parts = []
    for name in FORECASTERS:
        d = f[f["forecaster"] == name].reset_index(drop=True)
        for season in sorted(d.loc[d["Season"] >= FIRST_TEST, "Season"].unique()):
            train, test = d[d["Season"] < season], d[d["Season"] == season].copy()
            keys = test["unit"] + "_" + test["frac"].astype(str)
            for e, total in TOTALS.items():
                for method, x in correct(train, test, e).items():
                    test[f"q_{method}_{e}"] = renormalise(x, keys, total)
            parts.append(test)
            print(f"  {name} {season}: trained on {train['unit'].nunique()} division-seasons", flush=True)
    out = pd.concat(parts, ignore_index=True)
    for m in METHODS:
        for e in EVENTS:
            y, q = out[f"y_{e}"], out[f"q_{m}_{e}"]
            qc = q.clip(EPS, 1 - EPS)
            out[f"brier_{m}_{e}"] = (q - y) ** 2
            out[f"log_{m}_{e}"] = -np.where(y, np.log(qc), np.log(1 - qc))
    return out


def scores(out):
    rows = []
    for (name, frac), d in out.groupby(["forecaster", "frac"]):
        for e in EVENTS:
            for m in METHODS:
                rows.append({"forecaster": name, "frac": frac, "event": e, "method": m,
                             "brier": d[f"brier_{m}_{e}"].mean(), "log": d[f"log_{m}_{e}"].mean()})
    return pd.DataFrame(rows)


def compare(out, rng):
    rows = []
    for (name, frac), d in out.groupby(["forecaster", "frac"]):
        u = d.groupby("unit")
        for e in EVENTS:
            for score in ("brier", "log"):
                for a, b in COMPARISONS:
                    diff = (u[f"{score}_{a}_{e}"].mean() - u[f"{score}_{b}_{e}"].mean()).to_numpy()
                    boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
                    p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)
                    rows.append({"forecaster": name, "frac": frac, "event": e, "score": score, "a": a, "b": b,
                                 "change": diff.mean(), "rel_change": diff.mean() / u[f"{score}_{b}_{e}"].mean().mean(),
                                 "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    return res


def pooled(out, rng):
    """All cut-offs together: one difference per division-season, averaged over cut-offs."""
    rows = []
    for name, d in out.groupby("forecaster"):
        u = d.groupby("unit")
        for e in EVENTS:
            for score in ("brier", "log"):
                for a, b in COMPARISONS:
                    diff = (u[f"{score}_{a}_{e}"].mean() - u[f"{score}_{b}_{e}"].mean()).to_numpy()
                    boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
                    p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)
                    rows.append({"forecaster": name, "event": e, "score": score, "a": a, "b": b,
                                 "change": diff.mean(), "rel_change": diff.mean() / u[f"{score}_{b}_{e}"].mean().mean(),
                                 "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": p})
    # is the learned combination (results_u + market probability) better than the market forecaster alone?
    m = out[out.forecaster == "market_u"].set_index(["unit", "frac", "team"])
    r = out[out.forecaster == "results_u"].set_index(["unit", "frac", "team"]).reindex(m.index)
    for e in EVENTS:
        for score in ("brier", "log"):
            diff = (r[f"{score}_gbm_table_{e}"] - m[f"{score}_raw_{e}"]).groupby(level="unit").mean().to_numpy()
            boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
            p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)
            base = m[f"{score}_raw_{e}"].groupby(level="unit").mean().mean()
            rows.append({"forecaster": "results_u gbm_table vs market_u raw", "event": e, "score": score,
                         "a": "gbm_table", "b": "market_raw", "change": diff.mean(), "rel_change": diff.mean() / base,
                         "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    return res


def slopes(out):
    rows = []
    for (name, frac), d in out.groupby(["forecaster", "frac"]):
        for e in EVENTS:
            y = d[f"y_{e}"].to_numpy(float)
            for m in METHODS:
                p = d[f"q_{m}_{e}"].to_numpy()
                keep = (p >= 0.01) & (p <= 0.99)
                rows.append({"forecaster": name, "frac": frac, "event": e, "method": m,
                             "slope": recalibration(p[keep], y[keep])[1]})
    return pd.DataFrame(rows)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {("logistic", "raw"): "#7a7a7a", ("gbm_state", "logistic"): "#1f5fa8", ("gbm_table", "gbm_state"): "#c0561b"}
    labels = {("logistic", "raw"): "Logistic vs raw", ("gbm_state", "logistic"): "Boosting with table vs logistic",
              ("gbm_table", "gbm_state"): "Adding the other forecaster"}
    shift = {("logistic", "raw"): -0.012, ("gbm_state", "logistic"): 0, ("gbm_table", "gbm_state"): 0.012}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for i, name in enumerate(FORECASTERS):
        for j, e in enumerate(EVENTS):
            ax = axes[i, j]
            for (a, b), c in colours.items():
                s = res[(res.forecaster == name) & (res.event == e) & (res.score == "brier")
                        & (res.a == a) & (res.b == b)].sort_values("frac")
                x = s["frac"] + shift[(a, b)]
                ax.errorbar(x, s["change"] * 1000, yerr=[(s["change"] - s["ci_low"]) * 1000,
                            (s["ci_high"] - s["change"]) * 1000], fmt="o-", ms=3.5, lw=1.2, capsize=2,
                            color=c, label=labels[(a, b)])
            ax.axhline(0, color="#9a9a9a", lw=1)
            ax.set_title(f"{NAMES[name]}: P({EVENTS[e]})", fontsize=10)
            if j == 0:
                ax.set_ylabel("Brier change x1000\n(below 0 = better)")
            if i == 1:
                fr = sorted(res["frac"].unique())
                ax.set_xticks(fr, [f"{x * 100:g}%" for x in fr], fontsize=8)
                ax.set_xlabel("Share of the season played")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.text(0.99, 0.01, "Bars: unadjusted 95% bootstrap intervals; formal tests are pooled over cut-offs "
             "(ml_recalibration_pooled.csv)", ha="right", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_ml_recalibration.png", dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(23)
    f = features(load(("forecasts_tuning.parquet", "forecasts.parquet")))
    out = run(f)
    sc = scores(out)
    sc.to_csv(OUT / "ml_recalibration_scores.csv", index=False)
    res = compare(out, rng)
    res.to_csv(OUT / "ml_recalibration_tests.csv", index=False)
    pool = pooled(out, rng)
    pool.to_csv(OUT / "ml_recalibration_pooled.csv", index=False)
    sl = slopes(out)
    sl.to_csv(OUT / "ml_recalibration_slopes.csv", index=False)
    figure(res)

    pd.set_option("display.width", 250)
    print("\nBrier score x1000 on the test seasons")
    print((sc.pivot_table(index=["forecaster", "event", "frac"], columns="method", values="brier")[METHODS] * 1000).round(2))
    print("\nAll cut-offs pooled (relative change, Holm p)")
    print(pool.assign(rel=lambda d: (d.rel_change * 100).round(2), p_holm=lambda d: d.p_holm.round(4))
          [["forecaster", "event", "score", "a", "b", "rel", "p_holm"]].to_string(index=False))
    print(f"\nPer cut-off cells ({len(res)} tests; with 10,000 draws the smallest Holm p is {len(res) / N_BOOT:.3f},"
          " so cells are descriptive: unadjusted p < 0.05)")
    for score in ("brier", "log"):
        r = res[res.score == score].assign(p_holm=lambda d: d.p)
        for a, b in COMPARISONS:
            s = r[(r.a == a) & (r.b == b) & (r.p_holm < 0.05)]
            print(f"{score}: {a} vs {b}: {len(s)} of {len(r) // len(COMPARISONS)} cut-off x event cells with p < 0.05;"
                  f" better {(s.change < 0).sum()}, worse {(s.change > 0).sum()}")
    print("\nCalibration slope on the test seasons")
    print(sl.pivot_table(index=["event", "frac"], columns=["forecaster", "method"], values="slope").round(2))


if __name__ == "__main__":
    main()
