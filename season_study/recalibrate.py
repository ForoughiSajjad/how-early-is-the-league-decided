"""Recalibrate season-outcome probabilities: learned on the tuning seasons, tested on the test seasons.

    python season_study/run_forecasts.py --tuning   # forecasts for 2007-08 to 2011-12 (once)
    python season_study/recalibrate.py

For each forecaster, cut-off and event (title, top 4, bottom 3) a logistic recalibration
    logit q = a + b * logit p
is fitted on the tuning seasons. On the test seasons q is then shifted within each division-season so
that the probabilities still add up (one champion, four top-4 places, three bottom-3 places).
Scores before and after are compared with a bootstrap over division-seasons, Holm-corrected.

Writes season_study/results/recalibration_*.csv and fig5_recalibration.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import EPS, EVENTS, NAMES, ORDER, OUT, _logit, holm, load, recalibration  # noqa: E402

TOTALS = {"title": 1, "top4": 4, "bot3": 3}
N_BOOT = 10_000


def fit_maps(tuning):
    rows = []
    for (frac, name), d in tuning.groupby(["frac", "forecaster"]):
        for e in EVENTS:
            a, b = recalibration(d[f"p_{e}"].to_numpy(), d[f"y_{e}"].to_numpy(float))
            rows.append({"frac": frac, "forecaster": name, "event": e, "a": a, "b": b})
    return pd.DataFrame(rows)


def apply_maps(test, maps):
    """Recalibrated probabilities q_<event>, renormalised within each division-season and cut-off."""
    out = test.copy()
    m = maps.set_index(["frac", "forecaster", "event"])
    for e, total in TOTALS.items():
        q = np.empty(len(out))
        for (frac, name, unit), idx in out.groupby(["frac", "forecaster", "unit"]).groups.items():
            a, b = m.loc[(frac, name, e), ["a", "b"]]
            x = b * _logit(out.loc[idx, f"p_{e}"].to_numpy()) + a
            f = lambda c: (1 / (1 + np.exp(-(x + c)))).sum() - total  # noqa: E731
            c = brentq(f, -30, 30)
            q[out.index.get_indexer(idx)] = 1 / (1 + np.exp(-(x + c)))
        out[f"q_{e}"] = q
        y = out[f"y_{e}"]
        out[f"brier_q_{e}"] = (out[f"q_{e}"] - y) ** 2
        qc = out[f"q_{e}"].clip(EPS, 1 - EPS)
        out[f"log_q_{e}"] = -np.where(y, np.log(qc), np.log(1 - qc))
    return out


def compare(test, rng):
    rows = []
    for (frac, name), d in test.groupby(["frac", "forecaster"]):
        u = d.groupby("unit")
        for e in EVENTS:
            for score in ("brier", "log"):
                before = u[f"{score}_{e}"].mean().to_numpy()
                after = u[f"{score}_q_{e}"].mean().to_numpy()
                diff = after - before
                boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(1)
                p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)
                rows.append({"frac": frac, "forecaster": name, "event": e, "score": score,
                             "before": before.mean(), "after": after.mean(), "change": diff.mean(),
                             "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975), "p": p})
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    return res


def slopes(test):
    rows = []
    for (frac, name), d in test.groupby(["frac", "forecaster"]):
        for e in EVENTS:
            y = d[f"y_{e}"].to_numpy(float)
            for kind, col in (("before", f"p_{e}"), ("after", f"q_{e}")):
                p = d[col].to_numpy()
                keep = (p >= 0.01) & (p <= 0.99)
                rows.append({"frac": frac, "forecaster": name, "event": e, "when": kind,
                             "slope": recalibration(p[keep], y[keep])[1]})
    return pd.DataFrame(rows)


def figure(sl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"results_u": "#1f5fa8", "market_u": "#c0561b"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, e in zip(axes, ["title", "bot3"]):
        for k, c in colours.items():
            for when, ls in (("before", "--"), ("after", "-")):
                s = sl[(sl.forecaster == k) & (sl.event == e) & (sl.when == when)].sort_values("frac")
                ax.plot(s["frac"], s["slope"], ls=ls, marker="o", color=c, label=f"{NAMES[k]}, {when}")
        ax.axhline(1, color="#9a9a9a", lw=1)
        fr = sorted(sl["frac"].unique())
        ax.set_xticks(fr, [f"{x * 100:g}%" for x in fr], fontsize=8)
        ax.set_xlabel("Share of the season played")
        ax.set_title(f"P({EVENTS[e]}) on the test seasons")
    axes[0].set_ylabel("Recalibration slope (1 = calibrated)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_recalibration.png", dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(17)
    tuning = load(("forecasts_tuning.parquet",))
    test = load(("forecasts.parquet",))
    maps = fit_maps(tuning)
    maps.to_csv(OUT / "recalibration_maps.csv", index=False)
    test = apply_maps(test, maps)
    res = compare(test, rng)
    res.to_csv(OUT / "recalibration_scores.csv", index=False)
    sl = slopes(test)
    sl.to_csv(OUT / "recalibration_slopes.csv", index=False)
    figure(sl)

    pd.set_option("display.width", 250)
    print("Learned slope b (tuning seasons): > 1 means the raw forecasts were too cautious")
    print(maps.pivot_table(index=["event", "frac"], columns="forecaster", values="b")[ORDER].round(2), "\n")
    print("Test-season slope before -> after recalibration")
    piv = sl.pivot_table(index=["event", "frac"], columns=["forecaster", "when"], values="slope")
    print(piv[[(k, w) for k in ["results_u", "market_u"] for w in ("before", "after")]].round(2), "\n")
    print("Brier score change on the test seasons (negative = better), x1000, with Holm p")
    br = res[res.score == "brier"].assign(change=lambda d: d["change"] * 1000)
    print(br[br.forecaster.isin(["results", "results_u", "market", "market_u"])]
          .pivot_table(index=["event", "frac"], columns="forecaster", values="change").round(3))
    sig = br[(br.p_holm < 0.05)]
    print(f"\n{len(sig)} of {len(br)} Brier changes significant after Holm; better: {(sig.change < 0).sum()}, worse: {(sig.change > 0).sum()}")
    lg = res[res.score == "log"].assign(change=lambda d: d["change"] * 1000)
    sig = lg[(lg.p_holm < 0.05)]
    print(f"{len(sig)} of {len(lg)} log-score changes significant after Holm; better: {(sig.change < 0).sum()}, worse: {(sig.change > 0).sum()}")


if __name__ == "__main__":
    main()
