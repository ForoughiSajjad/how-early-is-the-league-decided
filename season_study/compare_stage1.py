"""Stage 1 on the test seasons: do better pre-season information and a results / market blend help?

    python season_study/run_forecasts.py --stage1
    python season_study/compare_stage1.py

Comparisons (A better than B?), each at every cut-off and pooled over cut-offs:
  results_s1 vs results_u    carry-over and priors for new teams, results ratings
  market_s1  vs market_u     the same, market ratings
  blend_s1   vs market_u     the blend against the best original forecaster
  blend_s1   vs market_s1    what the blend adds to the improved market ratings
Bootstrap over division-seasons (10,000 draws), Holm-corrected within the per-cut-off family and
within the pooled family. Writes season_study/results/stage1_*.csv and fig7_stage1.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import METRICS, N_BOOT, NAMES, OUT, _logit, holm, load, recalibration, unit_means  # noqa: E402

COMPARISONS = [("results_s1", "results_u"), ("market_s1", "market_u"), ("blend_s1", "market_u"),
               ("blend_s1", "market_s1")]
NAMES = {**NAMES, "results_s1": "Results, stage 1", "market_s1": "Market, stage 1", "blend_s1": "Blend, stage 1"}


def _test(d, rng):
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    p = max(2 * min((boot >= 0).mean(), (boot <= 0).mean()), 1 / N_BOOT)
    return np.quantile(boot, 0.025), np.quantile(boot, 0.975), p


def compare(u, rng, comparisons=COMPARISONS):
    wide = u.unstack("forecaster")
    per, pooled = [], []
    for metric in METRICS:
        for a, b in comparisons:
            diff = (wide[(metric, a)] - wide[(metric, b)])
            for frac, d in diff.groupby(level="frac"):
                lo, hi, p = _test(d.to_numpy(), rng)
                per.append({"frac": frac, "metric": metric, "A": a, "B": b, "diff": d.mean(),
                            "rel": d.mean() / wide[(metric, b)].xs(frac, level="frac").mean(),
                            "ci_low": lo, "ci_high": hi, "p": p})
            d = diff.groupby(level="unit").mean()
            lo, hi, p = _test(d.to_numpy(), rng)
            pooled.append({"metric": metric, "A": a, "B": b, "diff": d.mean(),
                           "rel": d.mean() / wide[(metric, b)].groupby(level="unit").mean().mean(),
                           "ci_low": lo, "ci_high": hi, "p": p})
    per, pooled = pd.DataFrame(per), pd.DataFrame(pooled)
    per["p_holm"], pooled["p_holm"] = holm(per["p"]), holm(pooled["p"])
    return per, pooled


def slopes(f):
    rows = []
    for (frac, name), d in f.groupby(["frac", "forecaster"]):
        for e in ("title", "top4", "bot3"):
            p, y = d[f"p_{e}"].to_numpy(), d[f"y_{e}"].to_numpy(float)
            keep = (p >= 0.01) & (p <= 0.99)
            rows.append({"frac": frac, "forecaster": name, "event": e, "slope": recalibration(p[keep], y[keep])[1]})
    return pd.DataFrame(rows)


def figure(per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {("results_s1", "results_u"): "#1f5fa8", ("market_s1", "market_u"): "#c0561b",
               ("blend_s1", "market_u"): "#2a8a4a"}
    labels = {("results_s1", "results_u"): "Results: stage 1 vs original",
              ("market_s1", "market_u"): "Market: stage 1 vs original",
              ("blend_s1", "market_u"): "Blend vs original market"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric in zip(axes, ["rps", "brier_title", "brier_bot3"]):
        for i, ((a, b), c) in enumerate(colours.items()):
            s = per[(per.metric == metric) & (per.A == a) & (per.B == b)].sort_values("frac")
            x = s["frac"] + (i - 1) * 0.01
            ax.errorbar(x, s["rel"] * 100, yerr=[(s["diff"] - s["ci_low"]) / s["diff"] * s["rel"] * 100,
                        (s["ci_high"] - s["diff"]) / s["diff"] * s["rel"] * 100], fmt="o-", ms=3.5, lw=1.2,
                        capsize=2, color=c, label=labels[(a, b)])
            sig = s[s.p_holm < 0.05]
            ax.scatter(sig["frac"] + (i - 1) * 0.01, sig["rel"] * 100, s=70, facecolors="none", edgecolors=c)
        ax.axhline(0, color="#9a9a9a", lw=1)
        fr = sorted(per["frac"].unique())
        ax.set_xticks(fr, [f"{x * 100:g}%" for x in fr], fontsize=8)
        ax.set_xlabel("Share of the season played")
        ax.set_title({"rps": "Position RPS", "brier_title": "Brier, title", "brier_bot3": "Brier, bottom 3"}[metric])
    axes[0].set_ylabel("Change in score, % (below 0 = better)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.99, 0.01, "Circled: significant after Holm correction", ha="right", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "fig7_stage1.png", dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(31)
    f = load(("forecasts.parquet", "forecasts_stage1.parquet"))
    f = f[f["forecaster"].isin(["results_u", "market_u", "results_s1", "market_s1", "blend_s1"])]
    u = unit_means(f)
    scores = u.groupby(["frac", "forecaster"]).mean()
    scores.to_csv(OUT / "stage1_scores.csv")
    per, pooled = compare(u, rng)
    per.to_csv(OUT / "stage1_tests.csv", index=False)
    pooled.to_csv(OUT / "stage1_pooled.csv", index=False)
    sl = slopes(f)
    sl.to_csv(OUT / "stage1_slopes.csv", index=False)
    figure(per)

    pd.set_option("display.width", 250)
    order = ["results_u", "results_s1", "market_u", "market_s1", "blend_s1"]
    print("Position RPS on the test seasons")
    print(scores["rps"].unstack("forecaster")[order].round(5))
    print("\nPooled over cut-offs: relative change (%), Holm p")
    print(pooled.assign(rel=lambda d: (d.rel * 100).round(2), p_holm=lambda d: d.p_holm.round(4))
          .pivot_table(index="metric", columns=["A", "B"], values=["rel", "p_holm"]).round(4).T.to_string())
    print("\nPer cut-off, RPS: relative change (%), * = Holm p < 0.05")
    r = per[per.metric == "rps"].assign(cell=lambda d: (d.rel * 100).round(2).astype(str) + np.where(d.p_holm < 0.05, "*", ""))
    print(r.pivot_table(index="frac", columns=["A", "B"], values="cell", aggfunc="first"))
    print("\nCalibration slope, title and bottom 3")
    print(sl[sl.event != "top4"].pivot_table(index=["event", "frac"], columns="forecaster", values="slope")[order].round(2))


if __name__ == "__main__":
    main()
