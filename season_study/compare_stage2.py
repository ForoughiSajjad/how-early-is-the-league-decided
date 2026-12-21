"""Stage 2 on the test seasons: does drift in team strength during the season help?

    python season_study/run_forecasts.py --stage2
    python season_study/compare_stage2.py

Comparisons (A better than B?), at every cut-off and pooled over cut-offs, Holm-corrected:
  results_rw vs results_s1   random-walk drift, results ratings
  market_rw  vs market_s1    random-walk drift, market ratings
  blend_rw   vs blend_s1     random-walk drift, blend
  market_ml  vs market_s1    learned drift (drift_ml.py), market ratings
  market_ml  vs market_rw    learned against random-walk drift
  market_ml  vs market_u     against the original best forecaster
Writes season_study/results/stage2_*.csv and fig8_stage2.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import OUT, load, unit_means  # noqa: E402
from compare_stage1 import compare, slopes  # noqa: E402

COMPARISONS = [("results_rw", "results_s1"), ("market_rw", "market_s1"), ("blend_rw", "blend_s1"),
               ("market_ml", "market_s1"), ("market_ml", "market_rw"), ("market_ml", "market_u")]
ORDER = ["market_u", "market_s1", "market_rw", "market_ml", "blend_s1", "blend_rw", "results_s1", "results_rw"]


def figure(per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = {("market_rw", "market_s1"): ("#7a7a7a", "Market: random-walk drift vs none"),
            ("market_ml", "market_s1"): ("#c0561b", "Market: learned drift vs none"),
            ("results_rw", "results_s1"): ("#1f5fa8", "Results: random-walk drift vs none")}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, metric in zip(axes, ["rps", "brier_title", "brier_bot3"]):
        for i, ((a, b), (c, label)) in enumerate(show.items()):
            s = per[(per.metric == metric) & (per.A == a) & (per.B == b)].sort_values("frac")
            x, k = s["frac"] + (i - 1) * 0.01, s["rel"] / s["diff"] * 100
            ax.errorbar(x, s["rel"] * 100, yerr=[(s["diff"] - s["ci_low"]) * k, (s["ci_high"] - s["diff"]) * k],
                        fmt="o-", ms=3.5, lw=1.2, capsize=2, color=c, label=label)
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
    fig.savefig(OUT / "fig8_stage2.png", dpi=200)
    plt.close(fig)


def main():
    rng = np.random.default_rng(37)
    f = load(("forecasts.parquet", "forecasts_stage1.parquet", "forecasts_stage2.parquet"))
    f = f[f["forecaster"].isin(ORDER)]
    u = unit_means(f)
    scores = u.groupby(["frac", "forecaster"]).mean()
    scores.to_csv(OUT / "stage2_scores.csv")
    per, pooled = compare(u, rng, COMPARISONS)
    per.to_csv(OUT / "stage2_tests.csv", index=False)
    pooled.to_csv(OUT / "stage2_pooled.csv", index=False)
    sl = slopes(f)
    sl.to_csv(OUT / "stage2_slopes.csv", index=False)
    figure(per)

    pd.set_option("display.width", 250)
    print("Position RPS on the test seasons")
    print(scores["rps"].unstack("forecaster")[ORDER].round(5))
    print("\nPooled over cut-offs: relative change (%) and Holm p")
    pv = pooled.assign(rel=lambda d: (d.rel * 100).round(2), p_holm=lambda d: d.p_holm.round(4))
    print(pv.pivot_table(index=["A", "B"], columns="metric", values=["rel", "p_holm"]).to_string())
    for metric in ("rps", "brier_title", "brier_bot3"):
        print(f"\nPer cut-off, {metric}: relative change (%), * = Holm p < 0.05")
        r = per[per.metric == metric].assign(
            cell=lambda d: (d.rel * 100).round(2).astype(str) + np.where(d.p_holm < 0.05, "*", ""))
        print(r.pivot_table(index="frac", columns=["A", "B"], values="cell", aggfunc="first").to_string())
    print("\nCalibration slope, title and bottom 3")
    print(sl[sl.event != "top4"].pivot_table(index=["event", "frac"], columns="forecaster", values="slope")[ORDER].round(2))


if __name__ == "__main__":
    main()
