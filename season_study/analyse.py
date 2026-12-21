"""Phase 4: scores, significance tests, calibration and splits for the season forecasts.

    python season_study/analyse.py

Reads data/forecasts.parquet and writes tables (CSV) and figures (PNG) to season_study/results/.

Scores (lower is better)
  rps         ranked probability score of the final-position distribution, averaged over teams
              (the rank probability score of Van Eetvelde, Hvattum and Ley, 2021)
  brier_*     Brier score of P(title), P(top 4), P(bottom 3)
  log_*       log score of the same events (probabilities clipped at 1/5000, one simulated season)

Inference: every division-season is one unit. Score differences are averaged within each
division-season, resampled over division-seasons (bootstrap, 10,000 draws) and Holm-corrected
across all reported comparisons.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.leagues import LEAGUES  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "results"
ORDER = ["equal", "results", "results_u", "market", "market_u"]
NAMES = {"equal": "Equal strength", "results": "Results", "results_u": "Results + uncertainty",
         "market": "Market", "market_u": "Market + uncertainty"}
EVENTS = {"title": "title", "top4": "top 4", "bot3": "bottom 3"}
COMPARISONS = [  # (A, B): is A better than B?
    ("results_u", "results"), ("market_u", "market"),
    ("market", "results"), ("market_u", "results_u"),
    ("results", "equal"), ("market", "equal"),
]
N_BOOT = 10_000
EPS = 1 / 5000


def load(files=("forecasts.parquet",)):
    f = pd.concat([pd.read_parquet(DATA / name) for name in files if (DATA / name).exists()], ignore_index=True)
    pcols = sorted([c for c in f.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    P = np.nan_to_num(f[pcols].to_numpy())
    n = f["n_teams"].to_numpy()
    pos = np.arange(1, P.shape[1] + 1)
    truth = pos[None, :] >= f["final_pos"].to_numpy()[:, None]
    valid = pos[None, :] <= n[:, None]
    f["rps"] = np.where(valid, (np.cumsum(P, 1) - truth) ** 2, 0).sum(1) / (n - 1)
    f["p_title"], f["y_title"] = P[:, 0], f["final_pos"] == 1
    f["p_top4"], f["y_top4"] = P[:, :4].sum(1), f["final_pos"] <= 4
    f["p_bot3"] = np.where(pos[None, :] > (n - 3)[:, None], P, 0).sum(1)
    f["y_bot3"] = f["final_pos"] > n - 3
    for e in EVENTS:
        p, y = f[f"p_{e}"].clip(EPS, 1 - EPS), f[f"y_{e}"]
        f[f"brier_{e}"] = (f[f"p_{e}"] - y) ** 2
        f[f"log_{e}"] = -np.where(y, np.log(p), np.log(1 - p))
    f["tier"] = f["Div"].map(lambda d: LEAGUES[d][2])
    f["unit"] = f["Div"] + "_" + f["Season"].astype(str)
    return f.drop(columns=pcols)


METRICS = ["rps", "brier_title", "brier_top4", "brier_bot3", "log_title", "log_top4", "log_bot3"]


def unit_means(f):
    """Mean score of each forecaster in each division-season and cut-off."""
    return f.groupby(["unit", "frac", "forecaster"])[METRICS].mean()


def score_table(u):
    return u.groupby(["frac", "forecaster"]).mean()


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def significance(u, rng):
    """Bootstrap over division-seasons of the mean score difference A - B, for each comparison."""
    rows = []
    wide = u.unstack("forecaster")
    for frac, block in wide.groupby(level="frac"):
        units = block.shape[0]
        idx = rng.integers(0, units, size=(N_BOOT, units))
        for metric in ["rps", "brier_title", "brier_bot3", "log_title", "log_bot3"]:
            for a, b in COMPARISONS:
                d = (block[(metric, a)] - block[(metric, b)]).to_numpy()
                boot = d[idx].mean(1)
                p = 2 * min((boot >= 0).mean(), (boot <= 0).mean())
                rows.append({"frac": frac, "metric": metric, "A": a, "B": b, "diff": d.mean(),
                             "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                             "p": max(p, 1 / N_BOOT), "units": units})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def recalibration(p, y):
    """Logistic recalibration y ~ a + b * logit(p): b < 1 means overconfident, b > 1 underconfident."""
    x = _logit(p)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu) + 1e-12
        step = np.linalg.solve(X.T @ (w[:, None] * X) + 1e-9 * np.eye(2), X.T @ (y - mu))
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def calibration(f, rng, n_boot=500):
    """Recalibration slope (with bootstrap CI over division-seasons) for each event, cut-off and forecaster."""
    rows = []
    units = f["unit"].unique()
    for (frac, name), d in f.groupby(["frac", "forecaster"]):
        by_unit = {k: v for k, v in d.groupby("unit")}
        for e in EVENTS:
            p, y = d[f"p_{e}"].to_numpy(), d[f"y_{e}"].to_numpy(float)
            a, b = recalibration(p, y)
            slopes = []
            for _ in range(n_boot):
                pick = rng.choice(units, size=len(units))
                dd = pd.concat([by_unit[k] for k in pick])
                slopes.append(recalibration(dd[f"p_{e}"].to_numpy(), dd[f"y_{e}"].to_numpy(float))[1])
            rows.append({"frac": frac, "forecaster": name, "event": e, "intercept": a, "slope": b,
                         "slope_low": np.quantile(slopes, 0.025), "slope_high": np.quantile(slopes, 0.975),
                         "mean_p": p.mean(), "rate": y.mean()})
    return pd.DataFrame(rows)


def reliability(f, fracs=(0, 0.25, 0.5)):
    """Isotonic (CORP) reliability curves: calibrated probability as a function of forecast probability."""
    from sklearn.isotonic import IsotonicRegression
    rows = []
    for (frac, name), d in f[f["frac"].isin(fracs)].groupby(["frac", "forecaster"]):
        for e in EVENTS:
            p, y = d[f"p_{e}"].to_numpy(), d[f"y_{e}"].to_numpy(float)
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
            grid = np.linspace(0, 1, 101)
            rows += [{"frac": frac, "forecaster": name, "event": e, "p": g, "calibrated": c}
                     for g, c in zip(grid, iso.predict(grid))]
            # decomposition of the Brier score: miscalibration, discrimination, uncertainty
            c = iso.predict(p)
            rows.append({"frac": frac, "forecaster": name, "event": e, "p": np.nan, "calibrated": np.nan,
                         "MCB": np.mean((p - y) ** 2) - np.mean((c - y) ** 2),
                         "DSC": np.mean((y.mean() - y) ** 2) - np.mean((c - y) ** 2),
                         "UNC": np.mean((y.mean() - y) ** 2)})
    return pd.DataFrame(rows)


def splits(f):
    """RPS by tier and by league size, relative to the equal-strength baseline (skill score)."""
    f = f.assign(level=np.where(f["tier"] == 1, "top tier", "lower tiers"),
                 size=np.where(f["n_teams"] <= 20, "16-20 teams", "21-24 teams"))
    out = []
    for by in ("level", "size"):
        m = f.groupby([by, "unit", "frac", "forecaster"])["rps"].mean().groupby([by, "frac", "forecaster"]).mean()
        t = m.unstack("forecaster")
        skill = 1 - t[ORDER].div(t["equal"], axis=0)
        out.append(skill.reset_index().rename(columns={by: "group"}).assign(split=by))
    return pd.concat(out)


def figures(scores, cal, rel, sp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"equal": "#9a9a9a", "results": "#7aa6d6", "results_u": "#1f5fa8",
               "market": "#f2a65a", "market_u": "#c0561b"}
    pct = lambda fr: [f"{x * 100:g}%" for x in fr]  # noqa: E731

    # 1. skill over the season
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    rps = scores["rps"].unstack("forecaster")
    for k in ORDER[1:]:
        ax.plot(rps.index, 1 - rps[k] / rps["equal"], marker="o", color=colours[k], label=NAMES[k])
    ax.axhline(0, color="#9a9a9a", lw=1)
    ax.set_xticks(rps.index, pct(rps.index))
    ax.set_xlabel("Share of the season played")
    ax.set_ylabel("Skill vs equal strength (1 − RPS ratio)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_skill_by_cutoff.png", dpi=200)
    plt.close(fig)

    # 2. reliability of P(title) and P(bottom 3) before the season
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    curves = rel.dropna(subset=["p"])
    for ax, e in zip(axes, ["title", "bot3"]):
        for k in ["results", "results_u", "market", "market_u"]:
            c = curves[(curves["frac"] == 0) & (curves["forecaster"] == k) & (curves["event"] == e)]
            ax.plot(c["p"], c["calibrated"], color=colours[k], label=NAMES[k],
                    ls="--" if not k.endswith("_u") else "-")
        ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=1)
        ax.set_title(f"P({EVENTS[e]}) before the season")
        ax.set_xlabel("Forecast probability")
    axes[0].set_ylabel("Observed frequency (isotonic fit)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_reliability_preseason.png", dpi=200)
    plt.close(fig)

    # 3. recalibration slope over the season
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.4), sharey=True)
    for ax, e in zip(axes, ["title", "bot3"]):
        for k in ORDER:
            c = cal[(cal["forecaster"] == k) & (cal["event"] == e)].sort_values("frac")
            if k == "equal":  # every team has the same probability before the season: slope undefined
                c = c[c["frac"] > 0]
            ax.plot(c["frac"], c["slope"], marker="o", color=colours[k], label=NAMES[k])
            ax.fill_between(c["frac"], c["slope_low"], c["slope_high"], color=colours[k], alpha=0.12)
        ax.axhline(1, color="#9a9a9a", lw=1)
        ax.set_xticks(sorted(cal["frac"].unique()), pct(sorted(cal["frac"].unique())), rotation=45)
        ax.set_title(f"P({EVENTS[e]})")
        ax.set_xlabel("Share of the season played")
    axes[0].set_ylabel("Recalibration slope (95% CI)")
    axes[1].legend(frameon=False)
    fig.text(0.5, -0.02, "Slope < 1: overconfident; slope > 1: too cautious", ha="center", va="top", fontsize="small")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_calibration_slope.png", dpi=200)
    plt.close(fig)

    # 4. skill by tier
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.6), sharey=True)
    groups = {"level": [("top tier", "-"), ("lower tiers", "--")],
              "size": [("16-20 teams", "-"), ("21-24 teams", "--")]}  # solid = mostly top tier in both panels
    for ax, split in zip(axes, ["level", "size"]):
        s = sp[sp["split"] == split]
        for (g, ls) in groups[split]:
            t = s[s["group"] == g].set_index("frac")
            for k in ["results_u", "market_u"]:
                ax.plot(t.index, t[k], ls=ls, marker="o", color=colours[k], label=f"{NAMES[k]}, {g}")
        ax.axhline(0, color="#9a9a9a", lw=1)
        ax.set_xticks(t.index, pct(t.index), rotation=45)
        ax.set_xlabel("Share of the season played")
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=colours[k], marker="o", label=NAMES[k]) for k in ["results_u", "market_u"]]
        handles += [Line2D([], [], color="#555555", ls=ls, label=g.replace("-", "–")) for g, ls in groups[split]]
        ax.legend(handles=handles, frameon=False, loc="upper right")
    axes[0].set_ylabel("Skill vs equal strength")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_skill_by_division_type.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    f = load()
    u = unit_means(f)
    scores = score_table(u)
    scores.to_csv(OUT / "scores.csv")
    sig = significance(u, rng)
    sig.to_csv(OUT / "significance.csv", index=False)
    cal = calibration(f, rng)
    cal.to_csv(OUT / "calibration_slopes.csv", index=False)
    rel = reliability(f)
    rel.to_csv(OUT / "reliability.csv", index=False)
    sp = splits(f)
    sp.to_csv(OUT / "skill_by_division_type.csv", index=False)
    figures(scores, cal, rel, sp)

    pd.set_option("display.width", 250)
    print("RPS of final positions"); print(scores["rps"].unstack()[ORDER].round(4), "\n")
    print("Significance (RPS)"); print(sig[sig.metric == "rps"][["frac", "A", "B", "diff", "ci_low", "ci_high", "p_holm"]].round(5).to_string(index=False), "\n")
    print("Recalibration slopes (title, bottom 3)")
    print(cal[cal.event.isin(["title", "bot3"])].pivot_table(index=["event", "frac"], columns="forecaster", values="slope")[ORDER].round(2), "\n")
    dec = rel.dropna(subset=["MCB"])
    print("Brier decomposition before the season (MCB = miscalibration)")
    print(dec[dec.frac == 0].pivot_table(index="event", columns="forecaster", values="MCB")[ORDER].round(5), "\n")
    print("Skill vs equal strength by division type")
    print(sp.set_index(["split", "group", "frac"])[["results_u", "market_u"]].round(3).to_string())


if __name__ == "__main__":
    main()
