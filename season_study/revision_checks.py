"""Checks added in the revision before submission. Reads saved forecasts only (seconds).

    python season_study/revision_checks.py

Writes to season_study/results/:
  revision_shin_fix.csv        Section 9, Table 4: title slopes and RPS change of the Shin + stretch fix
  revision_tier_tests.csv      Section 8: bootstrap tests by tier, one Holm family of 32
  revision_holm_both_stages.csv Section 10: Holm across both stages (pooled family of 70)
  revision_preseason_p.csv     Section 10: pre-season p-values with 200,000 bootstrap draws
  revision_pit.csv             Section 9: PIT of final positions (is the simulated spread too wide?)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse as A  # noqa: E402

DATA, OUT = A.DATA, A.OUT
N_BOOT = 10_000


def boot(d, rng, n=N_BOOT):
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bm = d[idx].mean(1)
    p = max(2 * min((bm >= 0).mean(), (bm <= 0).mean()), 1 / n)
    return d.mean(), np.quantile(bm, 0.025), np.quantile(bm, 0.975), p


def shin_fix(f, fx, rng):
    rows = []
    for name, d in [("original", f[f.forecaster.isin(["market", "market_u"])]), ("fix", fx)]:
        for (fr, k), g in d[d.frac.isin([0.75, 0.875])].groupby(["frac", "forecaster"]):
            rows.append({"version": name, "frac": fr, "forecaster": k,
                         "title_slope": A.recalibration(g.p_title.to_numpy(), g.y_title.to_numpy(float))[1]})
    slopes = pd.DataFrame(rows)
    u = f.groupby(["unit", "frac", "forecaster"]).rps.mean().unstack().join(
        fx.groupby(["unit", "frac", "forecaster"]).rps.mean().unstack())
    rows = []
    for fr, blk in u.groupby(level="frac"):
        for a, b in [("market_fix", "market"), ("market_u_fix", "market_u")]:
            m, lo, hi, p = boot((blk[a] - blk[b]).to_numpy(), rng)
            rows.append({"frac": fr, "A": a, "B": b, "diff": m, "ci_low": lo, "ci_high": hi, "p": p})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = A.holm(tests.p)
    return pd.concat([slopes.assign(table="slopes"), tests.assign(table="rps_tests")])


def tier_tests(f, rng):
    f = f.assign(level=np.where(f.tier == 1, "top", "lower"))
    u = f.groupby(["level", "unit", "frac", "forecaster"]).rps.mean().unstack()
    rows = []
    for (lv, fr), blk in u.groupby(level=["level", "frac"]):
        for a, b in [("market_u", "results_u"), ("results_u", "equal")]:
            m, lo, hi, p = boot((blk[a] - blk[b]).to_numpy(), rng)
            rows.append({"level": lv, "frac": fr, "A": a, "B": b, "diff": m, "ci_low": lo, "ci_high": hi,
                         "p": p, "units": len(blk)})
    out = pd.DataFrame(rows)
    out["p_holm"] = A.holm(out.p)
    return out


def holm_both_stages():
    res = OUT
    pooled = pd.concat([pd.read_csv(res / "stage1_pooled.csv").assign(stage=1),
                        pd.read_csv(res / "stage2_pooled.csv").assign(stage=2)])
    pooled["p_holm_both"] = A.holm(pooled.p)
    return pooled


def preseason_p(rng, draws=200_000):
    g = A.load(("forecasts.parquet", "forecasts_stage1.parquet", "forecasts_stage2.parquet"))
    g0 = g[g.frac == 0].groupby(["unit", "forecaster"]).rps.mean().unstack()
    rows = []
    for a, b in [("blend_s1", "market_u"), ("market_ml", "market_s1"), ("market_ml", "market_u")]:
        d = (g0[a] - g0[b]).to_numpy()
        bm = np.concatenate([d[rng.integers(0, len(d), size=(20_000, len(d)))].mean(1) for _ in range(draws // 20_000)])
        p = max(2 * min((bm >= 0).mean(), (bm <= 0).mean()), 1 / draws)
        rows.append({"A": a, "B": b, "rel": d.mean() / g0[b].mean(), "p": p,
                     "p_bonferroni_560": min(1, 560 * p)})  # upper bound on Holm over both stages, 560 tests
    return pd.DataFrame(rows)


def pit(rng):
    raw = pd.read_parquet(DATA / "forecasts.parquet")
    pcols = [c for c in raw.columns if c.startswith("p") and c[1:].isdigit()]
    P = np.nan_to_num(raw[sorted(pcols, key=lambda c: int(c[1:]))].to_numpy())
    k = raw.final_pos.to_numpy()
    cdf = np.cumsum(P, 1)
    i = np.arange(len(k))
    upper = cdf[i, k - 1]
    lower = np.where(k > 1, cdf[i, np.clip(k - 2, 0, None)], 0)
    raw["pit"] = lower + rng.random(len(k)) * (upper - lower)  # randomised PIT of a discrete forecast
    raw["unit"] = raw.Div + "_" + raw.Season.astype(str)
    rows = []
    for (fr, fc), d in raw[raw.frac.isin([0.5, 0.75, 0.875])].groupby(["frac", "forecaster"]):
        for grp, dd in [("all teams", d), ("top three at the cut-off", d[d.pos_now <= 3])]:
            units = dd.unit.unique()
            by = {u: x.pit.to_numpy() for u, x in dd.groupby("unit")}
            bs = [np.var(np.concatenate([by[u] for u in rng.choice(units, len(units))]), ddof=1) * 12
                  for _ in range(300)]
            rows.append({"frac": fr, "forecaster": fc, "group": grp, "n": len(dd),
                         "var_ratio": dd.pit.var() * 12,  # 1 if calibrated; < 1: simulated spread too wide
                         "ci_low": np.quantile(bs, 0.025), "ci_high": np.quantile(bs, 0.975),
                         "central_half": ((dd.pit > 0.25) & (dd.pit < 0.75)).mean()})
    return pd.DataFrame(rows)


def main():
    f = A.load()
    fx = A.load(("forecasts_fix.parquet",))
    shin_fix(f, fx, np.random.default_rng(2026)).to_csv(OUT / "revision_shin_fix.csv", index=False)
    tier_tests(f, np.random.default_rng(2026)).to_csv(OUT / "revision_tier_tests.csv", index=False)
    holm_both_stages().to_csv(OUT / "revision_holm_both_stages.csv", index=False)
    preseason_p(np.random.default_rng(7)).to_csv(OUT / "revision_preseason_p.csv", index=False)
    pit(np.random.default_rng(1)).to_csv(OUT / "revision_pit.csv", index=False)
    print("written to", OUT)


if __name__ == "__main__":
    main()
