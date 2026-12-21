"""Robustness check: market forecasters that use no odds set after the cut-off (reviewer request).

The main market forecasters also fit the closing odds of the next n/2 matches. Those prices are set at
kick-off, after the cut-off, and when a cut-off falls inside a round some of them come after other matches
still to be played. This check reruns every market-based forecaster with only the odds of matches already
played, every setting unchanged:

    NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py            # -> data/forecasts_nr.parquet
    NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage1   # -> data/forecasts_stage1_nr.parquet
    NEXT_ROUND_ODDS=0 python season_study/drift_ml.py                 # -> data/drift_*_nr.parquet
    NEXT_ROUND_ODDS=0 python season_study/run_forecasts.py --stage2   # -> data/forecasts_stage2_nr.parquet
    python season_study/no_next_round.py

Writes results/revision_no_next_round.csv (Section 6, Table 7) and results/revision_no_next_round_stages.csv
(Section 10). Results-based forecasters do not use odds, so their original forecasts are used.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse as A  # noqa: E402

DATA, OUT = A.DATA, A.OUT
MARKET = ["market", "market_u", "market_s1", "blend_s1", "market_rw", "blend_rw", "market_ml"]


def boot(d, rng, n=10_000):
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bm = d[idx].mean(1)
    return d.mean(), np.quantile(bm, 0.025), np.quantile(bm, 0.975), max(2 * min((bm >= 0).mean(), (bm <= 0).mean()), 1 / n)


def unit_rps(files, rename=""):
    f = A.load(files)
    return f.assign(forecaster=f.forecaster + rename).groupby(["unit", "frac", "forecaster"]).rps.mean().unstack()


def main():
    orig = unit_rps(("forecasts.parquet", "forecasts_stage1.parquet", "forecasts_stage2.parquet"))
    nr = unit_rps(("forecasts_nr.parquet", "forecasts_stage1_nr.parquet", "forecasts_stage2_nr.parquet"), "_nr")
    u = orig.join(nr[[c for c in nr.columns if c[:-3] in MARKET]])
    for c in ["equal", "results", "results_u", "results_s1", "results_rw"]:  # no odds: same as the original
        u[c + "_nr"] = u[c]

    # Section 6: market against results ratings at each cut-off, and the change from dropping the next round
    rng = np.random.default_rng(2026)
    rows = []
    for fr, blk in u.groupby(level="frac"):
        for a, b in [("market_u_nr", "results_u"), ("market_nr", "results"), ("market_u_nr", "market_u")]:
            m, lo, hi, p = boot((blk[a] - blk[b]).to_numpy(), rng)
            rows.append({"frac": fr, "A": a, "B": b, "diff": m, "ci_low": lo, "ci_high": hi, "p": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = A.holm(t["p"].to_numpy())
    t.to_csv(OUT / "revision_no_next_round.csv", index=False)

    # Section 10: the stage comparisons from 1/8 on (before the season the market has no odds without the
    # first round's), pooled over cut-offs within each division-season, both with and without the next round
    late = u[u.index.get_level_values("frac") > 0].groupby(level="unit").mean()
    pairs = [("blend_s1", "market_u"), ("market_rw", "market_s1"), ("blend_rw", "blend_s1"),
             ("market_ml", "market_s1"), ("market_ml", "market_u"), ("market_ml", "blend_rw")]
    rows = []
    for version, sfx in [("with next round", ""), ("without next round", "_nr")]:
        for a, b in pairs:
            d = (late[a + sfx] - late[b + sfx]).to_numpy()
            m, lo, hi, p = boot(d, rng)
            rows.append({"version": version, "A": a, "B": b, "rel": m / late[b + sfx].mean(),
                         "ci_low": lo / late[b + sfx].mean(), "ci_high": hi / late[b + sfx].mean(), "p": p})
    s = pd.DataFrame(rows)
    s["p_holm"] = np.concatenate([A.holm(g["p"].to_numpy()) for _, g in s.groupby("version", sort=False)])
    s.to_csv(OUT / "revision_no_next_round_stages.csv", index=False)

    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False), "\n")
    print(s.assign(rel=lambda d: (d.rel * 100).round(2)).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
