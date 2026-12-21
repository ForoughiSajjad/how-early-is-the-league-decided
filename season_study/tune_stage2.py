"""Stage 2a: tune a random walk in team strength on the tuning seasons (2007-08 to 2011-12) only.

    python season_study/tune_stage2.py

For results_s1, market_s1 and the blend, every team's strength (attack - defence) moves by a random
step each future round. The step sd and the static rating-uncertainty scale are tuned together by the
ranked probability score of final positions. Also chooses the multiplier of the learned drift variance for market_ml (drift_ml.py must have run),
on 2009-10 to 2011-12, the tuning seasons with at least two earlier seasons to learn from.
Writes data/settings_stage2.json (settings_stage1.json plus the drift and the re-tuned scales) and
data/tuning_stage2*.csv. Grid points already in data/tuning_stage2.csv are not rerun.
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
from forecasters import (DATA, FRACS, Blend, Settings, cutoff, fit_market, fit_results,  # noqa: E402
                         fit_with_priors, future_rounds, random_walk, simulate_positions)
from predictor.leagues import LEAGUES  # noqa: E402
from predictor.simulate import league_table  # noqa: E402
from tune_stage1 import _init, _setup  # noqa: E402

DRIFTS = [0.0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08]
SCALES = {"results": [0.75, 1.0, 1.5], "market": [0.1, 0.2], "blend": [0.5, 0.75, 1.0]}
ML_VAR = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
ML_SEASONS = range(2009, 2012)   # drift_ml.py has paths from 2009-10 (trained on 2007-08 and 2008-09)


def job(args):
    div, season, frac, s, drifts = args
    games, teams, country = _setup(div, season)
    final = league_table(games, teams)
    final_pos = pd.Series(np.arange(1, len(teams) + 1), index=final.index)
    played, ref, next_round = cutoff(games, frac)
    rounds = future_rounds(games, len(played), teams)
    rng = np.random.default_rng(zlib.crc32(f"{div}{season}{frac}".encode()))
    r1 = fit_with_priors(lambda p: fit_results(country, ref, s, season, p), country, div, season, teams,
                         s.results_new_shift)
    m1 = fit_with_priors(lambda p: fit_market(country, ref, next_round, s, season, p), country, div, season,
                         teams, s.market_new_shift)
    w = s.blend_weights["top" if LEAGUES[div][2] == 1 else "lower"][FRACS.index(frac)]
    base = {**s.__dict__, "n_draws": 40}
    rows = []
    for kind, sd in itertools.product(SCALES, drifts):
        for sc in SCALES[kind]:
            s2 = Settings(**{**base, f"{kind}_scale": sc})
            dc = {"results": r1, "market": m1}.get(kind) or Blend(r1, m1, w, teams, s2)
            probs, _ = simulate_positions(dc, played, teams, s2, rng, True, drift=random_walk(teams, rounds, sd),
                                          rounds=rounds)
            rows.append({"Div": div, "Season": season, "frac": frac, "kind": kind, "scale": sc, "drift": sd,
                         "position_rps": tune.position_rps(probs, final_pos)})
    return rows


def ml_job(args):
    """Position RPS of market_ml for each multiplier of the learned drift variance."""
    from forecasters import forecast
    div, season, frac, s = args
    games, teams, _ = _setup(div, season)
    final_pos = pd.Series(np.arange(1, len(teams) + 1), index=league_table(games, teams).index)
    rows = []
    for v in ML_VAR:
        rng = np.random.default_rng(zlib.crc32(f"{div}{season}{frac}".encode()))
        out, _ = forecast(tune.MATCHES, div, season, frac, Settings(**{**s.__dict__, "n_draws": 40, "ml_var_scale": v}),
                          rng, which=("market_ml",))
        rows.append({"Div": div, "Season": season, "frac": frac, "ml_var_scale": v,
                     "position_rps": tune.position_rps(out["market_ml"][0], final_pos)})
    return rows


def main():
    t = time.time()
    s = Settings.tuned(DATA / "settings_stage1.json")
    ls = tune._league_seasons()
    path = DATA / "tuning_stage2.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["drift"])
    drifts = [d for d in DRIFTS if not np.isclose(done["drift"], d).any()]
    jobs = [(d, y, f, s, drifts) for d, y in ls for f in FRACS]
    with Pool(100, initializer=_init) as pool:
        new = [r for rows in pool.imap_unordered(job, jobs, chunksize=1) for r in rows] if drifts else []
        res = pd.concat([done, pd.DataFrame(new)], ignore_index=True)
        res.to_csv(path, index=False)
        jobs = [(d, y, f, s) for d, y in ls if y in ML_SEASONS for f in FRACS]
        ml = pd.DataFrame([r for rows in pool.imap_unordered(ml_job, jobs, chunksize=1) for r in rows])
    ml.to_csv(DATA / "tuning_stage2_ml.csv", index=False)
    print("market_ml on 2009-10 to 2011-12: position RPS by multiplier of the learned variance")
    print(ml.groupby("ml_var_scale")["position_rps"].mean().round(5))
    print(ml.groupby(["frac", "ml_var_scale"])["position_rps"].mean().unstack().round(5))
    tab = res.groupby(["kind", "scale", "drift"])["position_rps"].mean().unstack("drift")
    pd.set_option("display.width", 200)
    print("Position RPS on the tuning seasons, by static scale (rows) and drift sd per round (columns)")
    print(tab.round(5))
    print("\nBy cut-off, best scale for each drift")
    print(res.groupby(["kind", "frac", "scale", "drift"])["position_rps"].mean()
          .groupby(["kind", "frac", "drift"]).min().unstack("drift").round(5))
    settings = json.loads((DATA / "settings_stage1.json").read_text())
    for kind in SCALES:
        scale, drift = tab.loc[kind].stack().idxmin()
        settings[f"{kind}_scale"], settings[f"{kind}_drift"] = float(scale), float(drift)
    settings["ml_var_scale"] = float(ml.groupby("ml_var_scale")["position_rps"].mean().idxmin())
    (DATA / "settings_stage2.json").write_text(json.dumps(settings, indent=1))
    print("settings:", settings, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
