"""Phase 3: every forecaster at every cut-off of every test division-season.

    python season_study/run_forecasts.py

Writes season_study/data/forecasts.parquet, one row per (division-season, cut-off, forecaster, team):
the probability of each final position (p1, p2, ...), expected points, the team's points and
position at the cut-off, and its actual final position and points.
"""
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
from forecasters import DATA, Settings, cutoff, forecast, load_matches  # noqa: E402
from predictor.simulate import league_table  # noqa: E402

TEST_FROM = 2012
FRACS = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]

MATCHES = None
SETTINGS = None
WHICH = None


def _init(settings_path, which):
    global MATCHES, SETTINGS, WHICH
    MATCHES = load_matches()
    SETTINGS = Settings.tuned(settings_path)
    WHICH = which


def run_one(job):
    div, season, frac = job
    rng = np.random.default_rng(zlib.crc32(f"{div}{season}{frac}".encode()))
    games = MATCHES[(MATCHES["Div"] == div) & (MATCHES["Season"] == season)].sort_values("Date", kind="stable")
    teams = sorted(set(games["HomeTeam"]))
    final = league_table(games, teams)
    played, _, _ = cutoff(games.reset_index(drop=True), frac)
    now = league_table(played, teams)
    info = pd.DataFrame({
        "final_pos": pd.Series(np.arange(1, len(teams) + 1), index=final.index),
        "final_pts": final["pts"],
        "pos_now": pd.Series(np.arange(1, len(teams) + 1), index=now.index),
        "pts_now": now["pts"],
    })
    out, _ = forecast(MATCHES, div, season, frac, SETTINGS, rng, which=WHICH)
    rows = []
    for name, (probs, exp_pts) in out.items():
        df = probs.add_prefix("p").assign(exp_pts=exp_pts).join(info)
        rows.append(df.rename_axis("team").reset_index().assign(
            Div=div, Season=season, frac=frac, forecaster=name, n_teams=len(teams), matches_played=len(played)))
    return pd.concat(rows)


def main(settings_path=DATA / "settings.json", out_name="forecasts.parquet",
         which=("equal", "results", "results_u", "market", "market_u"), suffix="", seasons=None):
    """Default: the main run on the test seasons. With --fix: the market forecasters again with
    Shin odds and the tuned stretch (forecasts_fix.parquet). With --stage1: the stage-1 forecasters
    (forecasts_stage1.parquet; tune_stage1.py). With --tuning: the main forecasters on
    the tuning seasons 2007-08 to 2011-12 (forecasts_tuning.parquet), used to learn recalibration."""
    cov = pd.read_csv(DATA / "coverage.csv")
    seasons = seasons or range(TEST_FROM, 3000)
    test = cov[cov["complete"] & cov["Season"].isin(seasons)]
    jobs = [(d, y, f) for d, y in zip(test["Div"], test["Season"]) for f in FRACS]
    # biggest divisions first, so the pool finishes evenly
    jobs.sort(key=lambda j: -int(test.loc[(test["Div"] == j[0]) & (test["Season"] == j[1]), "teams"].iloc[0]))
    print(f"{len(test)} division-seasons x {len(FRACS)} cut-offs = {len(jobs)} forecasts", flush=True)
    t = time.time()
    with Pool(int(os.environ.get("POOL", 100)), initializer=_init, initargs=(settings_path, which)) as pool:
        parts = []
        for i, part in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            parts.append(part)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)} done, {time.time() - t:.0f}s", flush=True)
    res = pd.concat(parts, ignore_index=True)
    res["forecaster"] = res["forecaster"] + suffix
    pcols = sorted([c for c in res.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    front = ["Div", "Season", "frac", "forecaster", "team", "n_teams", "matches_played",
             "pts_now", "pos_now", "exp_pts", "final_pts", "final_pos"]
    res = res[front + pcols].sort_values(["Div", "Season", "frac", "forecaster", "final_pos"])
    if os.environ.get("NEXT_ROUND_ODDS", "1") == "0":  # robustness run: own files
        out_name = out_name.replace(".parquet", "_nr.parquet")
    res.to_parquet(DATA / out_name, index=False)
    print(f"wrote {len(res):,} rows in {time.time() - t:.0f}s")


if __name__ == "__main__":
    if "--tuning" in sys.argv:
        main(out_name="forecasts_tuning.parquet", seasons=range(2007, 2012))
    elif "--stage2" in sys.argv:
        main(DATA / "settings_stage2.json", "forecasts_stage2.parquet",
             ("results_rw", "market_rw", "blend_rw", "market_ml"))
    elif "--stage1" in sys.argv:
        main(DATA / "settings_stage1.json", "forecasts_stage1.parquet", ("results_s1", "market_s1", "blend_s1"))
    elif "--fix" in sys.argv:
        main(DATA / "settings_fix.json", "forecasts_fix.parquet", ("market", "market_u"), "_fix")
    else:
        main()
