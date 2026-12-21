"""Why do late-season leaders win the title more often than any forecast says?

    python season_study/stakes.py

Hypothesis: late in the season some teams still have something to play for (title, top 4,
avoiding the bottom 3) and some have nothing. If teams with something at stake beat opponents with
nothing at stake more often than team strength implies, then simulations that treat the remaining
matches as ordinary underrate the teams in a race, the leaders among them.

For every match after the 3/4 cut-off of each test division-season:
  stakes      a team "has something at stake" when, in the 3/4 forecast (results + uncertainty),
              its probability of the title, the top 4 or the bottom 3 is between 2% and 98%
  expected    expected points from (a) the results-based Dixon-Coles ratings fitted at the cut-off
              and (b) closing odds
  residual    actual points minus expected points

Writes season_study/results/stakes_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import load as load_forecasts  # noqa: E402
from forecasters import Settings, country_matches, cutoff, fit_results, load_matches  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
FRAC = 0.75
LOW, HIGH = 0.02, 0.98
N_BOOT = 5000


def team_stakes(fc):
    """Per team at the cut-off: does it still have something at stake, and of which kind."""
    d = fc[(fc["frac"] == FRAC) & (fc["forecaster"] == "results_u")].copy()
    open_ = lambda p: (p >= LOW) & (p <= HIGH)  # noqa: E731
    d["race_title"] = open_(d["p_title"])
    d["race_top4"] = open_(d["p_top4"])
    d["race_bottom"] = open_(d["p_bot3"])
    d["at_stake"] = d[["race_title", "race_top4", "race_bottom"]].any(axis=1)
    return d.set_index(["Div", "Season", "team"])[["at_stake", "race_title", "race_top4", "race_bottom",
                                                    "p_title", "pos_now"]]


def late_matches(matches, stakes, s):
    """Matches after the cut-off with model and market expected points for the home side."""
    rows = []
    for (div, season), games in matches[matches["Season"] >= 2012].groupby(["Div", "Season"]):
        if (div, season, games["HomeTeam"].iloc[0]) not in stakes.index:
            continue
        games = games.sort_values("Date", kind="stable").reset_index(drop=True)
        played, ref, _ = cutoff(games, FRAC)
        dc = fit_results(country_matches(matches, div), ref, s)
        late = games.iloc[len(played):].copy()
        preds = [dc.predict(h, a) for h, a in zip(late["HomeTeam"], late["AwayTeam"])]
        late["model_pH"] = [p["pH"] for p in preds]
        late["model_pD"] = [p["pD"] for p in preds]
        rows.append(late.assign(Div=div, Season=season))
    late = pd.concat(rows, ignore_index=True)
    for side, col in (("home", "HomeTeam"), ("away", "AwayTeam")):
        st = stakes.reindex(pd.MultiIndex.from_arrays([late["Div"], late["Season"], late[col]]))
        for c in ["at_stake", "race_title", "race_top4", "race_bottom"]:
            late[f"{side}_{c}"] = st[c].to_numpy().astype(bool)
    late["home_pts"] = np.select([late["FTR"] == "H", late["FTR"] == "D"], [3, 1], 0)
    late["model_xpts"] = 3 * late["model_pH"] + late["model_pD"]
    late["market_xpts"] = 3 * late["mkt_close_pH"] + late["mkt_close_pD"]
    late["unit"] = late["Div"] + "_" + late["Season"].astype(str)
    return late


def asymmetric(late, kind="at_stake"):
    """Matches where exactly one side has something at stake, seen from that side."""
    h, a = late[f"home_{kind}"], late[f"away_{kind}"]
    one = late[h ^ a].copy()
    home_side = one[f"home_{kind}"]
    sign = np.where(home_side, 1.0, -1.0)  # away points residual = -(home residual) is not exact: use own points
    own_pts = np.where(home_side, one["home_pts"], np.select([one["FTR"] == "A", one["FTR"] == "D"], [3, 1], 0))
    for src in ("model", "market"):
        pH, pD = (one["model_pH"], one["model_pD"]) if src == "model" else (one["mkt_close_pH"], one["mkt_close_pD"])
        pA = 1 - pH - pD
        own_x = np.where(home_side, 3 * pH + pD, 3 * pA + pD)
        one[f"{src}_resid"] = own_pts - own_x
    one["own_pts"] = own_pts
    one["at_home"] = home_side
    del sign
    return one


def boot_mean(df, col, rng):
    g = df.groupby("unit")[col].agg(["sum", "count"])
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    boot = s[idx].sum(1) / c[idx].sum(1)
    est = s.sum() / c.sum()
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return est, np.quantile(boot, 0.025), np.quantile(boot, 0.975), max(p, 1 / N_BOOT)


def main():
    rng = np.random.default_rng(7)
    fc = load_forecasts()
    stakes = team_stakes(fc)
    s = Settings.tuned()
    matches = load_matches()
    late = late_matches(matches, stakes, s)
    late.to_csv(OUT / "stakes_matches.csv", index=False)

    rows = []
    for kind in ["at_stake", "race_title", "race_top4", "race_bottom"]:
        one = asymmetric(late, kind)
        for src in ("model", "market"):
            est, lo, hi, p = boot_mean(one.dropna(subset=[f"{src}_resid"]), f"{src}_resid", rng)
            rows.append({"stake": kind, "benchmark": src, "matches": len(one),
                         "points_above_expected": est, "ci_low": lo, "ci_high": hi, "p": p})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "stakes_effect.csv", index=False)
    pd.set_option("display.width", 200)
    print("Points per match above expectation for the side with something at stake,")
    print("in late-season matches where the opponent has nothing at stake:")
    print(res.round(4).to_string(index=False))

    # sanity: where both or neither side has stakes, residuals should be near zero
    for label, mask in (("both at stake", late["home_at_stake"] & late["away_at_stake"]),
                        ("neither at stake", ~late["home_at_stake"] & ~late["away_at_stake"])):
        d = late[mask].assign(r_model=lambda x: x["home_pts"] - x["model_xpts"],
                              r_market=lambda x: x["home_pts"] - x["market_xpts"])
        print(f"{label}: {len(d)} matches, home residual vs model {d['r_model'].mean():+.3f}, "
              f"vs market {d['r_market'].mean():+.3f}")


def difference_in_differences(matches, stakes, rng):
    """Same team pairings, late season vs mid-season (1/4 to 3/4), against closing odds.

    Group = matches where one side is in a race at the 3/4 cut-off and the other has nothing at stake.
    If closing odds simply underrate strong favourites, the mid-season residual is just as large and
    the difference is zero. Teams reach a race partly by beating expectations in mid-season, so the
    mid-season residual is biased upwards and the test is conservative.
    """
    rows = []
    for (div, season), games in matches[matches["Season"] >= 2012].groupby(["Div", "Season"]):
        games = games.sort_values("Date", kind="stable").reset_index(drop=True)
        n = len(games)
        period = np.full(n, "", dtype=object)
        period[int(round(0.25 * n)):int(round(0.75 * n))] = "mid"
        period[int(round(0.75 * n)):] = "late"
        rows.append(games.assign(period=period)[period != ""])
    g = pd.concat(rows, ignore_index=True).dropna(subset=["mkt_close_pH"])
    g["unit"] = g["Div"] + "_" + g["Season"].astype(str)
    out = []
    for kind in ["at_stake", "race_title", "race_top4", "race_bottom"]:
        sides = []
        for side, col, other in (("home", "HomeTeam", "AwayTeam"), ("away", "AwayTeam", "HomeTeam")):
            me = stakes.reindex(pd.MultiIndex.from_arrays([g["Div"], g["Season"], g[col]]))
            opp = stakes.reindex(pd.MultiIndex.from_arrays([g["Div"], g["Season"], g[other]]))
            mask = me[kind].fillna(False).to_numpy(bool) & ~opp["at_stake"].fillna(True).to_numpy(bool)
            d = g[mask]
            win, lose = ("H", "A") if side == "home" else ("A", "H")
            pts = np.select([d["FTR"] == win, d["FTR"] == "D"], [3, 1], 0)
            pw = d["mkt_close_pH"] if side == "home" else d["mkt_close_pA"]
            sides.append(pd.DataFrame({"unit": d["unit"], "period": d["period"],
                                       "resid": pts - (3 * pw + d["mkt_close_pD"])}))
        s = pd.concat(sides)
        piv = s.groupby(["unit", "period"])["resid"].agg(["sum", "count"]).unstack("period").fillna(0)
        units = len(piv)
        idx = rng.integers(0, units, size=(N_BOOT, units))
        late = piv[("sum", "late")].to_numpy(), piv[("count", "late")].to_numpy()
        mid = piv[("sum", "mid")].to_numpy(), piv[("count", "mid")].to_numpy()
        diff = lambda i: late[0][i].sum(-1) / late[1][i].sum(-1) - mid[0][i].sum(-1) / mid[1][i].sum(-1)  # noqa: E731
        boot = diff(idx)
        est = late[0].sum() / late[1].sum() - mid[0].sum() / mid[1].sum()
        out.append({"stake": kind, "late_resid": late[0].sum() / late[1].sum(), "late_n": int(late[1].sum()),
                    "mid_resid": mid[0].sum() / mid[1].sum(), "mid_n": int(mid[1].sum()),
                    "late_minus_mid": est, "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                    "p": max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)})
    return pd.DataFrame(out)


def run_did():
    rng = np.random.default_rng(11)
    stakes = team_stakes(load_forecasts())
    did = difference_in_differences(load_matches(), stakes, rng)
    did.to_csv(OUT / "stakes_did.csv", index=False)
    pd.set_option("display.width", 200)
    print("Points per match above closing odds, same pairings: late season vs mid-season")
    print(did.round(4).to_string(index=False))


def opponent_effect(late, rng):
    """Within the last quarter: at the same closing-odds expectation, does a side score more against
    an opponent with nothing at stake than against one with something at stake?

    Each match gives two rows (home side, away side). The residual (points minus closing-odds expected
    points) is regressed on 'opponent has nothing at stake' plus ten bins of expected points, separately
    for sides in each kind of race and for sides with nothing at stake themselves. Standard errors come
    from a bootstrap over division-seasons.
    """
    late = late.dropna(subset=["mkt_close_pH"])
    sides = []
    for side in ("home", "away"):
        other = "away" if side == "home" else "home"
        win = "H" if side == "home" else "A"
        pw = late["mkt_close_pH"] if side == "home" else 1 - late["mkt_close_pH"] - late["mkt_close_pD"]
        xpts = 3 * pw + late["mkt_close_pD"]
        pts = np.select([late["FTR"] == win, late["FTR"] == "D"], [3, 1], 0)
        sides.append(pd.DataFrame({
            "unit": late["unit"], "xpts": xpts, "resid": pts - xpts, "home": side == "home",
            "own_title": late[f"{side}_race_title"], "own_top4": late[f"{side}_race_top4"],
            "own_bottom": late[f"{side}_race_bottom"], "own_any": late[f"{side}_at_stake"],
            "opp_dead": ~late[f"{other}_at_stake"]}))
    d = pd.concat(sides, ignore_index=True)
    d["bin"] = pd.qcut(d["xpts"], 10, labels=False)
    groups = {"title race": d["own_title"], "top-4 race": d["own_top4"], "bottom-3 race": d["own_bottom"],
              "nothing at stake": ~d["own_any"]}

    def coef(x):
        X = np.column_stack([x["opp_dead"].to_numpy(float), x["home"].to_numpy(float),
                             pd.get_dummies(x["bin"]).to_numpy(float)])
        return np.linalg.lstsq(X, x["resid"].to_numpy(), rcond=None)[0][0]

    rows = []
    for name, mask in groups.items():
        x = d[mask]
        units = x["unit"].unique()
        parts = {u: v for u, v in x.groupby("unit")}
        boot = [coef(pd.concat([parts[u] for u in rng.choice(units, len(units))])) for _ in range(1000)]
        est = coef(x)
        rows.append({"side": name, "rows": len(x), "vs_dead_opponents": int(x["opp_dead"].sum()),
                     "extra_pts_vs_dead_opponent": est, "ci_low": np.quantile(boot, 0.025),
                     "ci_high": np.quantile(boot, 0.975),
                     "p": max(2 * min(np.mean(np.array(boot) <= 0), np.mean(np.array(boot) >= 0)), 1 / 1000)})
    return pd.DataFrame(rows)


def run_opponent():
    rng = np.random.default_rng(13)
    late = pd.read_csv(OUT / "stakes_matches.csv")
    res = opponent_effect(late, rng)
    res.to_csv(OUT / "stakes_opponent_effect.csv", index=False)
    pd.set_option("display.width", 200)
    print("Extra points per match against an opponent with nothing at stake (vs one with something at stake),")
    print("same closing-odds expectation, last quarter of the season:")
    print(res.round(4).to_string(index=False))


def own_race_effect(late, rng):
    """Within the last quarter: do sides in a race beat the closing odds more than other sides with the
    same expected points? Ten bins of expected points absorb the favourite-longshot bias."""
    late = late.dropna(subset=["mkt_close_pH"])
    sides = []
    for side in ("home", "away"):
        win = "H" if side == "home" else "A"
        pw = late["mkt_close_pH"] if side == "home" else 1 - late["mkt_close_pH"] - late["mkt_close_pD"]
        xpts = 3 * pw + late["mkt_close_pD"]
        pts = np.select([late["FTR"] == win, late["FTR"] == "D"], [3, 1], 0)
        sides.append(pd.DataFrame({"unit": late["unit"], "xpts": xpts, "resid": pts - xpts, "home": side == "home",
                                   "title": late[f"{side}_race_title"], "top4": late[f"{side}_race_top4"],
                                   "bottom": late[f"{side}_race_bottom"]}))
    d = pd.concat(sides, ignore_index=True)
    d["bin"] = pd.qcut(d["xpts"], 10, labels=False)
    parts = {u: v for u, v in d.groupby("unit")}
    units = np.array(list(parts))

    def coef(x, col):
        X = np.column_stack([x[col].to_numpy(float), x["home"].to_numpy(float), pd.get_dummies(x["bin"]).to_numpy(float)])
        return np.linalg.lstsq(X, x["resid"].to_numpy(), rcond=None)[0][0]

    rows = []
    for col in ("title", "top4", "bottom"):
        boot = np.array([coef(pd.concat([parts[u] for u in rng.choice(units, len(units))]), col) for _ in range(500)])
        rows.append({"race": col, "sides": int(d[col].sum()), "extra_pts_vs_same_odds": coef(d, col),
                     "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                     "p": max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / 500)})
    return pd.DataFrame(rows)


def favourite_bias(matches):
    """Points above expectation by expected-points band and part of the season, for closing odds with the
    margin removed by plain normalisation and by Shin's method (test seasons)."""
    from predictor.market import shin_probs
    m = matches[matches["Season"] >= 2012].dropna(subset=["inv_close_H", "inv_close_D", "inv_close_A"])
    parts = []
    for _, g in m.groupby(["Div", "Season"]):
        g = g.sort_values("Date", kind="stable")
        q = np.arange(len(g)) / len(g)
        parts.append(g.assign(period=np.select([q < 0.25, q < 0.75], ["early", "mid"], "late")))
    m = pd.concat(parts)
    inv = m[["inv_close_H", "inv_close_D", "inv_close_A"]].to_numpy()
    rows = []
    for method, P in (("normalised", inv / inv.sum(1, keepdims=True)), ("shin", shin_probs(inv))):
        for side, col in (("home", 0), ("away", 2)):
            win = "H" if side == "home" else "A"
            x = 3 * P[:, col] + P[:, 1]
            pts = np.select([m["FTR"] == win, m["FTR"] == "D"], [3, 1], 0)
            rows.append(pd.DataFrame({"method": method, "period": m["period"].to_numpy(), "xpts": x, "resid": pts - x}))
    d = pd.concat(rows)
    d["band"] = pd.cut(d["xpts"], [0, 0.8, 1.2, 1.6, 2.0, 3.0]).astype(str)
    return d.groupby(["method", "band", "period"])["resid"].agg(["mean", "size"]).reset_index()


def run_all():
    """Everything in section 9 of the paper, in order."""
    main()
    run_did()
    run_opponent()
    rng = np.random.default_rng(3)
    late = pd.read_csv(OUT / "stakes_matches.csv")
    own = own_race_effect(late, rng)
    own.to_csv(OUT / "stakes_own_race.csv", index=False)
    print("Sides in a race vs other sides with the same closing-odds expectation:")
    print(own.round(4).to_string(index=False))
    fav = favourite_bias(load_matches())
    fav.to_csv(OUT / "favourite_bias.csv", index=False)
    print("Points above closing-odds expectation by expected-points band:")
    print(fav.pivot_table(index=["method", "band"], columns="period", values="mean")[["early", "mid", "late"]].round(3))


if __name__ == "__main__":
    run_all()
