"""Monte Carlo simulation of the rest of the current season."""
import numpy as np
import pandas as pd

from .dixon_coles import MAX_GOALS


def league_table(played, teams=None):
    rows = [(t, 0, 0, 0) for t in teams or []]
    for m in played.itertuples(index=False):
        hp = 3 if m.FTHG > m.FTAG else 1 if m.FTHG == m.FTAG else 0
        ap = 3 if m.FTAG > m.FTHG else 1 if m.FTHG == m.FTAG else 0
        rows.append((m.HomeTeam, hp, m.FTHG, m.FTAG))
        rows.append((m.AwayTeam, ap, m.FTAG, m.FTHG))
    t = pd.DataFrame(rows, columns=["team", "pts", "gf", "ga"]).groupby("team").agg(
        pts=("pts", "sum"), gf=("gf", "sum"), ga=("ga", "sum"))
    games = pd.concat([played["HomeTeam"], played["AwayTeam"]]).value_counts()
    t["played"] = games.reindex(t.index, fill_value=0)
    t["gd"] = t["gf"] - t["ga"]
    return t.sort_values(["pts", "gd", "gf"], ascending=False)


def remaining_fixtures(season_results, teams):
    played = set(zip(season_results["HomeTeam"], season_results["AwayTeam"]))
    return [(h, a) for h in teams for a in teams if h != a and (h, a) not in played]


def simulate_season(dc, season_results, n_sims=10000, seed=0, teams=None):
    """Probabilities of each final position, from the current table plus simulated games.

    `teams` is needed when no match of the season has been played yet.
    """
    rng = np.random.default_rng(seed)
    if teams is None:
        teams = sorted(set(season_results["HomeTeam"]) | set(season_results["AwayTeam"]))
    table = league_table(season_results, teams)
    teams = list(table.index)
    idx = {t: i for i, t in enumerate(teams)}
    fixtures = remaining_fixtures(season_results, teams)

    pts = np.tile(table["pts"].to_numpy(float), (n_sims, 1))
    gd = np.tile(table["gd"].to_numpy(float), (n_sims, 1))
    gf = np.tile(table["gf"].to_numpy(float), (n_sims, 1))
    for h, a in fixtures:
        mat = dc.score_matrix(h, a).ravel()
        draws = rng.choice(mat.size, size=n_sims, p=mat / mat.sum())
        gh, ga = np.divmod(draws, MAX_GOALS + 1)
        i, j = idx[h], idx[a]
        pts[:, i] += np.where(gh > ga, 3, np.where(gh == ga, 1, 0))
        pts[:, j] += np.where(ga > gh, 3, np.where(gh == ga, 1, 0))
        gd[:, i] += gh - ga
        gd[:, j] += ga - gh
        gf[:, i] += gh
        gf[:, j] += ga

    # rank by points, then goal difference, then goals for (tiny random tie-break)
    key = pts * 1e6 + gd * 1e3 + gf + rng.random(pts.shape) * 1e-3
    order = np.argsort(-key, axis=1)
    position = np.empty_like(order)
    position[np.arange(n_sims)[:, None], order] = np.arange(len(teams))

    n = len(teams)
    out = pd.DataFrame({
        "played": table["played"].to_numpy(),
        "pts_now": table["pts"].to_numpy(),
        "exp_pts": pts.mean(0),
        "pts_p10": np.percentile(pts, 10, axis=0),
        "pts_p90": np.percentile(pts, 90, axis=0),
        "exp_pos": position.mean(0) + 1,
        "p_title": (position == 0).mean(0),
        "p_top4": (position < 4).mean(0),
        "p_top5": (position < 5).mean(0),
        "p_relegated": (position >= n - 3).mean(0),
    }, index=teams)
    return out.sort_values("exp_pts", ascending=False), len(fixtures)
