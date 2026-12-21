"""Dixon-Coles (1997) Poisson model with time decay.

home goals ~ Poisson(exp(home_adv + attack[home] + defence[away]))
away goals ~ Poisson(exp(attack[away] + defence[home]))
plus the rho correction for 0-0, 1-0, 0-1 and 1-1, which plain Poisson gets wrong.
A higher `defence` means the team concedes more.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

MAX_GOALS = 10


class DixonColes:
    def __init__(self, xi=0.0019, ridge=2.0, max_years=4, promoted_prior=(-0.25, 0.25), xg_weight=0.5, carry=None):
        self.xi = xi                # time-decay per day (0.0019 ~ one-year half-life)
        self.ridge = ridge          # L2 penalty so teams with few games stay sensible (tuned on 2013-17)
        self.max_years = max_years  # ignore matches older than this
        # (attack, defence) that teams with under a season of games are shrunk towards
        self.promoted_prior = promoted_prior
        # share of the likelihood given to expected goals instead of goals, where xG is known
        # (0.5 tuned on 2016-19: RPS 0.1910 vs 0.1920 with goals only)
        self.xg_weight = xg_weight
        # off-season carry-over: if set, time decay runs on days within seasons (column ActiveDate) and
        # each off-season multiplies a match's weight by `carry`, instead of decaying over the calendar
        self.carry = carry

    def fit(self, matches, ref_date, priors=None, active_ref=None, season=None):
        """`priors`: {team: (attack, defence)} replacing `promoted_prior` for teams with under a season
        of games. `active_ref`, `season`: the cut-off on the ActiveDate scale and its season, used with `carry`."""
        m = matches[matches["Date"] < ref_date]
        age = (ref_date - m["Date"]).dt.days.to_numpy()
        m, age = m[age < 365 * self.max_years], age[age < 365 * self.max_years]
        self.priors = dict(priors or {})
        self.teams = sorted(set(m["HomeTeam"]) | set(m["AwayTeam"]))
        idx = {t: i for i, t in enumerate(self.teams)}
        h = m["HomeTeam"].map(idx).to_numpy()
        a = m["AwayTeam"].map(idx).to_numpy()
        x = m["FTHG"].to_numpy()
        y = m["FTAG"].to_numpy()
        if self.carry is None:
            w = np.exp(-self.xi * age)
        else:
            active_age = (active_ref - m["ActiveDate"]).dt.days.to_numpy()
            w = np.exp(-self.xi * active_age) * self.carry ** (season - m["Season"].to_numpy())
        n = len(self.teams)
        games = np.bincount(np.concatenate([h, a]), minlength=n)
        prior = np.zeros(2 * n)
        for i in np.flatnonzero(games < 38):
            prior[i], prior[n + i] = self.priors.get(self.teams[i], self.promoted_prior)

        # xG enters as extra (fractional) Poisson observations; goals keep the rest of the weight
        is_goal = np.ones(len(x), dtype=bool)
        if self.xg_weight > 0 and "HxG" in m:
            known = m[["HxG", "AxG"]].notna().all(axis=1).to_numpy()
            w_xg = w[known] * self.xg_weight
            w = np.where(known, w * (1 - self.xg_weight), w)
            h, a = np.concatenate([h, h[known]]), np.concatenate([a, a[known]])
            x = np.concatenate([x, m["HxG"].to_numpy()[known]])
            y = np.concatenate([y, m["AxG"].to_numpy()[known]])
            w = np.concatenate([w, w_xg])
            is_goal = np.concatenate([is_goal, np.zeros(known.sum(), dtype=bool)])
        const = -(gammaln(x + 1) + gammaln(y + 1))

        def nll(p):
            att, dfn, home, rho = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
            lh = np.exp(home + att[h] + dfn[a])
            la = np.exp(att[a] + dfn[h])
            tau = np.ones_like(lh)
            dtau_lh = np.zeros_like(lh)
            dtau_la = np.zeros_like(lh)
            dtau_rho = np.zeros_like(lh)
            s00, s01 = is_goal & (x == 0) & (y == 0), is_goal & (x == 0) & (y == 1)
            s10, s11 = is_goal & (x == 1) & (y == 0), is_goal & (x == 1) & (y == 1)
            tau[s00] = 1 - lh[s00] * la[s00] * rho
            dtau_lh[s00], dtau_la[s00], dtau_rho[s00] = -la[s00] * rho, -lh[s00] * rho, -lh[s00] * la[s00]
            tau[s01] = 1 + lh[s01] * rho
            dtau_lh[s01], dtau_rho[s01] = rho, lh[s01]
            tau[s10] = 1 + la[s10] * rho
            dtau_la[s10], dtau_rho[s10] = rho, la[s10]
            tau[s11] = 1 - rho
            dtau_rho[s11] = -1
            tau = np.maximum(tau, 1e-10)

            ll = x * np.log(lh) - lh + y * np.log(la) - la + np.log(tau) + const
            # gradients w.r.t. log-rates
            gh = w * (x - lh + lh * dtau_lh / tau)
            ga = w * (y - la + la * dtau_la / tau)
            g = np.zeros_like(p)
            np.add.at(g, h, gh)           # attack[home]
            np.add.at(g, n + a, gh)       # defence[away]
            np.add.at(g, a, ga)           # attack[away]
            np.add.at(g, n + h, ga)       # defence[home]
            g[2 * n] = gh.sum()
            g[2 * n + 1] = np.sum(w * dtau_rho / tau)

            # ridge on team params + constraint mean(attack) = 0
            pen = self.ridge * np.sum((p[:2 * n] - prior) ** 2) + 100 * att.sum() ** 2
            g[:2 * n] -= 2 * self.ridge * (p[:2 * n] - prior)
            g[:n] -= 200 * att.sum()
            return -(np.sum(w * ll) - pen), -g

        p0 = np.concatenate([prior, [0.0, 0.0]])
        p0[2 * n] = 0.25
        bounds = [(None, None)] * (2 * n + 1) + [(-0.3, 0.3)]
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=bounds)
        p = res.x
        self.attack = dict(zip(self.teams, p[:n]))
        self.defence = dict(zip(self.teams, p[n:2 * n]))
        self.home_adv, self.rho = p[2 * n], p[2 * n + 1]
        self._fit_state = (h, a, w, n, p)
        return self

    def covariance(self):
        """Approximate covariance of (attack, defence, home_adv), from the curvature at the optimum.

        Uses the Poisson part of the penalised, time-weighted likelihood (the small rho term is
        left out), so it is the Laplace approximation of a posterior with the ridge as its prior.
        """
        h, a, w, n, p = self._fit_state
        att, dfn, home = p[:n], p[n:2 * n], p[2 * n]
        lh = w * np.exp(home + att[h] + dfn[a])   # weighted Fisher information of each log-rate
        la = w * np.exp(att[a] + dfn[h])
        k = 2 * n + 1
        H = np.zeros((k, k))
        # log home rate = home + attack[h] + defence[a]; log away rate = attack[a] + defence[h]
        for rows, info in (((h, n + a, np.full_like(h, 2 * n)), lh), ((a, n + h), la)):
            for i in rows:
                for j in rows:
                    np.add.at(H, (i, j), info)
        H[np.arange(2 * n), np.arange(2 * n)] += 2 * self.ridge
        H[:n, :n] += 200  # the mean-attack constraint
        return np.linalg.inv(H)

    def sample_params(self, n_draws, rng, scale=1.0):
        """Draws of (attack, defence, home_adv) as a (n_draws, 2n+1) array; row 0 is the fit itself."""
        _, _, _, n, p = self._fit_state
        mean = p[:2 * n + 1]
        if scale == 0:
            return np.tile(mean, (n_draws, 1))
        draws = rng.multivariate_normal(mean, self.covariance() * scale ** 2, size=n_draws, method="cholesky")
        draws[0] = mean
        return draws

    def _params(self, team):
        if team in self.attack:
            return self.attack[team], self.defence[team]
        return getattr(self, "priors", {}).get(team, self.promoted_prior)  # never seen: newly promoted

    def expected_goals(self, home, away):
        ah, dh = self._params(home)
        aa, da = self._params(away)
        return np.exp(self.home_adv + ah + da), np.exp(aa + dh)

    def score_matrix(self, home, away):
        """P(home scores i, away scores j) for i, j in 0..MAX_GOALS."""
        lh, la = self.expected_goals(home, away)
        k = np.arange(MAX_GOALS + 1)
        ph = np.exp(k * np.log(lh) - lh - gammaln(k + 1))
        pa = np.exp(k * np.log(la) - la - gammaln(k + 1))
        mat = np.outer(ph, pa)
        r = self.rho
        mat[0, 0] *= 1 - lh * la * r
        mat[0, 1] *= 1 + lh * r
        mat[1, 0] *= 1 + la * r
        mat[1, 1] *= 1 - r
        return mat / mat.sum()

    def predict(self, home, away):
        """Dict with H/D/A probabilities, expected goals and a few betting markets."""
        mat = self.score_matrix(home, away)
        lh, la = self.expected_goals(home, away)
        total = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))
        i, j = np.unravel_index(mat.argmax(), mat.shape)
        return {
            "pH": np.tril(mat, -1).sum(), "pD": np.trace(mat), "pA": np.triu(mat, 1).sum(),
            "xG_home": lh, "xG_away": la,
            "p_over_2_5": mat[total > 2.5].sum(),
            "p_btts": mat[1:, 1:].sum(),
            "likely_score": f"{i}-{j}",
        }

    def ratings(self):
        """Team table sorted by overall strength (attack - defence)."""
        import pandas as pd
        df = pd.DataFrame({"attack": self.attack, "defence": self.defence})
        df["overall"] = df["attack"] - df["defence"]
        return df.sort_values("overall", ascending=False)
