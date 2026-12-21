"""Outcome classifier on top of the pre-match features, plus scoring metrics."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, MARKET_FEATURES

CLASSES = ["H", "D", "A"]


def make_model(kind="logreg"):
    if kind == "logreg":
        clf = LogisticRegression(C=0.05, max_iter=2000)
    elif kind == "gbm":
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=300,
                                             l2_regularization=1.0, min_samples_leaf=80)
    else:
        raise ValueError(kind)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


class OutcomeModel:
    def __init__(self, kind="logreg", use_market=False):
        self.columns = FEATURES + (MARKET_FEATURES if use_market else [])
        self.model = make_model(kind)

    def fit(self, df):
        df = df.dropna(subset=["dc_pH"] + (MARKET_FEATURES if "mkt_pH" in self.columns else []))
        self.model.fit(df[self.columns], df["FTR"])
        return self

    def predict_proba(self, df):
        """N x 3 array in H, D, A order."""
        p = self.model.predict_proba(df[self.columns])
        order = [list(self.model.classes_).index(c) for c in CLASSES]
        return p[:, order]


def rps_each(probs, results):
    """Ranked probability score of every match (H < D < A order)."""
    y = np.array([CLASSES.index(r) for r in results])
    onehot = np.eye(3)[y]
    return np.sum((np.cumsum(probs, 1) - np.cumsum(onehot, 1))[:, :2] ** 2, axis=1) / 2


def scores(probs, results):
    """Accuracy, log-loss and ranked probability score (lower is better for the last two)."""
    y = np.array([CLASSES.index(r) for r in results])
    probs = np.clip(probs, 1e-12, 1)
    return {
        "accuracy": np.mean(probs.argmax(1) == y),
        "log_loss": -np.mean(np.log(probs[np.arange(len(y)), y])),
        "rps": np.mean(rps_each(probs, results)),
    }


def compare(loss_a, loss_b, clusters):
    """Diebold-Mariano style test of mean(loss_a - loss_b) = 0.

    Standard error is clustered (e.g. by match week), so matches played together
    are not treated as independent. Returns mean difference, standard error, z and two-sided p.
    """
    from scipy.stats import norm

    d = np.asarray(loss_a) - np.asarray(loss_b)
    resid = pd.Series(d - d.mean()).groupby(np.asarray(clusters)).sum()
    se = np.sqrt((resid ** 2).sum()) / len(d)
    z = d.mean() / se
    return {"diff": d.mean(), "se": se, "z": z, "p": 2 * norm.sf(abs(z))}
