"""How good a price is: deviance, order, balance. Weighted by the years a policy ran."""

import numpy as np
from sklearn.isotonic import IsotonicRegression


def poisson(y, p) -> np.ndarray:
    """Deviance of each row; y and p are claims a year."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0) - y + p)


def gamma(y, p) -> np.ndarray:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return 2 * (np.log(p / y) + y / p - 1)


def tweedie(y, p, power: float = 1.5) -> np.ndarray:
    """For euros a year, most of which are zero."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    a, b = 1 - power, 2 - power
    return 2 * (y**b / (a * b) - y * p**a / a + p**b / b)


DEVIANCE = {"number": poisson, "size": gamma, "premium": tweedie}


def gini(loss, premium, years, order=None) -> float:
    """0: the price says nothing about who has claims. Twice the area between the line of equal
    shares and the share of losses of the cheapest policies."""
    order = np.argsort(premium, kind="stable") if order is None else order
    share = np.cumsum(years[order])
    lost = np.cumsum(loss[order])
    share, lost = np.r_[0, share / share[-1]], np.r_[0, lost / lost[-1]]
    return float(1 - np.trapezoid(lost, share) * 2)


def bands(premium, years, n: int = 10) -> np.ndarray:
    """Ten groups with the same number of years, from the cheapest to the dearest."""
    order = np.argsort(premium, kind="stable")
    share = np.cumsum(years[order]) / years.sum()
    out = np.empty(len(premium), dtype=int)
    out[order] = np.minimum((share * n - 1e-9).astype(int), n - 1)
    return out


def balance(loss, premium, years, n: int = 10) -> dict:
    """Premiums collected over claims paid, in total and in ten groups; 1 is right."""
    band, due = bands(premium, years, n), premium * years
    asked, lost = np.bincount(band, due, n), np.bincount(band, loss, n)
    return {
        "total": float(due.sum() / loss.sum()),
        "bands": (asked / lost).tolist(),
        "mean error of the bands": float(np.abs(asked - lost).sum() / loss.sum()),
    }


class Correction:
    """Learned on other policies. "factor": one number for all. "isotonic": the price of each level
    becomes what policies of that level have cost, and the order stays."""

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def fit(self, loss, premium, years) -> "Correction":
        self.factor = float(loss.sum() / (premium * years).sum())
        if self.kind == "isotonic":
            self.line = IsotonicRegression(out_of_bounds="clip", y_min=1.0)
            self.line.fit(premium, loss / years, sample_weight=years)
        return self

    def apply(self, premium) -> np.ndarray:
        return self.line.predict(premium) if self.kind == "isotonic" else premium * self.factor


def psi(before, now) -> float:
    """Population stability index of two rows of counts: under 0.1 calm, over 0.25 a large shift."""
    a, b = (np.maximum(np.asarray(v) / np.sum(v), 1e-4) for v in (before, now))
    return float(((b - a) * np.log(b / a)).sum())
