"""The ladder: one price for all, the actuary's GLM, trees, and trees on top of the GLM.

Every model has fit(table, y, weight) and predict(table). The same classes serve for the number of
claims a year (Poisson) and for the size of a claim (gamma).
"""

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

from .data import CLAIMS, LOSS, PAID, YEARS
from .markets import Market, check_known

TUNED = Path(__file__).with_name("tuned.json")  # written by evals/tune.py
THREADS = int(os.getenv("THREADS", "2"))
LADDER = ("flat", "glm", "curves", "boosting", "boosting, one way", "glm + correction")


def tuned(name: str) -> dict:
    return json.loads(TUNED.read_text())[name]["settings"]


def target(table: pd.DataFrame, what: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The rows, the truth and its weight, for "number" (claims a year) or "size" (euros)."""
    if what == "number":
        years = table[YEARS].to_numpy()
        return table, table[CLAIMS].to_numpy() / years, years
    hit = table[(table[PAID] > 0) & (table[LOSS] > 0)]
    paid = hit[PAID].to_numpy(dtype=float)
    return hit, hit[LOSS].to_numpy() / paid, paid


def grouped(table: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Every column as the name of its group; a group is called by its lowest value."""
    out = {}
    for c, edges in market.groups.items():
        labels = np.array([f"under {edges[0]}", *(f"from {e}" for e in edges)])
        out[c] = labels[np.searchsorted(edges, table[c].to_numpy(), side="right")]
    return pd.DataFrame(out, index=table.index).assign(**{c: table[c] for c in market.names})


class Flat:
    def __init__(self, market: Market, what: str) -> None:
        pass

    def fit(self, table, y, weight, seed: int = 0) -> "Flat":
        self.level = float(np.average(y, weights=weight))
        return self

    def predict(self, table) -> np.ndarray:
        return np.full(len(table), self.level)


class Glm:
    """curves: splines in the place of the groups made by hand."""

    def __init__(self, market: Market, what: str, alpha: float, curves: bool = False) -> None:
        check_known(market)
        self.market, self.what, self.alpha, self.curves = market, what, alpha, curves

    def _columns(self, table: pd.DataFrame) -> pd.DataFrame:
        return table[self.market.inputs] if self.curves else grouped(table, self.market)

    def fit(self, table, y, weight, seed: int = 0) -> "Glm":
        names = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.curves:
            bend = make_pipeline(
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                SplineTransformer(n_knots=8, knots="quantile", extrapolation="constant"),
            )
            numbers = [*self.market.groups, *self.market.raw]
            columns = make_column_transformer((bend, numbers), (names, list(self.market.names)))
        else:
            columns = names
        make = PoissonRegressor if self.what == "number" else GammaRegressor
        last = make(alpha=self.alpha, solver="newton-cholesky", max_iter=200)
        self.model = make_pipeline(columns, last)
        self.model.fit(
            self._columns(table), y, **{f"{last.__class__.__name__.lower()}__sample_weight": weight}
        )
        return self

    def predict(self, table) -> np.ndarray:
        return self.model.predict(self._columns(table))

    def factors(self) -> tuple[float, dict[str, dict[str, float]]]:
        """The level of the base customer, and what each group multiplies it by. The base is the
        first group of every column."""
        if self.curves:
            raise ValueError("Curves have no table of factors.")
        encoder, last = self.model[0], self.model[1]
        level, start, out = float(last.intercept_), 0, {}
        for column, groups in zip(encoder.feature_names_in_, encoder.categories_, strict=True):
            b = last.coef_[start : start + len(groups)]
            start += len(groups)
            level += float(b[0])
            out[column] = {str(g): float(np.exp(v - b[0])) for g, v in zip(groups, b, strict=True)}
        return float(np.exp(level)), out


class Boosting:
    def __init__(self, market: Market, what: str, settings: dict, one_way: bool = False) -> None:
        check_known(market)
        self.market, self.what, self.settings, self.one_way = market, what, settings, one_way
        self.levels: dict[str, list[str]] = {}

    def _columns(self, table: pd.DataFrame) -> pd.DataFrame:
        x = table[self.market.inputs].copy()
        for c in self.market.names:
            x[c] = pd.Categorical(x[c], categories=self.levels[c])
        return x

    def fit(self, table, y, weight, seed: int = 0, start=None) -> "Boosting":
        if not self.levels:
            self.levels = {c: sorted(table[c].unique()) for c in self.market.names}
        up = [int(self.one_way and c in self.market.up) for c in self.market.inputs]
        self.model = lgb.LGBMRegressor(
            objective="poisson" if self.what == "number" else "gamma",
            **self.settings, monotone_constraints=up, random_state=seed, n_jobs=THREADS,
            deterministic=True, force_row_wise=True, verbose=-1,
        ).fit(self._columns(table), y, sample_weight=weight, init_score=start)  # fmt: skip
        return self

    def raw(self, table) -> np.ndarray:
        return self.model.predict(self._columns(table), raw_score=True)

    def predict(self, table) -> np.ndarray:
        return np.exp(self.raw(table))


class Corrected:
    """A GLM first; small trees learn only what it left over."""

    def __init__(self, market: Market, what: str, alpha: float, settings: dict) -> None:
        self.glm = Glm(market, what, alpha)
        self.trees = Boosting(market, what, settings)

    def fit(self, table, y, weight, seed: int = 0) -> "Corrected":
        self.glm.fit(table, y, weight)
        self.trees.fit(table, y, weight, seed, start=np.log(self.glm.predict(table)))
        return self

    def predict(self, table) -> np.ndarray:
        return self.glm.predict(table) * self.trees.predict(table)


def make(name: str, market: Market, what: str):
    def known(model: str):
        return tuned(f"{model}, {market.name}, {what}")

    if name == "flat":
        return Flat(market, what)
    if name in ("glm", "curves"):
        return Glm(market, what, **known(name), curves=name == "curves")
    if name.startswith("boosting"):
        return Boosting(market, what, known("boosting"), one_way=name.endswith("one way"))
    return Corrected(market, what, known("glm")["alpha"], known("glm + correction"))


class Tariff:
    """The number of claims times their size, times one factor for the large claims."""

    def __init__(self, name: str, market: Market) -> None:
        self.number, self.size = (make(name, market, what) for what in ("number", "size"))

    def fit(self, table: pd.DataFrame, seed: int = 0) -> "Tariff":
        for model, what in ((self.number, "number"), (self.size, "size")):
            rows, y, weight = target(table, what)
            model.fit(rows, y, weight, seed=seed)
            if what == "number" and isinstance(model, Boosting):
                self.size.levels = model.levels  # a name without a claim keeps its code
        return self

    def premium(self, table: pd.DataFrame) -> np.ndarray:
        """Expected claims in euros for one year, each claim up to 100,000."""
        return self.number.predict(table) * self.size.predict(table)
