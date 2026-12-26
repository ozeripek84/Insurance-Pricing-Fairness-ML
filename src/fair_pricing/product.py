"""What is shipped: the GLM and LightGBM side by side, both balanced, with a reason for each price.
A folder for each country with two tree files and `about.json`; no policy is in them."""

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import data, metrics, models
from .data import LOSS, ROOT, YEARS
from .markets import MARKETS, Market

FOLDER = ROOT / "models"
SHIFTED = 0.25  # PSI over which a column counts as different
TREES = "boosting, one way"


@dataclass
class Product:
    about: dict
    trees: dict[str, lgb.Booster]  # "number" and "size"

    @property
    def market(self) -> Market:
        return MARKETS[self.about["country"]]

    def _columns(self, table: pd.DataFrame) -> pd.DataFrame:
        x = table[self.market.inputs].copy()
        for c in self.market.names:
            known = self.about["levels"][c]
            x[c] = pd.Categorical(x[c].where(x[c].isin(known)), categories=known)
        return x

    def glm(self, table: pd.DataFrame) -> np.ndarray:
        groups = models.grouped(table, self.market)
        price = np.full(len(table), self.about["glm"]["base"])
        for c, factors in self.about["glm"]["factors"].items():
            price = price * groups[c].map(factors).to_numpy(dtype=float)
        return price

    def boosting(self, table: pd.DataFrame) -> np.ndarray:
        x = self._columns(table)
        return self.about["trees factor"] * self.trees["number"].predict(x) * (
            self.trees["size"].predict(x)
        )  # fmt: skip

    def reasons(self, one: pd.DataFrame) -> dict:
        """What each column multiplies the price by: against the average policy, in both models."""
        groups, x = models.grouped(one, self.market).iloc[0], self._columns(one)
        parts = sum(
            np.asarray(t.predict(x, pred_contrib=True))[0, :-1] for t in self.trees.values()
        )
        middle = self.about["glm"]["average factor"]
        factors = self.about["glm"]["factors"]
        glm = {c: factors[c][groups[c]] / middle[c] for c in groups.index}
        trees = {c: float(np.exp(v)) for c, v in zip(self.market.inputs, parts, strict=True)}
        return {
            c: {"group": str(groups.get(c, "")), "glm": round(glm.get(c, 1.0), 3),
                "boosting": round(trees[c], 3)}
            for c in self.market.inputs
        }  # fmt: skip


def edges(x: np.ndarray, bins: int = 10) -> list[float]:
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])).tolist()


def shares(table: pd.DataFrame, market: Market, cuts: dict, levels: dict) -> dict[str, list[int]]:
    """How many policies fall into each group of each column; unknown names are the last group."""
    out = {}
    for c, k in cuts.items():
        places = np.searchsorted(k, table[c].to_numpy(), side="right")
        out[c] = np.bincount(places, minlength=len(k) + 1).tolist()
    for c in market.names:
        known = {v: i for i, v in enumerate(levels[c])}
        places = table[c].map(known).fillna(len(known)).astype(int)
        out[c] = np.bincount(places, minlength=len(known) + 1).tolist()
    return out


def train(table: pd.DataFrame, country: str, seed: int = 0) -> Product:
    market = MARKETS[country]
    past, tune = data.take(table, "train"), data.take(table, "tune")
    glm = models.Tariff("glm", market).fit(past)
    trees = models.Tariff(TREES, market).fit(past, seed)
    loss, years = (tune[c].to_numpy(dtype=float) for c in (LOSS, YEARS))
    fix = {
        name: metrics.Correction("factor").fit(loss, t.premium(tune), years).factor
        for name, t in (("glm", glm), ("trees", trees))
    }
    (base, number), (level, size) = glm.number.factors(), glm.size.factors()
    factors = {c: {g: f * size[c].get(g, 1.0) for g, f in number[c].items()} for c in number}
    groups = models.grouped(past, market)
    average = {
        c: float(np.exp(np.average(np.log(groups[c].map(f).astype(float)), weights=past[YEARS])))
        for c, f in factors.items()
    }
    levels = trees.number.levels
    numbers = [*market.groups, *market.raw]
    cuts = {c: edges(past[c].to_numpy()) for c in numbers}
    about = {
        "country": country, "policies": len(past), "levels": levels,
        "glm": {"base": base * level * fix["glm"], "factors": factors, "average factor": average},
        "trees factor": fix["trees"],
        "limits": {c: [float(past[c].min()), float(past[c].max())] for c in numbers},
        "watch": {"cuts": cuts, "counts": shares(past, market, cuts, levels)},
    }  # fmt: skip
    boosters = {w: m.model.booster_ for w, m in (("number", trees.number), ("size", trees.size))}
    return Product(about, boosters)


def save(product: Product, folder: Path = FOLDER) -> None:
    folder = folder / product.about["country"]
    folder.mkdir(parents=True, exist_ok=True)
    for what, booster in product.trees.items():
        booster.save_model(folder / f"{what}.txt")
    (folder / "about.json").write_text(json.dumps(product.about, indent=1) + "\n")


def load(country: str, folder: Path = FOLDER) -> Product:
    folder = folder / country
    if not (folder / "about.json").exists():
        raise SystemExit(f"There is no tariff in {folder}. Train one first: uv run pricing train")
    trees = {w: lgb.Booster(model_file=folder / f"{w}.txt") for w in ("number", "size")}
    return Product(json.loads((folder / "about.json").read_text()), trees)


def check(product: Product, table: pd.DataFrame) -> dict:
    """A new book of policies: which columns moved and, once the claims are known, whether the
    premiums cover them, in total and from the cheapest to the dearest tenth."""
    about, market = product.about, product.market
    watch = about["watch"]
    now = shares(table, market, watch["cuts"], about["levels"])
    moved = {c: round(metrics.psi(watch["counts"][c], now[c]), 3) for c in now}
    out = {
        "policies": len(table),
        "columns that moved": {c: v for c, v in moved.items() if v > SHIFTED},
        "highest shift": max(moved.values()),
    }
    if LOSS not in table or not table[LOSS].any():
        return out | {"result": None}
    loss, years = (table[c].to_numpy(dtype=float) for c in (LOSS, YEARS))
    result = {}
    for name, price in (("glm", product.glm(table)), ("boosting", product.boosting(table))):
        b = metrics.balance(loss, price, years)
        result[name] = {
            "premiums over claims": round(b["total"], 4),
            "in tenths, cheapest first": [round(v, 3) for v in b["bands"]],
            "gini": round(metrics.gini(loss, price, years), 4),
            "deviance": round(
                float(np.average(metrics.tweedie(loss / years, price), weights=years)), 4
            ),
        }
    return out | {"result": result}
