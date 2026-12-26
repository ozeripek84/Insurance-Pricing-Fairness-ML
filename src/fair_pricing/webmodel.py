"""A small relative of both tariffs that runs in a browser.

web/model.json holds, for each country, the factors of the GLM, small trees for the number of claims
(their size comes from the GLM), the limits of the inputs and the price at every percent of the
policies. No policy is in it. web/model.js computes what `price` computes here.
"""

import json
from bisect import bisect_right

import numpy as np
import pandas as pd

from . import data, metrics, models
from .data import CLAIMS, LOSS, ROOT, YEARS
from .markets import MARKETS

FILE = ROOT / "web" / "model.json"
STEPS = 100
SETTINGS = {  # small by choice, not tuned
    "n_estimators": 80, "num_leaves": 12, "learning_rate": 0.1, "min_child_samples": 1000,
}  # fmt: skip


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [column, cut, left, right], where the cut of a column with names is the
    list of codes that go left; or [value]."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 5)]
    else:
        cut = node["threshold"]
        if node["decision_type"] == "==":
            cut = [int(c) for c in cut.split("||")]
        left, right = _flat(node["left_child"], out), _flat(node["right_child"], out)
        out[at] = [node["split_feature"], cut, left, right]
    return at


def train(table: pd.DataFrame, country: str) -> dict:
    market = MARKETS[country].without(*MARKETS[country].raw)  # nobody types a longitude
    past, tune = data.take(table, "train"), data.take(table, "tune")
    glm = models.Tariff("glm", market).fit(past)
    small = models.Boosting(market, "number", SETTINGS, one_way=True)
    small.fit(*models.target(past, "number"))
    parts = {}
    for what in ("number", "size"):
        base, factors = getattr(glm, what).factors()
        rounded = {c: {g: round(f, 5) for g, f in k.items()} for c, k in factors.items()}
        parts[what] = {"base": base, "factors": rounded}
    trees = []
    for t in small.model.booster_.dump_model()["tree_info"]:
        nodes: list = []
        _flat(t["tree_structure"], nodes)
        trees.append(nodes)
    model = {
        "inputs": market.inputs, "groups": {c: list(g) for c, g in market.groups.items()},
        "names": small.levels, "glm": parts, "trees": trees, "factor": {"glm": 1, "boosting": 1},
        "limits": {
            c: [float(f(past[c])) for f in (np.min, np.median, np.max)] for c in market.groups
        },
    }  # fmt: skip
    loss, years = (tune[c].to_numpy(dtype=float) for c in (LOSS, YEARS))
    prices = many(model, tune)
    for name, p in prices.items():
        fixed = metrics.Correction("factor").fit(loss, p, years).factor
        model["factor"][name] = round(fixed, 6)
    dear = prices["boosting"] * model["factor"]["boosting"]
    model["percent"] = np.quantile(dear, np.arange(1, STEPS) / STEPS).round(3).tolist()
    model["claims a year"] = round(float(past[CLAIMS].sum() / past[YEARS].sum()), 4)
    return model


def group(edges: list, value: float) -> str:
    i = bisect_right(edges, value)
    return f"from {edges[i - 1]}" if i else f"under {edges[0]}"


def glm_part(model: dict, one: dict, what: str) -> tuple[float, dict]:
    part, out = model["glm"][what], {}
    price = part["base"]
    for c in part["factors"]:
        g = group(model["groups"][c], one[c]) if c in model["groups"] else one[c]
        out[c] = part["factors"][c][g]
        price *= out[c]
    return price, out


def price(model: dict, one: dict) -> dict:
    """one: every name in model["inputs"], a number or a name."""
    number, by_number = glm_part(model, one, "number")
    size, by_size = glm_part(model, one, "size")
    names = model["names"]
    row = [names[c].index(one[c]) if c in names else one[c] for c in model["inputs"]]
    total = 0.0
    for nodes in model["trees"]:
        n = nodes[0]
        while len(n) > 1:
            v = row[n[0]]
            left = v in n[1] if isinstance(n[1], list) else v <= n[1]
            n = nodes[n[2] if left else n[3]]
        total += n[0]
    boosting = float(np.exp(total)) * size * model["factor"]["boosting"]
    return {
        "glm": number * size * model["factor"]["glm"],
        "boosting": boosting,
        "factors": {c: by_number[c] * by_size[c] for c in by_number},
        "cheaper_than": 1 - bisect_right(model.get("percent", []), boosting) / STEPS,
    }


def many(model: dict, table: pd.DataFrame) -> dict[str, np.ndarray]:
    found = [price(model, one) for one in table[model["inputs"]].to_dict("records")]
    return {k: np.array([f[k] for f in found]) for k in ("glm", "boosting")}


def save(models_: dict[str, dict]) -> None:
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(models_, separators=(",", ":"), allow_nan=False) + "\n")


def load() -> dict[str, dict]:
    return json.loads(FILE.read_text())
