"""Trains what is shipped and measures it on the test policies. Writes web/model.json and
evals/results/shipped.json.

uv run python evals/ship.py
"""

import json
import time

import measure
import numpy as np

from fair_pricing import data, metrics, models, product, webmodel
from fair_pricing.data import LOSS, YEARS
from fair_pricing.markets import MARKETS

RESULTS = data.ROOT / "evals" / "results"
# Two invented drivers, to show where a price comes from.
PEOPLE = {
    "a young driver in a city": {
        "DrivAge": 22, "BonusMalus": 95, "VehAge": 8, "VehPower": 6, "Density": 5000,
        "VehBrand": "B1", "VehGas": "Regular", "Region": "Ile-de-France",
    },
    "an experienced driver in the country": {
        "DrivAge": 55, "BonusMalus": 50, "VehAge": 8, "VehPower": 6, "Density": 60,
        "VehBrand": "B1", "VehGas": "Diesel", "Region": "Centre",
    },
}  # fmt: skip


def groups(book: measure.Book, ours: product.Product) -> dict:
    """Do the premiums of LightGBM, as shipped, cover the claims of each group of drivers?"""
    age = book.test["DrivAge" if book.country == "france" else "ageph"]
    masks = {
        "under 26": age < 26, "26 to 40": age.between(26, 40), "41 to 64": age.between(41, 64),
        "65 and older": age >= 65,
    }  # fmt: skip
    if "sex" in book.test:
        masks |= {"women": book.test["sex"] == "female", "men": book.test["sex"] == "male"}
    price, out = ours.boosting(book.test), {}
    for name, mask in masks.items():
        me = mask.to_numpy()
        out[name] = {
            "years": round(float(book.years[me].sum())),
            "claims": int(book.claims[me].sum()),
            "mean premium": round(float(np.average(price[me], weights=book.years[me])), 2),
            "claims over premiums": measure.ratio(book, price, me),
        }
    return out


def main() -> None:
    found, small = {}, {}
    for country in MARKETS:
        table = data.load(country)
        test = data.take(table, "test")
        start = time.perf_counter()
        ours = product.train(table, country)
        seconds = time.perf_counter() - start
        product.save(ours)
        small[country] = webmodel.train(table, country)
        loss, years = (test[c].to_numpy(dtype=float) for c in (LOSS, YEARS))
        browser = {}
        for name, price in webmodel.many(small[country], test).items():
            browser[name] = {
                "premiums over claims": round(metrics.balance(loss, price, years)["total"], 4),
                "gini": round(metrics.gini(loss, price, years), 4),
                "deviance": round(
                    float(np.average(metrics.tweedie(loss / years, price), weights=years)), 4
                ),
            }
        size = sum((product.FOLDER / country / f"{w}.txt").stat().st_size for w in ours.trees)
        found[country] = {
            "full": product.check(ours, test) | {"seconds": round(seconds, 1)},
            "browser": browser,
            "size, MB": round(size / 1e6, 2),
        }
        found[country]["groups"] = groups(measure.Book(country), ours)
        if country == "france":
            one = {k: test.head(1)[ours.market.inputs].assign(**v) for k, v in PEOPLE.items()}
            found["examples"] = {
                k: {
                    "glm": round(float(ours.glm(x)[0]), 2),
                    "boosting": round(float(ours.boosting(x)[0]), 2),
                    "policy": PEOPLE[k], "reasons": ours.reasons(x),
                }
                for k, x in one.items()
            }  # fmt: skip
            glm = models.Tariff("glm", ours.market).fit(data.take(table, "train"))
            found["factors"] = {w: getattr(glm, w).factors()[1] for w in ("number", "size")}
    webmodel.save(small)
    found["browser, MB"] = round(webmodel.FILE.stat().st_size / 1e6, 2)
    (RESULTS / "shipped.json").write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
