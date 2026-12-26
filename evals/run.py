"""Trains every model and prices the tune and test policies. Leaves one number for each policy in
cache/ (never in git) and what each training cost.

uv run python evals/run.py [--only regions]
"""

import argparse
import hashlib
import json
import time
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fair_pricing import data, markets, models
from fair_pricing.data import CLAIMS, KEY, LOSS, POLICY, YEARS
from fair_pricing.markets import MARKETS

CACHE = data.ROOT / "cache"
SEEDS = {"boosting": 3, "boosting, one way": 3, "glm + correction": 3}
OPENML = "https://data.openml.org/datasets/0004/41214/dataset_41214.pq"
OPENML_SHA256 = "aead80a9ac68baf2c78fc1beaa287441d88d06cc11be60a1f226784d164c6dd7"


def everyone(country: str) -> pd.DataFrame:
    table = markets.with_protected(data.load(country), MARKETS[country])
    return table.assign(part=data.part(table))


def keep(name: str, columns: dict, index, note: dict | None = None) -> None:
    CACHE.mkdir(exist_ok=True)
    pd.DataFrame(columns, index=index).to_parquet(CACHE / f"{name}.parquet")
    (CACHE / f"{name}.json").write_text(json.dumps(note or {}))
    print(name, note or "", flush=True)


def ladder(country: str, table: pd.DataFrame) -> None:
    past, rest = table[table["part"] == "train"], table[table["part"] != "train"]
    for name in models.LADDER:
        out, note = {}, {}
        for seed in range(SEEDS.get(name, 1)):
            start = time.perf_counter()
            tariff = models.Tariff(name, MARKETS[country]).fit(past, seed)
            middle = time.perf_counter()
            out[f"number {seed}"] = tariff.number.predict(rest)
            out[f"size {seed}"] = tariff.size.predict(rest)
            end = time.perf_counter()
            note = {"fit": round(middle - start, 2), "price": round(end - middle, 3)}
        keep(f"{country}-{name}", out, rest.index, note | {"priced": len(rest)})


def fairness(country: str, table: pd.DataFrame) -> None:
    """Three models: one that cannot see the feature, one that can, asked for each of its values."""
    market = MARKETS[country]
    blind = market.without("DrivAge") if country == "france" else market
    past, rest = table[table["part"] == "train"], table[table["part"] != "train"]
    c = market.protected
    for name in ("glm", "boosting"):
        out = {"blind": models.Tariff(name, blind).fit(past).premium(rest)}
        knows = models.Tariff(name, blind.knowing(c)).fit(past)
        for value in sorted(past[c].unique()):
            out[f"as {value}"] = knows.premium(rest.assign(**{c: value}))
        shares = past.groupby(c)[YEARS].sum() / past[YEARS].sum()
        keep(f"{country}-fair-{name}", out, rest.index, {"shares": shares.to_dict()})
    x = models.Boosting(blind, "number", {})
    x.levels = {n: sorted(past[n].unique()) for n in blind.names}
    truth = past[c] == sorted(past[c].unique())[-1]
    trees = lgb.LGBMClassifier(
        n_estimators=200, num_leaves=31, learning_rate=0.05, min_child_samples=200,
        random_state=0, n_jobs=models.THREADS, verbose=-1,
    ).fit(x._columns(past), truth)  # fmt: skip
    plain = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    plain.fit(models.grouped(past, blind).pipe(pd.get_dummies), truth)
    dummies = models.grouped(rest, blind).pipe(pd.get_dummies)
    dummies = dummies.reindex(columns=plain.feature_names_in_, fill_value=False)
    guess = {
        "trees": trees.predict_proba(x._columns(rest))[:, 1],
        "logistic": plain.predict_proba(dummies)[:, 1],
    }
    keep(f"{country}-proxy", guess, rest.index)


def halves(country: str, table: pd.DataFrame) -> None:
    """Two insurers with the same GLM and different customers in their files."""
    past, rest = table[table["part"] == "train"], table[table["part"] != "train"]
    side = past[KEY].map(lambda k: hashlib.sha256(f"half {k}".encode()).digest()[0] % 2)
    out = {
        f"half {i}": models.Tariff("glm", MARKETS[country]).fit(past[side == i]).premium(rest)
        for i in (0, 1)
    }
    keep(f"{country}-halves", out, rest.index)


def regions(country: str, table: pd.DataFrame) -> None:
    """Every French region is priced by a model that never saw it, and by one that did."""
    market = MARKETS["france"].without("Region")
    past, rest = table[table["part"] == "train"], table[table["part"] != "train"]
    out = {}
    for name in ("glm", "boosting"):
        model = models.make(name, MARKETS["france"], "number")
        settings = {"alpha": model.alpha} if name == "glm" else {"settings": model.settings}
        kind = models.Glm if name == "glm" else models.Boosting

        def fit(rows, kind=kind, settings=settings):
            return kind(market, "number", **settings).fit(*models.target(rows, "number"))

        out[f"{name} home"] = fit(past).predict(rest)
        guest = pd.Series(np.nan, index=rest.index)
        for region in sorted(past["Region"].unique()):
            here = rest["Region"] == region
            guest[here] = fit(past[past["Region"] != region]).predict(rest[here])
        out[f"{name} guest"] = guest.to_numpy()
    keep("france-regions", out, rest.index)


def openml() -> pd.Series:
    """The number of claims in the copy that most tutorials use."""
    file = data.DATA / "openml-41214.parquet"
    if not file.exists():
        urllib.request.urlretrieve(OPENML, file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != OPENML_SHA256:
        raise SystemExit(f"{file} is not the version that was measured here.")
    copy = pd.read_parquet(file, columns=["IDpol", "ClaimNb"])
    return copy.set_index(copy["IDpol"].astype(int))["ClaimNb"].astype(int)


def controls(country: str, table: pd.DataFrame) -> None:
    market = MARKETS["france"]
    past, rest = table[table["part"] == "train"], table[table["part"] != "train"]
    settings = models.tuned("boosting, france, number")
    out = {}

    def trees(rows, y, weight):
        return models.Boosting(market, "number", settings).fit(rows, y, weight)

    r = np.random.default_rng(5)
    mixed = past.assign(**{CLAIMS: 0})
    order = r.permutation(len(past))
    mixed[[CLAIMS, YEARS]] = past[[CLAIMS, YEARS]].to_numpy()[order]
    out["claims shuffled"] = trees(*models.target(mixed, "number")).predict(rest)

    # Every policy counts as a whole year, in training; the price of the year is then too low.
    count = past[CLAIMS].to_numpy(dtype=float)
    out["exposure ignored"] = trees(past, count, np.ones(len(past))).predict(rest)

    # The amount of the claims as an input, past the check that forbids it.
    leaky = lgb.LGBMRegressor(
        objective="poisson", **settings, random_state=0, n_jobs=models.THREADS, verbose=-1
    )
    numbers = list(market.groups)
    leaky.fit(past[[*numbers, LOSS]], count / past[YEARS], sample_weight=past[YEARS])
    out["amount as an input"] = leaky.predict(rest[[*numbers, LOSS]])

    # Split by row: half of the test rows are learned, the other half is priced, and back.
    test = np.flatnonzero(table["part"] == "test")
    half = r.random(len(test)) < 0.5
    for name in ("glm", "boosting"):
        found = pd.Series(np.nan, index=rest.index)
        for side in (half, ~half):
            judged = np.zeros(len(table), dtype=bool)
            judged[test[side]] = True
            rows = table.iloc[r.choice(np.flatnonzero(~judged), len(past), replace=False)]
            model = models.make(name, market, "number").fit(*models.target(rows, "number"))
            found[table.index[judged]] = model.predict(table[judged])
        out[f"split by row, {name}"] = found.to_numpy()

    more = past[POLICY].map(openml()).clip(upper=data.MOST_CLAIMS)
    copy = past.assign(**{CLAIMS: more.astype(int)})
    model = models.make("glm", market, "number").fit(*models.target(copy, "number"))
    out["openml"] = model.predict(rest)
    note = {"claims": int(past[CLAIMS].sum()), "claims, openml": int(more.sum())}
    keep("france-controls", out, rest.index, note)


STEPS = {
    "ladder": (ladder, ("france", "belgium")),
    "fairness": (fairness, ("belgium", "france")),
    "halves": (halves, ("france", "belgium")),
    "regions": (regions, ("france",)),
    "controls": (controls, ("france",)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(STEPS))
    args = parser.parse_args()
    for name, (step, countries) in STEPS.items():
        if args.only in (None, name):
            for country in countries:
                step(country, everyone(country))


if __name__ == "__main__":
    main()
