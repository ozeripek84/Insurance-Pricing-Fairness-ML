"""From the prices in cache/ to every number in the README: evals/results/measured.json.

uv run python evals/measure.py [--only market]

The file it writes holds only sums over many policies.
"""

import argparse
import json
import statistics

import numpy as np
import pandas as pd
import run
from sklearn.metrics import roc_auc_score

from fair_pricing import data, metrics, models, product
from fair_pricing.data import ALL, CLAIMS, KEY, LOSS, PAID, POLICY, YEARS
from fair_pricing.markets import MARKETS

RESULTS = data.ROOT / "evals" / "results"
DRAWS = 1000
CHEAPER = (0.0, 0.05, 0.1)


class Book:
    """The tune and test policies of one country, with everything that has been priced."""

    def __init__(self, country: str) -> None:
        self.country, table = country, run.everyone(country)
        rest = table[table["part"] != "train"]
        self.table, self.is_test = rest, (rest["part"] == "test").to_numpy()
        self.test = rest[self.is_test]
        self.years, self.loss = (self.test[c].to_numpy(dtype=float) for c in (YEARS, LOSS))
        self.claims = self.test[CLAIMS].to_numpy(dtype=float)
        self.who, names = pd.factorize(self.test[KEY])
        self.people = len(names)

    def file(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(run.CACHE / f"{self.country}-{name}.parquet").loc[self.table.index]

    def note(self, name: str) -> dict:
        return json.loads((run.CACHE / f"{self.country}-{name}.json").read_text())

    def prices(self, name: str, what: str = "premium") -> list[np.ndarray]:
        """For each seed, the tune and test policies."""
        f = self.file(name)
        seeds = [c.split()[1] for c in f if c.startswith("number")]
        if what == "premium":
            return [(f[f"number {s}"] * f[f"size {s}"]).to_numpy() for s in seeds]
        return [f[f"{what} {s}"].to_numpy() for s in seeds]

    def corrected(self, premium: np.ndarray, kind: str = "factor") -> np.ndarray:
        """Test prices after a correction that was learned on the tune policies."""
        old = self.table[~self.is_test]
        learned = metrics.Correction(kind).fit(
            old[LOSS].to_numpy(), premium[~self.is_test], old[YEARS].to_numpy()
        )
        return learned.apply(premium[self.is_test])

    def draws(self, seed: int = 11):
        """How often each policy counts when cars and drivers are drawn again."""
        r = np.random.default_rng(seed)
        for _ in range(DRAWS):
            times = np.bincount(r.integers(self.people, size=self.people), None, self.people)
            yield times[self.who].astype(float)


def interval(point: float, drawn, digits: int = 5) -> dict:
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {
        "difference": round(float(point), digits),
        "low": round(float(low), digits),
        "high": round(float(high), digits),
    }


def parts(book: Book, name: str, what: str) -> tuple[np.ndarray, np.ndarray]:
    """Weighted deviance of each test policy, mean over the seeds, and the weights."""
    rows = book.test
    if what == "number":
        y, w = book.claims / book.years, book.years
    elif what == "size":
        hit = ((rows[PAID] > 0) & (rows[LOSS] > 0)).to_numpy()
        w = np.where(hit, rows[PAID], 0).astype(float)
        y = np.where(hit, book.loss / np.maximum(w, 1), 1.0)
    else:
        y, w = book.loss / book.years, book.years
    seeds = [p[book.is_test] for p in book.prices(name, what)]
    return np.mean([metrics.DEVIANCE[what](y, p) for p in seeds], axis=0) * w, w


def deviance_gap(book: Book, one: np.ndarray, two: np.ndarray, w: np.ndarray) -> dict:
    """Mean deviance of one minus two; both are already weighted."""
    gap, weight = (np.bincount(book.who, v, book.people) for v in (one - two, w))
    r, drawn = np.random.default_rng(11), []
    for _ in range(DRAWS):
        times = np.bincount(r.integers(book.people, size=book.people), None, book.people)
        drawn.append((gap * times).sum() / (weight * times).sum())
    return interval(gap.sum() / weight.sum(), drawn)


def gini_gap(book: Book, one: list, two: list) -> dict:
    """Gini of one minus two, over test prices."""
    orders = [[np.argsort(p, kind="stable") for p in side] for side in (one, two)]

    def gap(times) -> float:
        a, b = (
            statistics.mean(
                metrics.gini(book.loss * times, None, book.years * times, o) for o in side
            )
            for side in orders
        )
        return a - b

    return interval(gap(np.ones(len(book.loss))), [gap(t) for t in book.draws()], 4)


def ladder(book: Book) -> dict:
    out = {}
    tests = {n: [p[book.is_test] for p in book.prices(n)] for n in models.LADDER}
    for name in models.LADDER:
        found = {}
        for what in ("number", "size", "premium"):
            mine, w = parts(book, name, what)
            found[what] = {"deviance": round(float(mine.sum() / w.sum()), 5)}
            if name not in ("flat", "glm"):
                glm, _ = parts(book, "glm", what)
                found[what]["against the GLM"] = deviance_gap(book, mine, glm, w)
        ginis = [metrics.gini(book.loss, p, book.years) for p in tests[name]]
        found["gini"] = {"value": round(statistics.mean(ginis) if name != "flat" else 0.0, 4)}
        if name not in ("flat", "glm"):
            found["gini"]["against the GLM"] = gini_gap(book, tests[name], tests["glm"])
        out[name] = found
    return out


def balance(book: Book) -> dict:
    """Premiums over claims before and after a correction. The first seed only."""
    out = {}
    for name in models.LADDER:
        premium = book.prices(name)[0]
        forms = {"as it came": premium[book.is_test]}
        for kind in ("factor", "isotonic"):
            if name != "flat" or kind == "factor":
                forms[kind] = book.corrected(premium, kind)
        out[name] = {}
        for form, p in forms.items():
            b = metrics.balance(book.loss, p, book.years)
            drawn = [
                (p * book.years * t).sum() / (book.loss * t).sum() - 1 for t in list(book.draws())
            ]
            y = book.loss / book.years
            out[name][form] = {
                "total": interval(b["total"] - 1, drawn, 4),
                "bands": [round(v, 4) for v in b["bands"]],
                "mean error of the bands": round(b["mean error of the bands"], 4),
                "deviance": round(float(np.average(metrics.tweedie(y, p), weights=book.years)), 4),
                "gini": round(metrics.gini(book.loss, p, book.years), 4),
            }
        number = book.prices(name, "number")[0][book.is_test]
        out[name]["claims expected over claims seen"] = round(
            float((number * book.years).sum() / book.claims.sum()), 4
        )
    whole = book.test[ALL].sum()
    out["money above 100,000 a claim"] = round(float(1 - book.loss.sum() / whole), 4)
    return out


def duel(book: Book, ours: np.ndarray, theirs: np.ndarray) -> dict:
    """Two insurers ask what they expect to pay. The customer of either side moves only if the other
    is cheaper by a margin; before that, half of each policy is with each insurer."""
    out = {}
    for margin in CHEAPER:
        us = np.where(ours < theirs * (1 - margin), 1.0, 0.5)
        us = np.where(theirs < ours * (1 - margin), 0.0, us)
        found = {}
        for name, held, price in (("first", us, ours), ("second", 1 - us, theirs)):
            years, due, lost = held * book.years, held * price * book.years, held * book.loss
            result = (due - lost).sum()
            drawn = [((due - lost) * t).sum() / (book.years * t).sum() for t in book.draws()]
            found[name] = {
                "share of the years": round(float(years.sum() / book.years.sum()), 4),
                "claims over premiums": round(float(lost.sum() / due.sum()), 4),
                # euros for each year insured in the whole market
                "result": interval(result / book.years.sum(), drawn, 2),
            }
        out[f"{100 * margin:g}%"] = found
    return out


def market(book: Book) -> dict:
    ready = {n: book.corrected(book.prices(n)[0]) for n in ("glm", "curves", "boosting")}
    ready["glm + correction"] = book.corrected(book.prices("glm + correction")[0])
    out = {f"{n} against glm": duel(book, ready[n], ready["glm"]) for n in ready if n != "glm"}
    f = book.file("halves")
    one, two = (book.corrected(f[c].to_numpy()) for c in f)
    out["two GLMs"] = duel(book, one, two)
    out["double lift"] = double_lift(book, ready["boosting"], ready["glm"])
    out["mean premium"] = round(float(np.average(ready["glm"], weights=book.years)), 2)
    return out


def double_lift(book: Book, ours, theirs, n: int = 10) -> list[dict]:
    """Policies in ten groups by the ratio of the two prices: which of them is near the truth?"""
    band = metrics.bands(ours / theirs, book.years, n)
    years = np.bincount(band, book.years, n)
    sums = {
        "ratio": np.bincount(band, ours / theirs * book.years, n) / years,
        "boosting": np.bincount(band, ours * book.years, n) / years,
        "glm": np.bincount(band, theirs * book.years, n) / years,
        "seen": np.bincount(band, book.loss, n) / years,
    }
    drawn = np.array(
        [np.bincount(band, book.loss * t, n) / np.bincount(band, book.years * t, n)
         for t in book.draws()]
    )  # fmt: skip
    low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
    sums |= {"seen, low": low, "seen, high": high}
    return [{k: round(float(v[i]), 3) for k, v in sums.items()} for i in range(n)]


def fairness(book: Book) -> dict:
    c = MARKETS[book.country].protected
    group = book.test[c].to_numpy()
    values = sorted(set(group))
    whole = book.table[c].to_numpy()
    out = {"groups": values, "years": {}, "claims a year, euros": {}}
    for v in values:
        me = group == v
        out["years"][v] = round(float(book.years[me].sum() / book.years.sum()), 4)
        out["claims a year, euros"][v] = round(float(book.loss[me].sum() / book.years[me].sum()), 2)
    guess = book.file("proxy")[book.is_test]
    truth = group == values[-1]
    out["other columns give it away, AUC"] = {
        k: round(float(roc_auc_score(truth, guess[k])), 4) for k in guess
    }
    y = book.loss / book.years
    for name in ("glm", "boosting"):
        f, shares = book.file(f"fair-{name}"), book.note(f"fair-{name}")["shares"]
        free = sum(shares[v] * f[f"as {v}"] for v in values).to_numpy()
        blind = f["blind"].to_numpy()
        knows = np.select([whole == v for v in values], [f[f"as {v}"] for v in values])
        level = np.empty(len(blind))
        old, years = ~book.is_test, book.table[YEARS].to_numpy()
        mean = np.average(blind[old], weights=years[old])
        for v in values:
            me = old & (whole == v)
            level[whole == v] = mean / np.average(blind[me], weights=years[me])
        prices = {
            "with the feature": knows, "without the feature": blind,
            "discrimination-free": free, "same mean for both": blind * level,
        }  # fmt: skip
        ready = {k: book.corrected(p) for k, p in prices.items()}
        found = {}
        base = metrics.tweedie(y, ready["without the feature"]) * book.years
        for k, p in ready.items():
            means = {
                v: float(np.average(p[group == v], weights=book.years[group == v])) for v in values
            }
            found[k] = {
                "mean premium": {v: round(m, 2) for v, m in means.items()},
                "gap": round(means[values[-1]] / means[values[0]] - 1, 4),
                "claims over premiums": {
                    v: ratio(book, p, group == v) for v in values
                },
                "gini": round(metrics.gini(book.loss, p, book.years), 4),
                "deviance": round(float(np.average(metrics.tweedie(y, p), weights=book.years)), 4),
            }  # fmt: skip
            if k != "without the feature":
                mine = metrics.tweedie(y, p) * book.years
                found[k]["deviance, against without"] = deviance_gap(book, mine, base, book.years)
                found[k]["gini, against without"] = gini_gap(
                    book, [p], [ready["without the feature"]]
                )
        shift = ready["without the feature"] / ready["discrimination-free"] - 1
        found["back door"] = {
            "mean effect": {
                v: round(float(np.average(shift[group == v], weights=book.years[group == v])), 5)
                for v in values
            },
            "policies moved by over": {
                f"{100 * t:g}%": round(
                    float(book.years[np.abs(shift) > t].sum() / book.years.sum()), 4
                )
                for t in (0.01, 0.02, 0.05)
            },
        }
        out[name] = found
    # The same trees, columns and policies, only another seed: how much do prices move by chance?
    one, two = (book.corrected(p) for p in book.prices("boosting")[:2])
    moved = np.abs(one / two - 1)
    out["boosting trained twice, policies moved by over"] = {
        f"{100 * t:g}%": round(float(book.years[moved > t].sum() / book.years.sum()), 4)
        for t in (0.01, 0.02, 0.05)
    }
    return out


def ratio(book: Book, premium, mine) -> dict:
    due, lost = premium * book.years * mine, book.loss * mine
    drawn = [(lost * t).sum() / (due * t).sum() for t in book.draws()]
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {
        "value": round(float(lost.sum() / due.sum()), 4),
        "low": round(float(low), 4), "high": round(float(high), 4),
    }  # fmt: skip


def regions(book: Book) -> dict:
    f, out = book.file("regions")[book.is_test], {"regions": []}
    y, w = book.claims / book.years, book.years
    for name in ("glm", "boosting"):
        home, guest = f[f"{name} home"].to_numpy(), f[f"{name} guest"].to_numpy()
        a, b = (metrics.poisson(y, p) * w for p in (guest, home))
        out[f"{name}, cost of a new region"] = deviance_gap(book, a, b, w)
    where = book.test["Region"].to_numpy()
    market = MARKETS["france"].without("Region")
    levels = {c: sorted(book.test[c].unique()) for c in market.names}
    for region in sorted(set(where)):
        me = where == region
        others = book.test[~me]
        cuts = {c: product.edges(others[c].to_numpy()) for c in market.groups}
        then, now = (product.shares(t, market, cuts, levels) for t in (others, book.test[me]))
        shift = {c: metrics.psi(then[c], now[c]) for c in now}
        most = max(shift, key=shift.get)
        row = {
            "region": region,
            "years": round(float(w[me].sum())),
            "claims": int(book.claims[me].sum()),
            "column that differs most": most,
            "PSI": round(float(shift[most]), 3),
        }
        for name in ("glm", "boosting"):
            for form in ("home", "guest"):
                p = f[f"{name} {form}"].to_numpy()
                row[f"{name} {form}"] = round(float((p * w)[me].sum() / book.claims[me].sum()), 4)
        out["regions"].append(row)
    for name in ("glm", "boosting"):
        off = [abs(r[f"{name} guest"] - 1) * r["claims"] for r in out["regions"]]
        out[f"{name}, mean error of the total"] = round(sum(off) / book.claims.sum(), 4)
        off = [abs(r[f"{name} home"] - 1) * r["claims"] for r in out["regions"]]
        out[f"{name}, mean error of the total, home"] = round(sum(off) / book.claims.sum(), 4)
    return out


def controls(book: Book) -> dict:
    f, note = book.file("controls")[book.is_test], book.note("controls")
    y, w = book.claims / book.years, book.years
    glm, trees = (book.prices(n, "number")[0][book.is_test] for n in ("glm", "boosting"))
    flat = book.prices("flat", "number")[0][book.is_test]

    def loss(p):
        return metrics.poisson(y, p) * w

    def total(p) -> float:
        return round(float((p * w).sum() / book.claims.sum()), 4)

    return {
        "claims shuffled, against flat": deviance_gap(
            book, loss(f["claims shuffled"].to_numpy()), loss(flat), w
        ),
        "exposure ignored, claims expected over seen": total(f["exposure ignored"].to_numpy()),
        "amount as an input, against LightGBM": deviance_gap(
            book, loss(f["amount as an input"].to_numpy()), loss(trees), w
        ),
        "split by row, LightGBM, against by driver": deviance_gap(
            book, loss(f["split by row, boosting"].to_numpy()), loss(trees), w
        ),
        "split by row, GLM, against by driver": deviance_gap(
            book, loss(f["split by row, glm"].to_numpy()), loss(glm), w
        ),
        "openml, claims expected over seen": total(f["openml"].to_numpy()),
        "current version, claims expected over seen": total(glm),
        "claims in training": note["claims"],
        "claims in training, openml": note["claims, openml"],
    }


def openml_facts(whole: pd.DataFrame) -> dict:
    """The copy of the French file that most tutorials use, against the current version."""
    copy = run.openml()
    paid = whole.set_index(POLICY)[PAID].reindex(copy.index).fillna(0)
    without = copy - paid
    return {
        "policies": len(copy),
        "claims": int(copy.sum()),
        "claims without an amount": int(without.sum()),
        "policies with such claims": int((without > 0).sum()),
    }


def book_facts(book: Book) -> dict:
    whole = run.everyone(book.country)
    size = whole.groupby(KEY).size()
    extra = {"openml": openml_facts(whole)} if book.country == "france" else {}
    return extra | {
        "policies": len(whole),
        "cars and drivers": len(size),
        "rows that share car and driver": round(float(size[size > 1].sum() / len(whole)), 4),
        "claims": int(whole[PAID].sum()),
        "test": {
            "policies": len(book.test), "cars and drivers": book.people,
            "years": round(float(book.years.sum())), "claims": int(book.claims.sum()),
            "euros": round(float(book.loss.sum())),
        },
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="measure this part again and keep the rest")
    only = parser.parse_args().only
    file = RESULTS / "measured.json"
    result = json.loads(file.read_text()) if only else {}
    books = {c: Book(c) for c in MARKETS}
    for name, part, countries in (
        ("data", book_facts, MARKETS), ("ladder", ladder, MARKETS), ("balance", balance, MARKETS),
        ("market", market, MARKETS), ("fairness", fairness, MARKETS),
        ("regions", regions, ["france"]), ("controls", controls, ["france"]),
    ):  # fmt: skip
        if only in (None, name):
            result[name] = {c: part(books[c]) for c in countries}
            print(name, flush=True)
    result["costs"] = {n: books["france"].note(n) for n in models.LADDER}
    RESULTS.mkdir(exist_ok=True)
    file.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
