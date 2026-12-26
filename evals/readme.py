"""Writes the tables, the charts and every number of the README and the model card from
evals/results/. With --check it changes nothing and stops if a number on the page is not the one
that was measured.

uv run python evals/readme.py [--check]
"""

import json
import re
import sys

import charts

from fair_pricing.data import ROOT

RESULTS = ROOT / "evals" / "results"
PAGES = [ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"]
MODELS = {
    "flat": "Everyone pays the same",
    "glm": "GLM of the actuary",
    "curves": "GLM with curves",
    "boosting": "LightGBM",
    "boosting, one way": "LightGBM, one-way rules",
    "glm + correction": "GLM + small correction",
}
PRICES = {
    "with the feature": "sees the feature",
    "without the feature": "does not see it",
    "discrimination-free": "discrimination-free",
    "same mean for both": "same mean price for both",
}


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def spct(v: float) -> str:
    return f"{100 * v:+.1f}%"


def shown(d: dict) -> bool:
    return d["low"] > 0 or d["high"] < 0


def gap(d: dict, digits: int = 4) -> str:
    """A difference with its interval."""
    text = f"{d['difference']:+.{digits}f} ({d['low']:+.{digits}f} to {d['high']:+.{digits}f})"
    return text if shown(d) else text + ", not shown"


def off(d: dict) -> str:
    text = f"{spct(d['difference'])} ({spct(d['low'])} to {spct(d['high'])})"
    return text if shown(d) else text + ", not shown"


def euros(d: dict) -> str:
    """Euros for 1,000 insured years."""
    text = "{:+,.0f} ({:+,.0f} to {:+,.0f})".format(
        *(1000 * d[k] for k in ("difference", "low", "high"))
    )
    return text if shown(d) else text + ", not shown"


def span(d: dict) -> str:
    return f"{d['value']:.2f} ({d['low']:.2f} to {d['high']:.2f})"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def ladder_table(m: dict, country: str) -> str:
    rows = []
    for key, name in MODELS.items():
        v = m["ladder"][country][key]
        against = [
            gap(v[w]["against the GLM"], d) if "against the GLM" in v[w] else ""
            for w, d in (("number", 4), ("premium", 2), ("gini", 3))
        ]
        rows.append(
            [name, f"{v['number']['deviance']:.4f}", against[0], f"{v['premium']['deviance']:.2f}",
             against[1], f"{v['gini']['value']:.3f}", against[2]]
        )  # fmt: skip
    return table(
        ["Model", "Number of claims, deviance", "minus GLM", "Premium, deviance", "minus GLM",
         "Gini", "minus GLM"], rows,
    )  # fmt: skip


def size_table(m: dict) -> str:
    rows = []
    for key, name in MODELS.items():
        cells = []
        for c in ("france", "belgium"):
            v = m["ladder"][c][key]["size"]
            cells += [f"{v['deviance']:.3f}",
                      gap(v["against the GLM"], 3) if "against the GLM" in v else ""]  # fmt: skip
        rows.append([name, *cells])
    return table(["Size of a claim, deviance", "France", "minus GLM", "Belgium", "minus GLM"], rows)


def balance_table(m: dict, country: str) -> str:
    rows = []
    for key, name in MODELS.items():
        v = m["balance"][country][key]
        for form in ("as it came", "factor", "isotonic"):
            if form in v:
                f = v[form]
                rows.append(
                    [f"{name}, {form}", off(f["total"]), pct(f["mean error of the bands"]),
                     f"{f['bands'][0]:.2f}", f"{f['bands'][-1]:.2f}", f"{f['gini']:.3f}",
                     f"{v['claims expected over claims seen']:.3f}" if form == "as it came" else ""]
                )  # fmt: skip
    return table(
        ["Model and correction", "Premiums against claims", "Mean error of ten bands",
         "Cheapest tenth", "Dearest tenth", "Gini", "Claims expected / seen"], rows,
    )  # fmt: skip


DUELS = {
    "boosting against glm": "LightGBM against GLM",
    "glm + correction against glm": "GLM + correction against GLM",
    "curves against glm": "GLM with curves against GLM",
    "two GLMs": "GLM against GLM, other customers",
}


def market_table(m: dict, margins: tuple = ("0%",)) -> str:
    rows = []
    for c in ("france", "belgium"):
        for key, name in DUELS.items():
            for margin in margins:
                a, b = (m["market"][c][key][margin][s] for s in ("first", "second"))
                rows.append(
                    [f"{c.title()}, {name}" + (f", {margin}" if len(margins) > 1 else ""),
                     pct(a["share of the years"]), f"{a['claims over premiums']:.2f}",
                     euros(a["result"]), f"{b['claims over premiums']:.2f}", euros(b["result"])]
                )  # fmt: skip
    return table(
        ["Market", "Customers of the first", "Claims / premiums, first", "Its result, €",
         "Claims / premiums, second", "Its result, €"], rows,
    )  # fmt: skip


def fairness_table(m: dict, country: str) -> str:
    f = m["fairness"][country]
    one, two = f["groups"]
    names = {"female": "women", "male": "men", "yes": "65 and older", "no": "under 65"}
    rows = []
    for key in ("glm", "boosting"):
        for form, name in PRICES.items():
            v = f[key][form]
            rows.append(
                [f"{MODELS[key]}, {name}", *(f"{v['mean premium'][g]:.0f}" for g in (one, two)),
                 *(span(v["claims over premiums"][g]) for g in (one, two)),
                 gap(v["deviance, against without"], 3) if form != "without the feature" else "",
                 gap(v["gini, against without"]) if form != "without the feature" else ""]
            )  # fmt: skip
    a, b = names[one], names[two]
    return table(
        ["Price", f"Mean, {a}, €", f"Mean, {b}, €", f"Claims / premiums, {a}",
         f"Claims / premiums, {b}", "Deviance, minus not seeing it", "Gini, minus not seeing it"],
        rows,
    )  # fmt: skip


def back_door_table(m: dict) -> str:
    rows = []
    for c, what in (("belgium", ("female", "male")), ("france", ("yes", "no"))):
        for key in ("glm", "boosting"):
            v = m["fairness"][c][key]["back door"]
            rows.append(
                [f"{'Belgium, sex' if c == 'belgium' else 'France, 65 and older'}, {MODELS[key]}",
                 *(f"{100 * v['mean effect'][g]:+.2f}%" for g in what),
                 *(pct(v["policies moved by over"][k]) for k in ("1%", "5%"))]
            )  # fmt: skip
    return table(
        ["Price without the feature against the discrimination-free one", "Mean, women / 65+",
         "Mean, men / under 65", "Policies moved by over 1%", "by over 5%"], rows,
    )  # fmt: skip


def reasons_table(m: dict) -> str:
    people = m["shipped"]["examples"]
    names = list(people)
    rows = []
    for c in people[names[0]]["reasons"]:
        row = [c]
        for n in names:
            r = people[n]["reasons"][c]
            value = people[n]["policy"][c]
            row += [value, f"× {r['glm']:.2f}", f"× {r['boosting']:.2f}"]
        rows.append(row)
    price = ["**Price, € a year**"]
    for n in names:
        price += ["", f"**{people[n]['glm']:.0f}**", f"**{people[n]['boosting']:.0f}**"]
    head = ["Column"]
    for n in names:
        head += [n[0].upper() + n[1:], "GLM", "LightGBM"]
    return table(head, [*rows, price])


def factors_table(m: dict) -> str:
    """The table of the actuary: number times size of claims, against the cheapest group."""
    number, size = (m["shipped"]["factors"][w] for w in ("number", "size"))
    rows = []
    for c, groups in number.items():
        both = {g: f * size[c].get(g, 1.0) for g, f in groups.items()}
        low = min(both.values())
        if c in ("VehBrand", "Region"):  # many names: the two ends
            order = sorted(both, key=both.get)
            order = [order[0], order[-1]]
        else:
            order = sorted(both, key=lambda g: (not g.startswith("under"), start(g)))
        rows.append([c, " · ".join(f"{g}: {both[g] / low:.2f}" for g in order)])
    return "\n".join(
        ["| Column | Factor of each group, cheapest group = 1 |", "| --- | --- |"]
        + [f"| {a} | {b} |" for a, b in rows]
    )


def start(group: str) -> float:
    last = group.split()[-1]
    return float(last) if last.isdigit() else 0.0


def regions_table(m: dict) -> str:
    rows = sorted(m["regions"]["france"]["regions"], key=lambda r: -r["claims"])[:8]
    return table(
        ["Region", "Claims", "GLM, knew it", "GLM, never saw it", "LightGBM, knew it",
         "LightGBM, never saw it", "Differs most in", "PSI"],
        [[r["region"], f"{r['claims']:,}", *(f"{r[k]:.2f}" for k in (
            "glm home", "glm guest", "boosting home", "boosting guest")),
          r["column that differs most"], f"{r['PSI']:.2f}"] for r in rows],
    )  # fmt: skip


def cost_table(m: dict) -> str:
    return table(
        ["Model", "Training, s", "1,000 prices, ms"],
        [[MODELS[k], f"{c['fit']:.1f}", f"{1e6 * c['price'] / c['priced']:.1f}"]
         for k, c in m["costs"].items()],
    )  # fmt: skip


def groups_table(m: dict) -> str:
    rows = []
    for c in ("france", "belgium"):
        for name, v in m["shipped"][c]["groups"].items():
            rows.append(
                [f"{c.title()}, {name}", f"{v['years']:,}", f"{v['claims']:,}",
                 f"{v['mean premium']:.0f}", span(v["claims over premiums"])]
            )  # fmt: skip
    return table(["Group", "Insured years", "Claims", "Mean premium, €", "Claims / premiums"], rows)


TABLES = {
    "ladder, France": lambda m: ladder_table(m, "france"),
    "ladder, Belgium": lambda m: ladder_table(m, "belgium"),
    "size": size_table,
    "balance, France": lambda m: balance_table(m, "france"),
    "market": market_table,
    "fairness, Belgium": lambda m: fairness_table(m, "belgium"),
    "fairness, France": lambda m: fairness_table(m, "france"),
    "back door": back_door_table,
    "reasons": reasons_table,
    "factors": factors_table,
    "regions": regions_table,
    "costs": cost_table,
    "groups": groups_table,
}
SHOW = {
    "pct": pct,
    "spct": spct,
    "gap": gap,
    "off": off,
    "euros": euros,
    "span": span,
    "n": lambda v: f"{v:,}",
    "f0": lambda v: f"{v:.0f}",
    "f2": lambda v: f"{v:.2f}",
    "f3": lambda v: f"{v:.3f}",
    "f4": lambda v: f"{v:.4f}",
    "m": lambda v: f"{v / 1e6:.2f} million",
}


def value(m: dict, path: str) -> str:
    """'ladder/france/boosting/number/deviance:f4' is one number of the results."""
    path, how = path.rsplit(":", 1)
    for step in path.split("/"):
        m = m[int(step)] if isinstance(m, list) else m[step]
    return SHOW[how](m)


def fill(page: str, m: dict) -> str:
    def block(found) -> str:
        return f"<!-- table {found[1]} -->\n{TABLES[found[1]](m)}\n<!-- /table -->"

    page = re.sub(r"<!-- table (.+?) -->\n.*?<!-- /table -->", block, page, flags=re.S)
    return re.sub(
        r"<!--=(.+?)-->.*?<!--/-->", lambda f: f"<!--={f[1]}-->{value(m, f[1])}<!--/-->", page
    )


def results() -> dict:
    m = json.loads((RESULTS / "measured.json").read_text())
    m["shipped"] = json.loads((RESULTS / "shipped.json").read_text())
    return m


def main() -> None:
    m, wrong = results(), []
    for name, svg in charts.draw(m).items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text() != svg:
            wrong.append(name)
            if "--check" not in sys.argv:
                file.write_text(svg)
    for page in PAGES:
        old = page.read_text()
        new = fill(old, m)
        if old != new:
            wrong.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new)
    if "--check" in sys.argv and wrong:
        raise SystemExit(f"Not the measured numbers: {', '.join(wrong)}")
    print("changed: " + ", ".join(wrong) if wrong else "every number is the measured one")


if __name__ == "__main__":
    main()
