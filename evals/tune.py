"""Settings for each model, from the train and tune policies only.

uv run python evals/tune.py [--only france]
"""

import argparse
import json
import time

import numpy as np

from fair_pricing import data, metrics, models
from fair_pricing.markets import MARKETS

RESULTS = data.ROOT / "evals" / "results"
TRIES = 30
ALPHAS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def draw(r: np.random.Generator, small: bool, few: bool) -> dict:
    """small: trees that only correct a GLM. few: the size of claims has a tenth of the rows."""
    return {
        "n_estimators": int(r.choice([25, 50, 100, 200] if small else [100, 200, 400, 800])),
        "learning_rate": float(r.choice([0.01, 0.02, 0.05] if small else [0.02, 0.05, 0.1])),
        "num_leaves": int(r.choice([4, 8, 15] if small or few else [7, 15, 31, 63])),
        "min_child_samples": int(r.choice([50, 200, 500] if few else [100, 500, 2000, 5000])),
        "subsample": float(r.choice([0.5, 0.8])),
        "subsample_freq": 1,
        "colsample_bytree": float(r.choice([0.3, 0.6, 1.0])),
        "reg_lambda": float(r.choice([0.0, 1.0, 10.0, 100.0])),
        "cat_smooth": float(r.choice([10.0, 100.0])),
    }


class Judge:
    """Trains on the train policies and keeps the deviance on the tune policies."""

    def __init__(self, country: str, what: str, past, new) -> None:
        self.name, self.what, self.tries = f"{country}, {what}", what, []
        self.past, self.new = models.target(past, what), models.target(new, what)

    def __call__(self, name: str, settings: dict, model) -> None:
        start = time.perf_counter()
        rows, truth, weight = self.new
        p = model.fit(*self.past).predict(rows)
        found = np.average(metrics.DEVIANCE[self.what](truth, p), weights=weight)
        self.tries.append({
            "model": f"{name}, {self.name}", "settings": settings,
            "deviance": round(float(found), 6), "seconds": round(time.perf_counter() - start, 1),
        })  # fmt: skip
        print(json.dumps(self.tries[-1]), flush=True)

    def best(self, name: str) -> dict:
        mine = [t for t in self.tries if t["model"].startswith(name + ",")]
        return min(mine, key=lambda t: t["deviance"])["settings"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=list(MARKETS))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for country in [args.only] if args.only else MARKETS:
        market, whole, tries = MARKETS[country], data.load(country), []
        past, new = data.take(whole, "train"), data.take(whole, "tune")
        for what in ("number", "size"):
            judge = Judge(country, what, past, new)
            for alpha in ALPHAS:
                for name in ("glm", "curves"):
                    model = models.Glm(market, what, alpha, curves=name == "curves")
                    judge(name, {"alpha": alpha}, model)
            alpha = judge.best("glm")["alpha"]
            r = np.random.default_rng(1)
            for _ in range(TRIES):
                s = draw(r, False, what == "size")
                judge("boosting", s, models.Boosting(market, what, s))
                s = draw(r, True, what == "size")
                judge("glm + correction", s, models.Corrected(market, what, alpha, s))
            tries += judge.tries
        lines = ",\n".join(json.dumps(t) for t in tries)
        (RESULTS / f"tuning-{country}.json").write_text(f"[\n{lines}\n]\n")
    best = {}
    for country in MARKETS:
        tries = json.loads((RESULTS / f"tuning-{country}.json").read_text())
        for t in sorted(tries, key=lambda t: -t["deviance"]):
            best[t["model"]] = {k: t[k] for k in ("settings", "deviance")}
    lines = ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(best.items()))
    models.TUNED.write_text("{\n" + lines + "\n}\n")


if __name__ == "__main__":
    main()
