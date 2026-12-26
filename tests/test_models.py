import json
import sys

import measure
import numpy as np
import pytest
import run

from fair_pricing import data, models
from fair_pricing.data import CLAIMS, LOSS, YEARS
from fair_pricing.markets import BELGIUM, FRANCE, Market

SMALL = {"n_estimators": 30, "min_child_samples": 50}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No test depends on what evals/tune.py has found."""
    known = lambda n: {"alpha": 1e-4} if n.startswith(("glm,", "curves")) else SMALL  # noqa: E731
    monkeypatch.setattr(models, "tuned", known)


def test_what_only_the_year_brings_stops_the_training(france):
    leaky = Market("france", FRANCE.groups | {LOSS: (1,)}, FRANCE.names, (), (), "sex")
    for make in (
        lambda m: models.Glm(m, "number", 0.1),
        lambda m: models.Boosting(m, "number", {}),
    ):
        with pytest.raises(ValueError, match="after the year: loss"):
            make(leaky)
        make(FRANCE)


@pytest.mark.parametrize("name", models.LADDER)
def test_every_model_finds_the_young_and_the_bad_history(france, name):
    price = models.Tariff(name, FRANCE).fit(france).premium(france)
    assert (price > 0).all()
    total = (price * france[YEARS]).sum() / france[LOSS].sum()
    assert total == pytest.approx(1, abs=0.1)
    if name != "flat":
        young = france["DrivAge"] < 26
        assert price[young].mean() > 1.3 * price[~young].mean()


def test_the_factors_are_the_price(france):
    model = models.Glm(FRANCE, "number", 1e-4).fit(*models.target(france, "number"))
    base, factors = model.factors()
    one = france.head(20)
    groups = models.grouped(one, FRANCE)
    by_hand = [base * np.prod([factors[c][g[c]] for c in groups]) for _, g in groups.iterrows()]
    np.testing.assert_allclose(by_hand, model.predict(one))


def test_one_way_means_one_way(france):
    model = models.Boosting(FRANCE, "number", SMALL, one_way=True)
    model.fit(*models.target(france, "number"))
    for column in FRANCE.up:
        one = france.head(200)
        prices = [model.predict(one.assign(**{column: v})) for v in (51.0, 70, 90, 130)]
        assert (np.diff(prices, axis=0) >= -1e-12).all()


def test_exposure_is_not_an_input(france):
    model = models.Tariff("boosting", FRANCE).fit(france)
    np.testing.assert_array_equal(
        model.premium(france), model.premium(france.assign(**{YEARS: 0.5, CLAIMS: 9}))
    )


def test_every_number_of_the_readme_is_measured(france, belgium, monkeypatch, tmp_path):
    """From the training to measured.json, on invented policies."""
    monkeypatch.setattr(data, "load", {"france": france, "belgium": belgium}.get)
    monkeypatch.setattr(run, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(run, "openml", lambda: france.set_index("policy")[CLAIMS] + 1)
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    monkeypatch.setattr(measure, "DRAWS", 10)
    monkeypatch.setattr(sys, "argv", ["run"])
    run.main()
    measure.main()
    found = json.loads((tmp_path / "measured.json").read_text())
    gap = found["ladder"]["france"]["boosting"]["number"]
    glm = found["ladder"]["france"]["glm"]["number"]["deviance"]
    assert gap["against the GLM"]["difference"] == pytest.approx(gap["deviance"] - glm, abs=2e-5)
    assert found["controls"]["france"]["openml, claims expected over seen"] > 1.5
    assert found["controls"]["france"]["exposure ignored, claims expected over seen"] < 0.8
    assert found["controls"]["france"]["amount as an input, against LightGBM"]["high"] < 0
    fair = found["fairness"]["belgium"]
    assert fair["other columns give it away, AUC"]["trees"] > 0.8  # men drive stronger cars here
    door = fair["glm"]["back door"]["mean effect"]
    assert door["male"] > 0 > door["female"]
    # Learned on 1,200 tune policies, so the means of the test policies are close, not equal.
    closed, open_ = (fair["glm"][k]["gap"] for k in ("same mean for both", "without the feature"))
    assert abs(closed) < abs(open_) / 2


def test_belgium_takes_sex_only_when_asked(belgium):
    assert "sex" not in BELGIUM.inputs
    knows = models.Tariff("glm", BELGIUM.knowing("sex")).fit(belgium)
    a, b = (knows.premium(belgium.head(50).assign(sex=s)) for s in ("male", "female"))
    assert (a > b).all()
