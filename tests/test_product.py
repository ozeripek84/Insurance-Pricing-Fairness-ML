"""The shipped tariffs: what they refuse, what they say, and when the alarm rings."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fair_pricing import cli, data, models, product, service
from fair_pricing.data import LOSS, YEARS

SMALL = {"n_estimators": 30, "min_child_samples": 50}


@pytest.fixture(scope="module")
def folder(france, belgium, tmp_path_factory):
    known = lambda n: {"alpha": 1e-4} if n.startswith("glm,") else SMALL  # noqa: E731
    with pytest.MonkeyPatch.context() as m:
        m.setattr(models, "tuned", known)
        folder = tmp_path_factory.mktemp("tariffs")
        for country, table in (("france", france), ("belgium", belgium)):
            product.save(product.train(table, country), folder)
    return folder


@pytest.fixture
def client(folder):
    return TestClient(service.create(folder))


def body(table: pd.DataFrame, country: str, row: int = 0) -> dict:
    return table[product.MARKETS[country].inputs].iloc[row].to_dict()


def test_the_premiums_meet_the_claims_of_the_tune_policies(france, folder):
    ours, tune = product.load("france", folder), data.take(france, "tune")
    for price in (ours.glm(tune), ours.boosting(tune)):
        assert (price * tune[YEARS]).sum() == pytest.approx(tune[LOSS].sum())


def test_the_reasons_multiply_to_the_price(france, folder):
    """Two policies: the ratio of their prices is the ratio of the products of their reasons."""
    ours = product.load("france", folder)
    one, two = france.iloc[[0]], france.iloc[[1]]
    for name in ("glm", "boosting"):
        price = getattr(ours, name)
        a, b = (np.prod([r[name] for r in ours.reasons(x).values()]) for x in (one, two))
        assert a / b == pytest.approx(price(one)[0] / price(two)[0], rel=0.01)


def test_a_check_sees_another_book(france, folder):
    ours = product.load("france", folder)
    calm = product.check(ours, france)
    assert calm["columns that moved"] == {} and calm["result"]["glm"]["gini"] > 0.1
    old = product.check(ours, france.assign(DrivAge=france["DrivAge"] / 3 + 60, Region="Paris"))
    assert set(old["columns that moved"]) == {"DrivAge", "Region"}
    assert product.check(ours, france.drop(columns=LOSS))["result"] is None


@pytest.mark.parametrize("country", ["france", "belgium"])
def test_the_service_gives_the_price(country, request, folder, client):
    table = request.getfixturevalue(country)
    r = client.post(f"/{country}/price", json=body(table, country))
    assert r.status_code == 200, r.text
    ours = product.load(country, folder)
    assert r.json()["glm"] == pytest.approx(ours.glm(table.head(1))[0], abs=0.01)
    assert r.json()["boosting"] == pytest.approx(ours.boosting(table.head(1))[0], abs=0.01)
    assert "Not insurance advice" in r.json()["note"]


@pytest.mark.parametrize(
    "change", [{"DrivAge": 12}, {"VehBrand": "B99"}, {"VehGas": "Steam"}, {"claims": 2}]
)
def test_the_service_refuses_what_cannot_be(france, client, change):
    assert client.post("/france/price", json=body(france, "france") | change).status_code == 422


def test_the_service_never_takes_the_sex_of_the_driver(belgium, client):
    r = client.post("/belgium/price", json=body(belgium, "belgium") | {"sex": "male"})
    assert r.status_code == 422


def test_the_service_warns_outside_the_training_range(france, client):
    ask = body(france, "france")
    assert client.post("/france/price", json=ask).json()["outside_training_range"] == []
    r = client.post("/france/price", json=ask | {"VehAge": 90})
    assert r.json()["outside_training_range"] == ["VehAge"]


def test_the_commands(france, belgium, folder, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "load", {"france": france, "belgium": belgium}.get)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["pricing", *map(str, argv), "--model", str(folder)])
        cli.main()
        return capsys.readouterr().out

    found = json.loads(run("check", "--country", "belgium"))
    assert found["policies"] == len(data.take(belgium, "test"))
    file = tmp_path / "policies.csv"
    france.head(5).to_csv(file, index=False)
    assert run("price", file).splitlines()[0] == "policy,glm,boosting"
    assert "Gini" in run("gate", "--gini", 0.05, "--off", 0.5)
    with pytest.raises(SystemExit, match="worse"):
        run("gate", "--gini", 0.99)
    france.head(5).drop(columns="Region").to_csv(file, index=False)
    with pytest.raises(SystemExit, match="no column Region"):
        run("price", file)


def test_no_policy_is_in_the_files(folder):
    about = json.loads((folder / "france" / "about.json").read_text())
    assert set(about) == {
        "country", "policies", "levels", "glm", "trees factor", "limits", "watch"
    }  # fmt: skip
