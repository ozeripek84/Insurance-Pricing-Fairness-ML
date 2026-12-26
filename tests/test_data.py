import numpy as np
import pandas as pd
import pytest

from fair_pricing import data
from fair_pricing.data import ALL, CLAIMS, KEY, LOSS, PAID, YEARS


@pytest.fixture
def raw():
    policies = pd.DataFrame({
        "IDpol": pd.Categorical(["1", "2", "1e+05", "4"]), "ClaimNb": [0.0, 1, 6, 1],
        "Exposure": [0.5, 2.0, 0.3, 1.0], "VehPower": [5, 5, 5, 7], "VehAge": [3, 4, 0, 1],
        "DrivAge": [40, 41, 40, 30], "BonusMalus": [50, 50, 60, 50],
        "VehBrand": ["B1"] * 4, "VehGas": ["Diesel"] * 4, "Area": ["A"] * 4,
        "Density": [100] * 4, "Region": ["Centre"] * 4,
    })  # fmt: skip
    claims = pd.DataFrame({
        "IDpol": pd.Categorical(["2", "1e+05", "1e+05", "4"]),
        "ClaimAmount": [500.0, 100.0, 200.0, 1_000_000.0],
    })  # fmt: skip
    return data.france(policies, claims)


def test_two_pieces_of_a_contract_have_one_key(raw):
    """A year later the driver and the car are both one year older."""
    assert raw[KEY][0] == raw[KEY][1]
    assert raw[KEY].nunique() == 3


def test_what_is_capped(raw):
    assert raw[YEARS].tolist() == [0.5, 1.0, 0.3, 1.0]
    assert raw[CLAIMS].tolist() == [0, 1, 4, 1] and raw[PAID].tolist() == [0, 1, 6, 1]
    assert raw[LOSS].tolist() == [0, 500, 300, data.LARGE]
    assert raw[ALL].tolist() == [0, 500, 300, 1_000_000]


def test_belgium_reads_the_average_of_several_claims():
    row = {"id": 7, "expo": 1.0, "nclaims": 2, "average": 300.0, "ageph": 40, "bm": 0, "power": 50}
    row |= {"agec": 3, "long": 4.0, "lat": 50.5, "coverage": "TPL", "fuel": "diesel", "sex": "male"}
    row |= {"use": "private", "fleet": "0", "postcode": 9000}
    table = data.belgium(pd.DataFrame([row]))
    assert table[LOSS][0] == 600 and table["zone"][0] == "9"


def test_a_driver_is_on_one_side_only(france):
    parts = pd.Series(data.part(france), index=france[KEY])
    assert parts.groupby(level=0).nunique().max() == 1
    share = parts.groupby(level=0).first().value_counts(normalize=True)
    assert abs(share["train"] - 0.6) < 0.05 and abs(share["test"] - 0.2) < 0.05
    again = data.part(france.iloc[::-1])[::-1]
    np.testing.assert_array_equal(again, parts.to_numpy())  # the order of the rows does not matter
