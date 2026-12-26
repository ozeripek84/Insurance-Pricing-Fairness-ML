"""Invented policies with the columns of the real files, so that no test needs a download."""

import sys

import numpy as np
import pandas as pd
import pytest

from fair_pricing import data
from fair_pricing.data import ALL, CLAIMS, KEY, LOSS, PAID, POLICY, YEARS

sys.path.insert(0, str(data.ROOT / "evals"))


def invent(country: str, n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Young drivers and a bad history have more claims; men drive stronger cars."""
    r = np.random.default_rng(seed)
    age, power = r.integers(18, 90, n).astype(float), r.integers(4, 15, n).astype(float)
    if country == "france":
        table = pd.DataFrame({
            "VehPower": power, "VehAge": r.integers(0, 20, n) * 1.0, "DrivAge": age,
            "BonusMalus": r.integers(50, 140, n) * 1.0, "Density": r.integers(1, 27000, n) * 1.0,
            "VehBrand": r.choice(["B1", "B2", "B12"], n),
            "VehGas": r.choice(["Diesel", "Regular"], n),
            "Region": r.choice(["Alsace", "Centre", "Corse"], n),
        })  # fmt: skip
        history = (table["BonusMalus"] - 50) / 90
    else:
        sex = r.choice(["female", "male"], n)
        table = pd.DataFrame({
            "ageph": age, "bm": r.integers(0, 23, n) * 1.0,
            "power": 8 * power + 30 * (sex == "male"), "agec": r.integers(0, 20, n) * 1.0,
            "long": r.uniform(2.6, 6.3, n), "lat": r.uniform(49.6, 51.4, n),
            "coverage": r.choice(["TPL", "TPL+"], n), "fuel": r.choice(["diesel", "gasoline"], n),
            "use": r.choice(["private", "work"], n), "fleet": r.choice(["0", "1"], n),
            "zone": r.choice(list("123456789"), n), "sex": sex,
        })  # fmt: skip
        history = table["bm"] / 22 + 0.5 * (sex == "male")
    years = r.uniform(0.05, 1, n)
    count = np.minimum(r.poisson(years * 0.3 * np.exp(history + (age < 26))), 4)
    loss = np.where(count > 0, count * r.gamma(2, 700, n), 0.0)
    return table.assign(**{
        POLICY: np.arange(n), KEY: [f"{country}{i // 3}" for i in range(n)], YEARS: years,
        CLAIMS: count, PAID: count, LOSS: loss, ALL: loss,
    })  # fmt: skip


@pytest.fixture(scope="session")
def france():
    return invent("france")


@pytest.fixture(scope="session")
def belgium():
    return invent("belgium", seed=1)
