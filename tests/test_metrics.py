import numpy as np
import pytest
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance

from fair_pricing import metrics

R = np.random.default_rng(0)
YEARS = R.uniform(0.1, 1, 4000)
PRICE = R.gamma(3, 100, 4000)
LOSS = np.where(R.random(4000) < 0.2, PRICE * 5, 0) * YEARS


def test_deviances_are_those_of_scikit_learn():
    y, p = R.gamma(2, 1, 50), R.gamma(2, 1, 50)
    count = R.poisson(1, 50)
    assert metrics.gamma(y, p).mean() == pytest.approx(mean_gamma_deviance(y, p))
    assert metrics.poisson(count, p).mean() == pytest.approx(mean_poisson_deviance(count, p))
    assert metrics.tweedie(count, p).mean() == pytest.approx(
        mean_tweedie_deviance(count, p, power=1.5)
    )


def test_gini_knows_a_good_order_from_none():
    good = metrics.gini(LOSS, PRICE, YEARS)
    assert good > 0.15
    assert metrics.gini(LOSS, -PRICE, YEARS) == pytest.approx(-good, abs=1e-3)
    assert abs(metrics.gini(LOSS, R.random(4000), YEARS)) < 0.06


def test_bands_hold_the_same_number_of_years():
    years = np.bincount(metrics.bands(PRICE, YEARS), YEARS)
    assert len(years) == 10 and years.max() / years.min() < 1.02


@pytest.mark.parametrize("kind", ["factor", "isotonic"])
def test_a_correction_restores_the_balance(kind):
    wrong = PRICE * 0.6
    right = metrics.Correction(kind).fit(LOSS, wrong, YEARS).apply(wrong)
    assert metrics.balance(LOSS, wrong, YEARS)["total"] < 0.7
    assert metrics.balance(LOSS, right, YEARS)["total"] == pytest.approx(1, abs=0.01)


def test_isotonic_keeps_the_order():
    p = metrics.Correction("isotonic").fit(LOSS, PRICE, YEARS).apply(np.sort(PRICE))
    assert (np.diff(p) >= 0).all()


def test_psi():
    assert metrics.psi([10, 20, 30], [20, 40, 60]) == pytest.approx(0)
    assert metrics.psi([10, 20, 30], [30, 20, 10]) > 0.25
