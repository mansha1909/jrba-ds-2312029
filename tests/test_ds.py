import pandas as pd
import pytest

import abtest
import analysis
import forecast
import stats_utils


@pytest.fixture(scope="module")
def orders():
    return analysis.clean_orders(analysis.load_raw("data/orders.csv"))


def test_clean_orders_row_count(orders):
    assert len(orders) == 1196


def test_pct_change_uses_old_value():
    assert stats_utils.pct_change(200, 250) == 25.0


def test_sample_size_per_group():
    assert abtest.sample_size_per_group(0.04, 0.008) == 10317


def test_forecast_split():
    train, test = forecast.time_split(forecast.load_weekly())
    assert (len(train), len(test)) == (88, 16)


# ---- my own tests below ----


def test_pct_change_negative_direction():
    assert stats_utils.pct_change(250, 200) == -20.0


def test_sample_std_divides_by_n_minus_1():
    assert stats_utils.sample_std([2, 4, 4, 4, 5, 5, 7, 9]) == 2.138


def test_proportion_ci_uses_sqrt_n():
    assert stats_utils.proportion_ci(48, 1200) == (0.0289, 0.0511)


def test_two_sided_p_positive_negative_and_zero():
    assert stats_utils.two_sided_p(1.96) == 0.05
    assert stats_utils.two_sided_p(-2.896) == 0.0038
    assert stats_utils.two_sided_p(0) == 1.0


def test_bonferroni_multiplies_and_caps():
    assert stats_utils.bonferroni([0.0001, 0.1343, 0.0384]) == [0.0003, 0.4029, 0.1152]
    assert stats_utils.bonferroni([0.02, 0.5]) == [0.04, 1.0]


def test_mape_skips_zero_actuals():
    assert stats_utils.mape([100, 0, 200], [90, 5, 230]) == 12.5
