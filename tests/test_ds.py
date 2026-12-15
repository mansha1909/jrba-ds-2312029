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


# AI-assisted (Gemini), checked by me
def test_clean_orders_rules_and_input_unchanged(tmp_path):
    csv_file = tmp_path / "mini_orders.csv"
    csv_file.write_text(
        "\n".join(
            [
                "order_id,order_date,customer_id,state,zone,category,quantity,unit_price,payment,courier,delivered_late,returned",
                ' NH25001 , 07-04-2025 , C1001 , Tamil Nadu , Tamil Nadu ," saree ", 2 ," Rs 1,250 ", card , SwiftShip , yEs , NO ',
                "NH25001,2025-04-08,C1001,Tamil Nadu,Tamil Nadu,Saree,1,1000,COD,SwiftShip,No,No",
                "NH25002,2025-04-09,C1002,Kerala,Other South,dhoti,0,500,upi,Vel Couriers,No,No",
                "NH25003,2025-04-10,C1003,Delhi,Rest of India,towel,-2,300,cod,Vel Couriers,No,Yes",
            ]
        ),
        encoding="utf-8",
    )
    raw = analysis.load_raw(str(csv_file))
    raw_snapshot = raw.copy()
    cleaned = analysis.clean_orders(raw)

    assert raw.equals(raw_snapshot)
    assert len(cleaned) == 1
    assert list(cleaned.columns) == list(raw.columns) + ["revenue"]
    assert cleaned.loc[0, "order_date"] == pd.Timestamp("2025-04-07")
    assert cleaned.loc[0, "category"] == "Saree"
    assert cleaned.loc[0, "payment"] == "CARD"
    assert cleaned.loc[0, "unit_price"] == 1250
    assert cleaned.loc[0, "delivered_late"] == 1
    assert cleaned.loc[0, "returned"] == 0
    assert cleaned.loc[0, "revenue"] == 2500


def test_kpis_and_late_rate_table(orders):
    k = analysis.kpis(orders)
    assert k == {
        "orders": 1196,
        "customers": 329,
        "revenue": 2926610,
        "aov": 2447.0,
        "repeat_customer_pct": 65.3,
        "late_pct": 13.0,
        "return_pct": 5.9,
    }
    rates = analysis.late_rate_table(orders)
    assert list(rates.index) == ["SwiftShip", "Vel Couriers"]
    assert list(rates.columns) == ["Tamil Nadu", "Other South", "Rest of India", "All"]
    assert rates.loc["SwiftShip"].to_dict() == {
        "Tamil Nadu": 4.6,
        "Other South": 10.3,
        "Rest of India": 23.0,
        "All": 15.9,
    }
    assert rates.loc["Vel Couriers"].to_dict() == {
        "Tamil Nadu": 7.0,
        "Other South": 15.0,
        "Rest of India": 33.3,
        "All": 10.8,
    }


def test_run_queries_outputs(orders):
    res = analysis.run_queries(orders)
    assert set(res.keys()) == {
        "revenue_by_category",
        "top_customers",
        "monthly_summary",
        "late_by_courier_zone",
    }
    assert res["revenue_by_category"].iloc[0].to_dict() == {
        "category": "Saree",
        "orders": 558,
        "revenue": 2225800,
    }
    assert len(res["top_customers"]) == 5
    assert res["top_customers"].iloc[0]["customer_id"] == "C1469"
    assert len(res["monthly_summary"]) == 12
    assert len(res["late_by_courier_zone"]) == 6


def test_analysis_main_writes_outputs_and_prints_kpis(tmp_path, monkeypatch, capsys):
    src = pd.read_csv("data/orders.csv", dtype=str, keep_default_na=False)
    csv_copy = tmp_path / "orders.csv"
    src.to_csv(csv_copy, index=False)

    monkeypatch.chdir(tmp_path)
    rc = analysis.main([str(csv_copy)])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Raw rows: 1212" in out
    assert "Clean rows: 1196" in out
    assert "Revenue: Rs 2926610" in out
    assert (tmp_path / "out" / "orders_clean.csv").exists()
    assert (tmp_path / "out" / "monthly_revenue.png").exists()
    assert (tmp_path / "out" / "late_by_courier.png").exists()


def test_abtest_sample_size_and_srm():
    assert abtest.sample_size_per_group(0.04, 0.004) == 39475
    assert abtest.sample_size_per_group(0.10, 0.02) == 3841
    assert abtest.srm_check(5000, 5300) == 0.0031
    assert abtest.srm_check(12018, 11982) == 0.8162


def test_abtest_proportion_test_symmetry():
    pos = abtest.proportion_test(200, 5000, 250, 5000)
    neg = abtest.proportion_test(250, 5000, 200, 5000)
    assert pos == {
        "rate_a": 0.04,
        "rate_b": 0.05,
        "diff": 0.01,
        "z": 2.412,
        "p_value": 0.0159,
        "ci_low": 0.0019,
        "ci_high": 0.0181,
    }
    assert neg["diff"] == -0.01
    assert neg["z"] == -2.412
    assert neg["p_value"] == 0.0159


def test_abtest_experiment_revenue_and_segments(capsys):
    df = abtest.load_experiment("data/experiment.csv")
    rev = abtest.revenue_test(df)
    assert rev["mean_a"] == 78.45
    assert rev["mean_b"] == 81.56
    assert abs(rev["p_value"] - 0.5886) <= 0.0002

    seg = abtest.segment_report(df, by="device")
    assert list(seg.index) == ["Android", "Desktop", "iOS"]
    assert seg.loc["iOS", "p_bonferroni"] == 0.1152

    rc = abtest.main(["data/experiment.csv"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Users: A 12018, B 11982 (SRM p-value 0.8162)" in out


def test_abtest_invalid_inputs_raise():
    with pytest.raises(ValueError):
        abtest.sample_size_per_group(0.04, 0)
    with pytest.raises(ValueError):
        abtest.proportion_test(10, 0, 5, 10)


def test_forecast_model_beats_baseline():
    df = forecast.load_weekly("data/weekly_orders.csv")
    train, test = forecast.time_split(df, test_weeks=16)
    model = forecast.fit_model(train, formula=forecast.FORMULA)
    no_fest = forecast.fit_model(train, formula=forecast.NO_FESTIVAL)
    coefs = forecast.coef_table(model)

    assert round(model.rsquared, 3) == 0.965
    assert list(coefs.index) == ["Intercept", "week_no", "festival", "ad_spend_k", "discount_pct"]
    assert round(no_fest.params["ad_spend_k"], 3) == 13.084

    model_pred = model.predict(test)
    base_pred = forecast.baseline_forecast(train, test)
    assert forecast.mae(test["orders"], model_pred) == 11.2
    assert forecast.mae(test["orders"], base_pred) == 94.1
    assert forecast.mape(test["orders"], model_pred) == 2.6
    assert forecast.mape(test["orders"], base_pred) == 19.6


def test_forecast_what_if_metrics_and_invalid_split():
    df = forecast.load_weekly("data/weekly_orders.csv")
    full_model = forecast.fit_model(df, formula=forecast.FORMULA)
    assert forecast.what_if(full_model, 107, 1, 25, 15) == (721, 680, 761)
    assert forecast.mae([10, 20], [12, 17]) == 2.5
    assert forecast.mape([100, 200], [110, 180]) == 10.0
    with pytest.raises(ValueError):
        forecast.time_split(df, test_weeks=0)
