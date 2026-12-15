"""Task 3: Forecast weekly orders, compare against baseline, and explain order drivers."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

FORMULA = "orders ~ week_no + festival + ad_spend_k + discount_pct"
NO_FESTIVAL = "orders ~ week_no + ad_spend_k + discount_pct"


def load_weekly(path="data/weekly_orders.csv"):
    """Load weekly orders CSV with parsed week_start dates and a 1-based week_no trend."""
    df = pd.read_csv(path, parse_dates=["week_start"])
    df["week_no"] = np.arange(1, len(df) + 1)
    return df


def time_split(df, test_weeks=16):
    """Split time-ordered weekly data into train and the final test_weeks without shuffling."""
    if not (0 < test_weeks < len(df)):
        raise ValueError("test_weeks must be between 1 and len(df) - 1")
    train = df.iloc[:-test_weeks].copy()
    test = df.iloc[-test_weeks:].copy()
    return train, test


def fit_model(train, formula=FORMULA):
    """Fit an OLS regression model on training weeks using the given formula."""
    return smf.ols(formula, data=train).fit()


def coef_table(results):
    """Return coefficient estimates, 95% confidence intervals, and p-values rounded to 3 decimals."""
    ci = results.conf_int()
    return pd.DataFrame(
        {
            "coef": results.params,
            "ci_low": ci[0],
            "ci_high": ci[1],
            "p_value": results.pvalues,
        }
    ).round(3)


def baseline_forecast(train, test):
    """Predict the mean of the last 8 training weeks for every test week."""
    mean_last_8 = float(train["orders"].iloc[-8:].mean())
    return pd.Series(mean_last_8, index=test.index, dtype=float)


def mae(actual, predicted):
    """Return Mean Absolute Error rounded to 1 decimal."""
    act = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if len(act) == 0 or len(act) != len(pred):
        raise ValueError("actual and predicted must be non-empty and equal length")
    return round(float(np.mean(np.abs(act - pred))), 1)


def mape(actual, predicted):
    """Return Mean Absolute Percentage Error (%) rounded to 1 decimal."""
    act = np.asarray(actual, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if len(act) == 0 or len(act) != len(pred):
        raise ValueError("actual and predicted must be non-empty and equal length")
    nonzero = act != 0
    if not np.any(nonzero):
        raise ValueError("actual cannot be all zeros for MAPE")
    return round(float(np.mean(np.abs((act[nonzero] - pred[nonzero]) / act[nonzero])) * 100), 1)


# AI-assisted (Gemini), checked by me
def what_if(results, week_no, festival, ad_spend_k, discount_pct):
    """Forecast one week and return (mean, obs_ci_lower, obs_ci_upper) rounded to whole numbers."""
    row = pd.DataFrame(
        [
            {
                "week_no": week_no,
                "festival": festival,
                "ad_spend_k": ad_spend_k,
                "discount_pct": discount_pct,
            }
        ]
    )
    frame = results.get_prediction(row).summary_frame(alpha=0.05)
    return (
        int(round(float(frame["mean"].iloc[0]))),
        int(round(float(frame["obs_ci_lower"].iloc[0]))),
        int(round(float(frame["obs_ci_upper"].iloc[0]))),
    )


def _save_forecast_chart(df, test, model_pred, base_pred, out_path):
    """Save chart of actual weekly orders, test-period model forecast, and 8-week baseline."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(df["week_start"], df["orders"], label="Actual orders", color="#2d3748", linewidth=1.6)
    ax.plot(
        test["week_start"],
        model_pred,
        label="OLS forecast (test weeks)",
        color="#2b6cb0",
        linestyle="--",
        marker="o",
        markersize=4,
        linewidth=2,
    )
    ax.plot(
        test["week_start"],
        base_pred,
        label="8-week mean baseline",
        color="#c53030",
        linestyle=":",
        linewidth=2,
    )
    ax.axvline(test["week_start"].iloc[0], color="#718096", linestyle="-.", alpha=0.7, label="Train/Test split")
    ax.set_title("Nesavu Handlooms - Weekly Orders Forecast vs Baseline")
    ax.set_xlabel("Week Start")
    ax.set_ylabel("Weekly Orders")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Run Task 3 forecasting pipeline, print summary, and export out/forecast.png."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/weekly_orders.csv"

    df = load_weekly(path)
    train, test = time_split(df, test_weeks=16)

    model = fit_model(train, formula=FORMULA)
    no_fest_model = fit_model(train, formula=NO_FESTIVAL)
    table = coef_table(model)

    model_pred = model.predict(test)
    base_pred = baseline_forecast(train, test)

    model_mae = mae(test["orders"], model_pred)
    model_mape = mape(test["orders"], model_pred)
    base_mae = mae(test["orders"], base_pred)
    base_mape = mape(test["orders"], base_pred)

    full_model = fit_model(df, formula=FORMULA)
    pongal_forecast = what_if(full_model, week_no=107, festival=1, ad_spend_k=25, discount_pct=15)

    first_test_date = test["week_start"].iloc[0].strftime("%Y-%m-%d")
    print(f"Train weeks: {len(train)}, Test weeks: {len(test)} (first test week: {first_test_date})")
    print(f"R-squared (train): {model.rsquared:.3f}")
    print("Coefficient table:")
    print(table.to_string())
    print(f"Test MAE: model {model_mae:.1f}, baseline {base_mae:.1f}")
    print(f"Test MAPE: model {model_mape:.1f}%, baseline {base_mape:.1f}%")
    print(f"ad_spend_k coef without festival: {no_fest_model.params['ad_spend_k']:.3f}")
    print(
        f"Pongal 2026 forecast (week 107, festival=1, ad_spend_k=25, discount_pct=15): "
        f"{pongal_forecast[0]} (95% PI: {pongal_forecast[1]} to {pongal_forecast[2]})"
    )

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_forecast_chart(df, test, model_pred, base_pred, out_dir / "forecast.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
