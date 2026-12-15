"""Task 1: Clean order data, compute KPIs and courier late rates, run SQL queries, and export charts."""

from pathlib import Path
import sqlite3
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path="data/orders.csv"):
    """Load the raw orders CSV with every column read as text."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _parse_mixed_dates(series):
    """Parse dates in YYYY-MM-DD or DD-MM-YYYY format into pandas datetimes."""
    iso_dates = pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
    dmy_dates = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")
    parsed = iso_dates.fillna(dmy_dates)
    if parsed.isna().any():
        bad = series[parsed.isna()].tolist()
        raise ValueError(f"Unrecognized order_date format: {bad[:5]}")
    return parsed


# AI-assisted (Gemini), checked by me
def clean_orders(raw):
    """Return a cleaned copy of the raw orders DataFrame by applying rules R1–R8 in order."""
    orig_cols = list(raw.columns)
    df = raw.copy()

    # R1: Remove leading/trailing whitespace from every value.
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    # R2: Standardize category to Title case and payment to UPPER case.
    df["category"] = df["category"].str.title()
    df["payment"] = df["payment"].str.upper()

    # R3: Convert unit_price (e.g. "Rs 1,250") into an integer.
    df["unit_price"] = (
        df["unit_price"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="raise").astype(int)

    # R4: Parse YYYY-MM-DD and DD-MM-YYYY dates into datetime.
    df["order_date"] = _parse_mixed_dates(df["order_date"])

    # R5: Convert delivered_late and returned ("Yes"/"No" in any case) to 1/0.
    yes_no = {"yes": 1, "no": 0}
    for col in ("delivered_late", "returned"):
        df[col] = df[col].str.lower().map(yes_no)
        if df[col].isna().any():
            raise ValueError(f"Unexpected boolean value in {col}")
        df[col] = df[col].astype(int)

    # R6: Drop duplicate order_id rows, keeping the first occurrence.
    df = df.drop_duplicates(subset=["order_id"], keep="first")

    # R7: Keep only whole-number quantities >= 1, then convert to int.
    qty = pd.to_numeric(df["quantity"], errors="coerce")
    valid_qty = qty.notna() & (qty >= 1) & (qty % 1 == 0)
    df = df.loc[valid_qty].copy()
    df["quantity"] = qty.loc[df.index].astype(int)

    # R8: Compute revenue and return original 12 columns + revenue with reset index.
    df["revenue"] = (df["quantity"] * df["unit_price"]).astype(int)
    return df[orig_cols + ["revenue"]].reset_index(drop=True)


def kpis(df):
    """Compute core order, customer, revenue, late-delivery, and return KPIs."""
    orders = int(len(df))
    customers = int(df["customer_id"].nunique())
    revenue = int(df["revenue"].sum())
    aov = round(revenue / orders, 2) if orders else 0.0
    cust_orders = df["customer_id"].value_counts()
    repeat_customer_pct = (
        round(float((cust_orders >= 2).sum()) / customers * 100, 1) if customers else 0.0
    )
    late_pct = round(float(df["delivered_late"].mean()) * 100, 1) if orders else 0.0
    return_pct = round(float(df["returned"].mean()) * 100, 1) if orders else 0.0
    return {
        "orders": orders,
        "customers": customers,
        "revenue": revenue,
        "aov": aov,
        "repeat_customer_pct": repeat_customer_pct,
        "late_pct": late_pct,
        "return_pct": return_pct,
    }


def late_rate_table(df):
    """Return late-delivery % (1 decimal) per courier across zones and overall."""
    zones = ["Tamil Nadu", "Other South", "Rest of India"]
    by_zone = df.groupby(["courier", "zone"])["delivered_late"].mean().unstack("zone") * 100
    table = by_zone.reindex(columns=zones)
    table["All"] = df.groupby("courier")["delivered_late"].mean() * 100
    table = table.sort_index().round(1)
    table.columns.name = None
    return table


def run_queries(df, sql_path="queries.sql"):
    """Load df into an in-memory SQLite table called orders and run every '-- name:' query in sql_path."""
    con = sqlite3.connect(":memory:")
    table = df.copy()
    table["order_date"] = table["order_date"].dt.strftime("%Y-%m-%d")
    table.to_sql("orders", con, index=False)
    results, name, lines = {}, None, []
    for line in open(sql_path, encoding="utf-8").read().splitlines() + ["-- name: END"]:
        if line.strip().lower().startswith("-- name:"):
            if name and "".join(lines).strip():
                results[name] = pd.read_sql_query("\n".join(lines), con)
            name, lines = line.split(":", 1)[1].strip(), []
        else:
            lines.append(line)
    con.close()
    return results


def _save_monthly_revenue_chart(monthly_df, out_path):
    """Save a bar chart of revenue by month."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(monthly_df["month"], monthly_df["revenue"], color="#2b6cb0")
    ax.set_title("Nesavu Handlooms - Monthly Revenue (2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (Rs)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_late_by_courier_chart(rate_table, out_path):
    """Save a grouped bar chart comparing courier late-delivery % by zone and overall."""
    plot_df = rate_table.T
    ax = plot_df.plot(kind="bar", figsize=(8.5, 4.8), color=["#2f855a", "#c53030"])
    ax.set_title("Late Delivery % by Zone and Courier (Simpson's Paradox)")
    ax.set_xlabel("Delivery Zone")
    ax.set_ylabel("Late Deliveries (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Courier")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=8)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv=None):
    """Run Task 1 pipeline: clean orders, print KPIs, run SQL queries, and write outputs."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/orders.csv"

    raw = load_raw(path)
    clean = clean_orders(raw)
    stats = kpis(clean)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {stats['orders']}")
    print(f"Revenue: Rs {stats['revenue']}")
    print(f"Average order value: Rs {stats['aov']:.2f}")
    print(f"Repeat customers: {stats['repeat_customer_pct']:.1f}%")
    print(f"Late deliveries: {stats['late_pct']:.1f}%")

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "orders_clean.csv", index=False, date_format="%Y-%m-%d")

    sql_path = Path(__file__).resolve().parent / "queries.sql"
    query_results = run_queries(clean, str(sql_path))
    _save_monthly_revenue_chart(query_results["monthly_summary"], out_dir / "monthly_revenue.png")
    _save_late_by_courier_chart(late_rate_table(clean), out_dir / "late_by_courier.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
