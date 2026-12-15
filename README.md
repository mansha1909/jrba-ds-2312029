# JRBA Section 2 – Data Scientist (`jrba-ds-2312029`)

Practical assessment project for **Nesavu Handlooms** (Erode), covering order data wrangling & SQL analysis, checkout A/B test evaluation, weekly order forecasting, and statistical helper debugging & automated testing.

## Setup & How to Run

Run all commands from the top-level repository folder (`jrba-ds-2312029/`):

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

| Command | Task | Description |
|---|---|---|
| `python analysis.py` | Task 1 | Clean `data/orders.csv`, compute KPIs & courier late-rate table, run `queries.sql` in SQLite, and export `out/orders_clean.csv` plus charts. |
| `python abtest.py` | Task 2 | Run sample size, SRM, conversion z-test, Welch revenue t-test, and Bonferroni-adjusted segment analysis on `data/experiment.csv`. |
| `python forecast.py` | Task 3 | Split `data/weekly_orders.csv`, fit OLS trend/festival/ad/discount models, compare against an 8-week baseline, forecast Pongal week 2026, and export `out/forecast.png`. |

Run the automated test suite with:

```powershell
python -m pytest -v
```

## Project Structure

```text
jrba-ds-2312029/
├── .github/
│   └── workflows/
│       └── tests.yml        # GitHub Actions CI workflow (pytest)
├── data/
│   ├── orders.csv           # Task 1 raw order dataset (1,212 rows)
│   ├── experiment.csv       # Task 2 A/B test visitor dataset (24,000 rows)
│   └── weekly_orders.csv    # Task 3 weekly orders dataset (104 rows)
├── tests/
│   └── test_ds.py           # Automated pytest suite across all 4 modules
├── .gitignore
├── AB_TEST_MEMO.md          # Task 2 one-page decision memo for Mr. Senthil Kumar
├── BUGS.md                  # Task 4 log of the 6 bugs fixed in stats_utils.py
├── README.md
├── abtest.py                # Task 2 checkout A/B test analysis
├── analysis.py              # Task 1 data cleaning, KPIs, SQL runner, and charts
├── forecast.py              # Task 3 weekly orders forecasting
├── queries.sql              # Task 1 SQLite queries (4 named queries)
├── requirements.txt         # Permitted Python dependencies
└── stats_utils.py           # Task 4 statistics helper module
```
