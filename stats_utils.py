# stats_utils.py - Nesavu Handlooms statistics helpers (written by the previous analyst)
import math
from statistics import NormalDist


def pct_change(old, new):
    """Percentage change from old to new, 1 decimal. pct_change(200, 250) -> 25.0"""
    return round((new - old) / old * 100, 1)


def sample_std(values):
    """Sample standard deviation (divide by n - 1), rounded to 3 decimals."""
    mean = sum(values) / len(values)
    return round(math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)), 3)


def proportion_ci(successes, n, z=1.96):
    """95% confidence interval (low, high) for a proportion, each rounded to 4 decimals."""
    p = successes / n
    se = math.sqrt(p * (1 - p) / n)
    return round(p - z * se, 4), round(p + z * se, 4)


def two_sided_p(z):
    """Two-sided p-value for a z-score, rounded to 4 decimals. Works for negative z too."""
    return round(2 * (1 - NormalDist().cdf(abs(z))), 4)


def bonferroni(p_values):
    """Bonferroni: multiply each p-value by the number of tests, cap at 1.0, 4 decimals."""
    k = len(p_values)
    return [round(min(1.0, p * k), 4) for p in p_values]


def mape(actual, forecast):
    """Mean absolute percentage error in %, 1 decimal. Skip weeks where actual is 0."""
    errors = [abs(a - f) / abs(a) for a, f in zip(actual, forecast) if a != 0]
    return round(sum(errors) / len(errors) * 100, 1)
