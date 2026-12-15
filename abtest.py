"""Task 2: Analyse the Nesavu Handlooms checkout A/B test."""

import math
from statistics import NormalDist
import sys

import pandas as pd
from scipy import stats


def load_experiment(path="data/experiment.csv"):
    """Load the A/B test visitor dataset."""
    return pd.read_csv(path)


def sample_size_per_group(p_base, mde, alpha=0.05, power=0.80):
    """Calculate required users per group (rounded up) for a two-proportion test."""
    if mde <= 0:
        raise ValueError("mde must be positive")
    if not (0 < p_base < 1) or not (0 < p_base + mde < 1):
        raise ValueError("p_base and p_base + mde must be strictly between 0 and 1")
    if not (0 < alpha < 1) or not (0 < power < 1):
        raise ValueError("alpha and power must be strictly between 0 and 1")

    p1 = p_base
    p2 = p_base + mde
    p_bar = (p1 + p2) / 2
    norm = NormalDist()
    z_a = norm.inv_cdf(1 - alpha / 2)
    z_b = norm.inv_cdf(power)
    n = (
        (
            z_a * math.sqrt(2 * p_bar * (1 - p_bar))
            + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        )
        / mde
    ) ** 2
    return math.ceil(n)


def srm_check(n_a, n_b):
    """Return the chi-square p-value (4 decimals) testing group counts against 50/50."""
    if n_a < 0 or n_b < 0 or (n_a + n_b) == 0:
        raise ValueError("Group sizes must be non-negative and sum to > 0")
    _, p_val = stats.chisquare([n_a, n_b])
    return round(float(p_val), 4)


# AI-assisted (Gemini), checked by me
def proportion_test(conv_a, n_a, conv_b, n_b):
    """Run a two-sided pooled z-test and unpooled 95% CI for conversion difference (B - A)."""
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Group sample sizes must be positive")
    if not (0 <= conv_a <= n_a) or not (0 <= conv_b <= n_b):
        raise ValueError("Conversions must be between 0 and group size")

    rate_a = conv_a / n_a
    rate_b = conv_b / n_b
    diff = rate_b - rate_a

    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_value = 2 * (1 - NormalDist().cdf(abs(z)))

    se_unpooled = math.sqrt(
        rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b
    )
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    return {
        "rate_a": round(float(rate_a), 4),
        "rate_b": round(float(rate_b), 4),
        "diff": round(float(diff), 4),
        "z": round(float(z), 3),
        "p_value": round(float(p_value), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
    }


def test_groups(df):
    """Compute conversion proportion test for group B vs group A."""
    grp_a = df[df["group"] == "A"]
    grp_b = df[df["group"] == "B"]
    return proportion_test(
        int(grp_a["converted"].sum()),
        len(grp_a),
        int(grp_b["converted"].sum()),
        len(grp_b),
    )


def revenue_test(df):
    """Compare revenue per user (B vs A, including zeros) with Welch's t-test."""
    a = df.loc[df["group"] == "A", "revenue"]
    b = df.loc[df["group"] == "B", "revenue"]
    t_stat, p_val = stats.ttest_ind(b, a, equal_var=False)
    return {
        "mean_a": round(float(a.mean()), 2),
        "mean_b": round(float(b.mean()), 2),
        "t": round(float(t_stat), 3),
        "p_value": round(float(p_val), 4),
    }


def segment_report(df, by="device"):
    """Return conversion and Bonferroni-corrected p-values per segment, sorted A-Z."""
    segments = sorted(df[by].unique())
    k = len(segments)
    rows = []
    for seg in segments:
        sub = df[df[by] == seg]
        grp_a = sub[sub["group"] == "A"]
        grp_b = sub[sub["group"] == "B"]
        n_a = len(grp_a)
        n_b = len(grp_b)
        conv_a = int(grp_a["converted"].sum())
        conv_b = int(grp_b["converted"].sum())
        rate_a = conv_a / n_a
        rate_b = conv_b / n_b
        res = proportion_test(conv_a, n_a, conv_b, n_b)
        rows.append(
            {
                "segment": seg,
                "users_a": n_a,
                "users_b": n_b,
                "rate_a_pct": round(rate_a * 100, 2),
                "rate_b_pct": round(rate_b * 100, 2),
                "diff_pts": round((rate_b - rate_a) * 100, 2),
                "p_value": res["p_value"],
                "p_bonferroni": round(min(1.0, res["p_value"] * k), 4),
            }
        )
    table = pd.DataFrame(rows).set_index("segment")
    table.index.name = None
    return table


def main(argv=None):
    """Run Task 2 A/B test analysis and print summary and segment table."""
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/experiment.csv"

    df = load_experiment(path)
    n_a = int((df["group"] == "A").sum())
    n_b = int((df["group"] == "B").sum())
    srm_p = srm_check(n_a, n_b)
    needed = sample_size_per_group(0.04, 0.008)

    # Use unrounded rates/diff for display formatting so percentages match 2-decimal precision
    conv_a = int(df.loc[df["group"] == "A", "converted"].sum())
    conv_b = int(df.loc[df["group"] == "B", "converted"].sum())
    rate_a = conv_a / n_a
    rate_b = conv_b / n_b
    diff = rate_b - rate_a
    se_unpooled = math.sqrt(
        rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b
    )
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    prop_res = test_groups(df)
    rev_res = revenue_test(df)
    table = segment_report(df, by="device")

    print(f"Users: A {n_a}, B {n_b} (SRM p-value {srm_p:.4f})")
    print(f"Needed per group for a 0.8-point lift from 4%: {needed}")
    print(
        f"Conversion: A {rate_a * 100:.2f}%, B {rate_b * 100:.2f}%, "
        f"lift {diff * 100:+.2f} points (95% CI {ci_low * 100:+.2f} to {ci_high * 100:+.2f})"
    )
    print(f"z = {prop_res['z']:.3f}, p-value = {prop_res['p_value']:.4f}")
    print(
        f"Revenue per user: A Rs {rev_res['mean_a']:.2f}, "
        f"B Rs {rev_res['mean_b']:.2f} (Welch p-value {rev_res['p_value']:.4f})"
    )
    print(table.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
