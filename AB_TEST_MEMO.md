# Checkout A/B Test Decision Memo — Nesavu Handlooms

**To:** Mr. Senthil Kumar, Owner, Nesavu Handlooms  
**From:** Trainee Data Scientist  
**Subject:** August 2025 One-Page Checkout Experiment (`data/experiment.csv`)

## 1. Question
Did replacing the old multi-step checkout (Group A) with the new one-page checkout (Group B) increase visitor conversion and revenue per visitor enough to justify rolling it out across Nesavu Handlooms' online store?

## 2. Was the test fair and big enough?
Yes. Visitors were split fairly between Group A (`12018` users) and Group B (`11982` users). The Sample Ratio Mismatch check gives an SRM `p-value` of `0.8162`, well above the `0.01` warning threshold, so randomization worked properly. Before the test, achieving 80% power to detect a `0.8`-point lift from `4%` required `10317` users per group; both groups exceeded that target.

## 3. Results

| Metric | Old Checkout (A) | New Checkout (B) | Difference / Lift | Test Statistic | p-value |
|---|---:|---:|---:|---:|---:|
| Visitors | 12018 | 11982 | — | SRM chi-square | 0.8162 |
| Conversion rate | 3.88% | 4.63% | +0.75 pts (95% CI +0.24 to +1.27) | z = 2.896 | 0.0038 |
| Revenue per user | Rs 78.45 | Rs 81.56 | Not significant | Welch t-test | 0.5886 |

The new one-page checkout raised conversion by `+0.75` percentage points (`p = 0.0038`), with the entire 95% confidence interval (`+0.24` to `+1.27` points) above zero. However, revenue per user moved only from `Rs 78.45` to `Rs 81.56` (`p = 0.5886`), which is not statistically distinguishable from random noise—indicating that the additional buyers in Group B spent slightly less per order on average.

## 4. Segments

| Device | Users (A / B) | Rate A | Rate B | Diff (pts) | Raw p-value | Bonferroni p-value |
|---|---:|---:|---:|---:|---:|---:|
| Android | 7137 / 7089 | 3.43% | 4.70% | +1.26 | 0.0001 | 0.0003 |
| Desktop | 2981 / 3022 | 4.46% | 5.29% | +0.83 | 0.1343 | 0.4029 |
| iOS | 1900 / 1871 | 4.63% | 3.31% | -1.32 | 0.0384 | 0.1152 |

Android showed a strong, reliable improvement (`+1.26` points, Bonferroni `p = 0.0003`). Desktop trended positive (`+0.83` points) but was not statistically significant (`p = 0.1343`, Bonferroni `p = 0.4029`). iOS showed a raw drop (`-1.32` points, raw `p = 0.0384`), but because we checked 3 device segments simultaneously, false positives inflate; after Bonferroni correction (`p = 0.1152`), the iOS drop is not statistically reliable on its own.

## 5. Recommendation
**Roll out the new one-page checkout to Android and Desktop users immediately, and audit the iOS checkout UI before rolling it out to iOS.** Do a quick QA check on Safari/iOS (payment buttons, address autofill, and layout) to rule out a mobile-browser bug. Next, measure **average order value (AOV)**, **cart/payment drop-off by step**, and **net profit after returns and courier costs** so we confirm whether higher conversion translates into higher total profit.

## 6. Limits
- **Short-term & non-festival window:** The 4-week August test may not reflect peak festival behavior (such as Deepavali or Pongal) or repeat purchases beyond August.
- **Smaller segment samples:** iOS (`1900` vs `1871`) and Desktop (`2981` vs `3022`) had fewer users than the `10317`-per-group power requirement, so moderate differences there remain uncertain.
- **No profit/return data:** `experiment.csv` tracks gross order revenue, not product margins, payment fees, or returns.
