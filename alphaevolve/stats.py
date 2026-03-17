"""Statistical tests for backtest evaluation.

Pure Python -- no numpy/scipy dependencies.

- t-test for mean return != 0
- Bootstrap confidence interval for expectancy
- Permutation test for edge significance
- Sharpe ratio and drawdown calculations
"""

import math
import random
from typing import Tuple

BOOTSTRAP_N = 5000
RANDOM_SEED = 42


def ttest_expectancy(values: list) -> Tuple[float, float]:
    """One-sample t-test: H0: mean = 0.

    Uses Student's t-distribution (not normal approximation)
    for correct p-values on small samples.
    Returns (t_statistic, p_value).
    """
    n = len(values)
    if n < 2:
        return 0.0, 1.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    if variance == 0:
        return 0.0, 1.0
    se = math.sqrt(variance / n)
    t_stat = mean / se
    df = n - 1
    p = 2.0 * _student_t_sf(abs(t_stat), df)
    return t_stat, p


def _student_t_sf(t: float, df: int) -> float:
    """Survival function of Student's t-distribution.

    Uses regularized incomplete beta function.
    P(T > t) = 0.5 * I_{x}(df/2, 1/2) where x = df / (df + t^2)
    """
    if df <= 0:
        return 0.5
    x = df / (df + t * t)
    return 0.5 * _betai(df / 2.0, 0.5, x)


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b).

    Based on Numerical Recipes betacf continued fraction.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # Use symmetry for better convergence
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betai(b, a, 1.0 - x)

    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - ln_beta) / a

    # Evaluate continued fraction with modified Lentz method
    cf = _betacf(a, b, x)
    return front * cf


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function (Numerical Recipes)."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < eps:
            break

    return h


def bootstrap_ci(values: list, confidence: float = 0.95,
                 n_resamples: int = BOOTSTRAP_N) -> Tuple[float, float, float]:
    """Bootstrap confidence interval for the mean.

    Returns (mean, lower, upper).
    """
    rng = random.Random(RANDOM_SEED)
    n = len(values)
    if n < 2:
        m = values[0] if values else 0.0
        return m, m, m

    means = []
    for _ in range(n_resamples):
        sample = [rng.choice(values) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    alpha = 1.0 - confidence
    lo_idx = int(alpha / 2 * n_resamples)
    hi_idx = int((1.0 - alpha / 2) * n_resamples) - 1
    actual_mean = sum(values) / n
    return actual_mean, means[lo_idx], means[hi_idx]


def permutation_test(returns: list, n_permutations: int = 10000) -> float:
    """Two-sided permutation test: randomly flip signs of returns.

    p-value = fraction of permutations with |mean| >= |observed mean|.
    Two-sided so it works correctly for both LONG (positive mean)
    and SHORT (negative mean) strategies.
    """
    rng = random.Random(RANDOM_SEED)
    n = len(returns)
    if n < 2:
        return 1.0

    observed_mean = abs(sum(returns) / n)
    count_ge = 0
    for _ in range(n_permutations):
        perm_mean = abs(sum(r * rng.choice([-1, 1]) for r in returns) / n)
        if perm_mean >= observed_mean:
            count_ge += 1

    return count_ge / n_permutations


def calculate_sharpe(pnls: list, trades_per_year: float = 180) -> float:
    """Annualized Sharpe ratio from per-trade returns."""
    n = len(pnls)
    if n < 2:
        return 0.0
    mean = sum(pnls) / n
    variance = sum((x - mean) ** 2 for x in pnls) / (n - 1)
    if variance == 0:
        return 0.0
    return (mean / math.sqrt(variance)) * math.sqrt(trades_per_year)


def calculate_trade_max_dd(pnls: list) -> float:
    """MaxDD from sequential trade PnLs. Each trade = 100% allocation.

    Builds equity curve: equity *= (1 + pnl/100) for each trade.
    Returns max peak-to-trough drawdown as negative percentage.
    Pure statistical metric independent of position sizing.
    """
    if not pnls:
        return 0.0
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    for pnl in pnls:
        equity *= (1 + pnl / 100.0)
        if equity > peak:
            peak = equity
        dd = (equity / peak - 1) * 100.0
        if dd < max_dd:
            max_dd = dd
    return max_dd
