# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 SLING AI Inc.
"""Statistics of Section 7.6: quantile bounds, binomial bounds and the paired bootstrap.

* :func:`quantile_ucb` - distribution-free one-sided upper confidence bound of a
  quantile from order statistics (H1: the 99th percentile of ``T_dec`` and of
  ``t_Pi^B``). The bound is the ``k``-th order statistic with ``k`` the smallest
  index such that ``P(Bin(n, q) <= k - 1) >= level``; it exists only if
  ``1 - q^n >= level`` (``n >= 299`` for the 99th percentile at 95%).
* :func:`clopper_pearson_upper` - one-sided upper bound of a binomial
  proportion (H2: per-episode collision probability).
* :func:`wilson_interval` - two-sided Wilson score interval of a proportion.
* :func:`paired_bootstrap_reduction` - paired bootstrap of the relative
  reduction ``1 - mean(a) / mean(b)`` over matched episodes (H3: makespan of V1
  against R0).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["quantile", "quantile_ucb", "summary_quantiles", "clopper_pearson_upper", "wilson_interval",
           "paired_bootstrap_reduction"]


def quantile(x: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (``nan`` for an empty sample)."""
    a = np.asarray(x, dtype=np.float64)
    return float(np.quantile(a, q)) if a.size else math.nan


def _binom_cdf(k: int, n: int, p: float) -> float:
    """``P(Bin(n, p) <= k)``, summed in log space (exact for the sample sizes used here)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    lg = math.lgamma(n + 1)
    terms = [lg - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def quantile_ucb(x: Sequence[float], q: float = 0.99, level: float = 0.95) -> float:
    """Distribution-free one-sided ``level`` upper confidence bound of the ``q``-quantile (``nan`` if ``n`` is too small)."""
    a = np.sort(np.asarray(x, dtype=np.float64))
    n = a.size
    if n == 0 or 1.0 - q ** n < level:
        return math.nan
    # smallest k with P(Bin(n, q) <= k - 1) >= level; the bound is the k-th order statistic (1-based)
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if _binom_cdf(mid - 1, n, q) >= level:
            hi = mid
        else:
            lo = mid + 1
    return float(a[lo - 1])


def summary_quantiles(x: Sequence[float], ucb_q: float = 0.99) -> Dict[str, float]:
    """``n``, p50 / p95 / p99, max and the 95% UCB of the ``ucb_q``-quantile."""
    a = np.asarray(x, dtype=np.float64)
    return {"n": int(a.size), "p50": quantile(a, 0.5), "p95": quantile(a, 0.95), "p99": quantile(a, 0.99),
            "max": float(a.max()) if a.size else math.nan, "p99_ucb95": quantile_ucb(a, ucb_q, 0.95)}


def clopper_pearson_upper(k: int, n: int, level: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound of a binomial proportion with ``k`` events in ``n`` trials."""
    if n <= 0:
        return math.nan
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (1.0 - level) ** (1.0 / n)
    lo, hi = k / n, 1.0
    for _ in range(80):                                     # P(Bin(n, p) <= k) is decreasing in p
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > 1.0 - level:
            lo = mid
        else:
            hi = mid
    return hi


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Two-sided Wilson score interval (95% by default)."""
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def paired_bootstrap_reduction(a: Sequence[float], b: Sequence[float], n_boot: int = 10000,
                               seed: int = 0, level: float = 0.95) -> Dict[str, Optional[float]]:
    """Relative reduction ``1 - mean(a) / mean(b)`` over matched pairs, with a paired bootstrap.

    Returns the point estimate, the two-sided ``level`` percentile interval, the
    one-sided lower bound at ``level`` and the ratio ``mean(a) / mean(b)`` with its
    interval. ``a`` and ``b`` are matched element by element (same seeds).
    """
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("paired samples must have the same length")
    n = x.size
    if n == 0:
        return {"n": 0, "reduction": None, "ci_low": None, "ci_high": None, "lower_one_sided": None,
                "ratio": None, "ratio_ci_low": None, "ratio_ci_high": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratio_b = x[idx].mean(1) / y[idx].mean(1)
    red_b = 1.0 - ratio_b
    alpha = 1.0 - level
    return {"n": int(n), "reduction": float(1.0 - x.mean() / y.mean()),
            "ci_low": float(np.quantile(red_b, alpha / 2)), "ci_high": float(np.quantile(red_b, 1 - alpha / 2)),
            "lower_one_sided": float(np.quantile(red_b, alpha)),
            "ratio": float(x.mean() / y.mean()), "ratio_ci_low": float(np.quantile(ratio_b, alpha / 2)),
            "ratio_ci_high": float(np.quantile(ratio_b, 1 - alpha / 2))}
