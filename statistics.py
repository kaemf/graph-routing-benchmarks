"""
statistics.py
Statistical evaluation module:
  - Paired Wilcoxon signed-rank test (scipy.stats.wilcoxon).
  - Vargha-Delaney A12 non-parametric effect size.
  - Holm-Bonferroni FWER multiplicity correction.
  - 95% Bootstrap Confidence Intervals for medians.
"""

import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Any


def vargha_delaney_a12(x: np.ndarray, y: np.ndarray) -> float:
    """
    Computes Vargha-Delaney A12 non-parametric effect size measure:
        A12 = P(X > Y) + 0.5 * P(X == Y)
    Equivalent to normalized Mann-Whitney U statistic: U / (n_x * n_y).
    
    Interpretation:
        A12 = 0.5: no difference between distributions
        0.56 <= A12 < 0.64: small effect
        0.64 <= A12 < 0.71: medium effect
        A12 >= 0.71: large effect
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.5

    # Compute Mann-Whitney U statistic
    res = stats.mannwhitneyu(x, y, alternative='two-sided')
    u = res.statistic
    a12 = float(u / (nx * ny))
    return a12


def interpret_a12(a12: float) -> str:
    diff = abs(a12 - 0.5)
    if diff < 0.06:
        return "negligible"
    elif diff < 0.14:
        return "small"
    elif diff < 0.21:
        return "medium"
    else:
        return "large"


def bootstrap_median_ci(
    data: np.ndarray,
    num_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42
) -> Tuple[float, float, float]:
    """
    Computes 95% Bootstrap Confidence Interval for the median.
    
    Returns:
        (median_estimate, ci_lower, ci_upper)
    """
    data = np.asarray(data, dtype=np.float64)
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0

    point_median = float(np.median(data))
    rng = np.random.default_rng(seed)

    boot_indices = rng.integers(0, n, size=(num_bootstrap, n))
    boot_samples = data[boot_indices]
    boot_medians = np.median(boot_samples, axis=1)

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(boot_medians, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_medians, 100.0 * (1.0 - alpha / 2.0)))

    return point_median, ci_lower, ci_upper


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """
    Applies Holm-Bonferroni step-down correction for Family-Wise Error Rate (FWER).
    
    Returns:
        List of (adjusted_p_value, is_significant) matching original p-value order.
    """
    m = len(p_values)
    if m == 0:
        return []

    # Sort indices by p-value
    sorted_indices = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0

    for rank, idx in enumerate(sorted_indices):
        k = rank + 1
        adj_p = min(1.0, (m - k + 1) * p_values[idx])
        running_max = max(running_max, adj_p)
        adjusted[idx] = running_max

    results = [(adj_p, adj_p < alpha) for adj_p in adjusted]
    return results


def perform_comparative_statistical_analysis(
    metric_name: str,
    results_by_algo: Dict[str, np.ndarray],
    reference_algo: str = "Dijkstra"
) -> Dict[str, Any]:
    """
    Performs pairwise Wilcoxon signed-rank tests against reference algorithm,
    computes Vargha-Delaney A12 effect sizes, and applies Holm-Bonferroni correction.
    """
    ref_data = results_by_algo[reference_algo]
    comparison_pairs = [algo for algo in results_by_algo if algo != reference_algo]

    raw_p_values = []
    stats_summary = {}

    for algo in comparison_pairs:
        target_data = results_by_algo[algo]
        # Paired differences
        diff = target_data - ref_data
        # If all differences are zero (e.g. exact path costs)
        if np.all(diff == 0.0):
            p_val = 1.0
            stat = 0.0
        else:
            try:
                res = stats.wilcoxon(target_data, ref_data, alternative='two-sided')
                p_val = float(res.pvalue)
                stat = float(res.statistic)
            except Exception:
                p_val = 1.0
                stat = 0.0

        raw_p_values.append(p_val)
        a12 = vargha_delaney_a12(target_data, ref_data)
        med_t, low_t, high_t = bootstrap_median_ci(target_data)

        stats_summary[algo] = {
            "wilcoxon_stat": stat,
            "raw_p_value": p_val,
            "a12": a12,
            "a12_interpretation": interpret_a12(a12),
            "median": med_t,
            "ci_lower": low_t,
            "ci_upper": high_t
        }

    # Apply Holm-Bonferroni
    hb_results = holm_bonferroni_correction(raw_p_values)
    for algo, (adj_p, sig) in zip(comparison_pairs, hb_results):
        stats_summary[algo]["adj_p_value"] = adj_p
        stats_summary[algo]["significant"] = sig

    return {
        "metric": metric_name,
        "reference": reference_algo,
        "comparisons": stats_summary
    }
