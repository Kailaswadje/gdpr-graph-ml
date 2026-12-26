"""Small statistics helpers: bootstrap intervals and paired comparisons."""
import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_compare(a, b, n_boot=10000, seed=0):
    """Mean difference a-b with bootstrap 95% CI and a two-sided Wilcoxon signed-rank p-value."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    mean, lo, hi = bootstrap_ci(d, n_boot=n_boot, seed=seed)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d, zero_method="wilcox").pvalue)
    return {"mean_diff": mean, "ci_low": lo, "ci_high": hi, "wilcoxon_p": p}
