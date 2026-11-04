"""Descriptive timing and a validated lag-regression utility, not causal proof."""
import numpy as np
from scipy.stats import f as f_distribution


def granger_test(x, y, max_lag=5):
    """Predictive F test x->y, with no current/future x in the design.

    Callers must establish applicable time-series assumptions independently.
    This is not run on sequence labels or regime-derived 'hallucination' labels.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or max_lag < 1:
        raise ValueError("equal-length vectors and positive max_lag required")
    n = len(y)
    if n-max_lag <= 1+2*max_lag or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan"), float("nan")
    target = y[max_lag:]
    yr = np.column_stack([y[max_lag-lag:n-lag] for lag in range(1, max_lag+1)])
    xr = np.column_stack([x[max_lag-lag:n-lag] for lag in range(1, max_lag+1)])
    restricted = np.column_stack([np.ones(len(target)), yr])
    full = np.column_stack([restricted, xr])
    if np.linalg.matrix_rank(full) != full.shape[1]:
        return float("nan"), float("nan")
    def residual_ss(design):
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        return float(np.sum((target-design@beta)**2))
    rss_r, rss_u = residual_ss(restricted), residual_ss(full)
    if rss_u <= np.finfo(float).eps:
        return float("nan"), float("nan")
    statistic = max(0.0, ((rss_r-rss_u)/max_lag)/(rss_u/(len(target)-full.shape[1])))
    return statistic, float(f_distribution.sf(statistic, max_lag, len(target)-full.shape[1]))
