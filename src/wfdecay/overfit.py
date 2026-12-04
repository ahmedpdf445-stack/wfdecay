"""Overfitting statistics.
- sharpe_ratio: annualised Sharpe (zero risk-free).
- pbo_cscv: Probability of Backtest Overfitting by combinatorially symmetric
  cross-validation (Bailey, Borwein, Lopez de Prado, Zhu 2017).
- deflated_sharpe: Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014)."""
from __future__ import annotations
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def sharpe_ratio(r, periods=252):
    r = np.asarray(r, float)
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    return np.nan if not sd or np.isnan(sd) else r.mean() / sd * np.sqrt(periods)


def _sharpe_cols(sum_r, sum_r2, n):
    mean = sum_r / n
    var = (sum_r2 - n * mean ** 2) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 0, mean / np.sqrt(var), -np.inf)


def pbo_cscv(trials: pd.DataFrame, n_blocks=16, max_combos=None, seed=0):
    """trials: T x N strategy returns. Split into n_blocks equal blocks; for every way
    to pick half as in-sample, take the in-sample winner and find its out-of-sample
    relative rank w in (0,1). logit = ln(w/(1-w)). PBO = share of splits with logit <= 0,
    i.e. the in-sample winner ends up at or below the out-of-sample median.
    Returns dict(pbo, logits, n_splits, n_trials)."""
    X = np.asarray(trials, float)
    T, N = X.shape
    if N < 2:
        raise ValueError("need at least 2 candidate strategies")
    if n_blocks % 2 or n_blocks < 4:
        raise ValueError("n_blocks must be even and >= 4")
    L = T // n_blocks
    if L < 5:
        raise ValueError("too few observations per block")
    X = X[T - L * n_blocks:]  # drop oldest remainder
    blocks = X.reshape(n_blocks, L, N)
    s1 = blocks.sum(1)
    s2 = (blocks ** 2).sum(1)
    allc = list(combinations(range(n_blocks), n_blocks // 2))
    if max_combos and len(allc) > max_combos:
        rng = np.random.default_rng(seed)
        allc = [allc[i] for i in rng.choice(len(allc), max_combos, replace=False)]
    idx = set(range(n_blocks))
    logits = []
    for c in allc:
        ins = list(c)
        oos = sorted(idx - set(c))
        sr_is = _sharpe_cols(s1[ins].sum(0), s2[ins].sum(0), L * len(ins))
        sr_oos = _sharpe_cols(s1[oos].sum(0), s2[oos].sum(0), L * len(oos))
        best = int(np.argmax(sr_is))
        rank = (sr_oos < sr_oos[best]).sum() + 0.5 * ((sr_oos == sr_oos[best]).sum() - 1) + 1  # 1..N
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "n_splits": len(allc), "n_trials": N}


def expected_max_sharpe(var_sr, n_trials):
    """Expected maximum of n_trials Sharpe estimates under the null of zero skill
    (per-period units)."""
    if n_trials < 2:
        return 0.0
    return np.sqrt(var_sr) * ((1 - EULER) * stats.norm.ppf(1 - 1 / n_trials)
                              + EULER * stats.norm.ppf(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(returns, trials_sharpes_per_period, n_trials=None):
    """Probability that the true Sharpe of the selected strategy is above zero after
    correcting for selection among n_trials candidates, and for the skew and kurtosis
    of its returns. `returns`: the selected strategy's returns. `trials_sharpes_per_period`:
    per-period (not annualised) Sharpe of every candidate tried."""
    r = np.asarray(returns, float)
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    srs = np.asarray(trials_sharpes_per_period, float)
    n = n_trials or len(srs)
    sr0 = expected_max_sharpe(srs.var(ddof=1), n) if len(srs) > 1 else 0.0
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    z = (sr - sr0) * np.sqrt(T - 1) / denom
    return {"dsr": float(stats.norm.cdf(z)), "sr_per_period": float(sr), "sr0_per_period": float(sr0),
            "n_trials": int(n)}
