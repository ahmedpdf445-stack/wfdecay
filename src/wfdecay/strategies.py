"""Candidate-strategy builders. Each returns a DataFrame (T x N) of per-day strategy
returns, one column per parameter set. Signals use data up to day t-1 only (position
is shifted one day), so slicing the matrix by date cannot leak the future."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd


def sma_crossover_grid(prices: pd.Series, fasts=(5, 10, 20, 40), slows=(30, 60, 100, 150, 200), cost_bps=1.0):
    r = prices.pct_change()
    out = {}
    for f, s in itertools.product(fasts, slows):
        if f >= s:
            continue
        pos = (prices.rolling(f).mean() > prices.rolling(s).mean()).astype(float)
        pos[prices.rolling(s).mean().isna()] = np.nan
        pos = pos.shift(1)
        cost = pos.diff().abs() * cost_bps / 1e4
        out[f"sma_{f}_{s}"] = pos * r - cost
    return pd.DataFrame(out).dropna()


def momentum_grid(prices: pd.Series, lookbacks=(5, 10, 21, 42, 63, 126, 252), cost_bps=1.0):
    """Long when trailing return over `lookback` days is positive, flat otherwise."""
    r = prices.pct_change()
    out = {}
    for L in lookbacks:
        pos = (prices.pct_change(L) > 0).astype(float)
        pos[prices.pct_change(L).isna()] = np.nan
        pos = pos.shift(1)
        out[f"mom_{L}"] = pos * r - pos.diff().abs() * cost_bps / 1e4
    return pd.DataFrame(out).dropna()
