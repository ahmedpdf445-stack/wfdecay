"""Controls with known ground truth: pure noise vs. a real but decaying edge.
Run: python examples/synthetic_control.py"""
import numpy as np, pandas as pd
from wfdecay import sma_crossover_grid, decay_report
from wfdecay.cli import format_report


def make_prices(n, phi_first, phi_second, seed, vol=0.01):
    """Daily returns with AR(1) autocorrelation phi (trend persistence) that switches at the midpoint."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, vol, n)
    r = np.zeros(n)
    for t in range(1, n):
        phi = phi_first if t < n // 2 else phi_second
        r[t] = 0.0002 + phi * r[t - 1] + e[t]
    idx = pd.bdate_range("2005-01-03", periods=n)
    return pd.Series(100 * np.cumprod(1 + r), index=idx)


if __name__ == "__main__":
    cases = {
        "A. Pure noise (phi=0)": (0.0, 0.0),
        "B. Persistent trend edge (phi=0.12 throughout)": (0.12, 0.12),
        "C. Edge that dies halfway (phi 0.12 -> 0)": (0.12, 0.0),
    }
    for name, (p1, p2) in cases.items():
        px = make_prices(4000, p1, p2, seed=7)
        grid = sma_crossover_grid(px, fasts=(2, 3, 5, 8, 13), slows=(10, 20, 30, 50, 80))
        print("=" * 78); print(name); print("=" * 78)
        print(format_report(decay_report(grid, 504, 63)))
