"""wfdecay CLI: python -m wfdecay.cli --ticker SPY --strategy sma"""
from __future__ import annotations
import argparse, json, urllib.request
import pandas as pd
from .strategies import sma_crossover_grid, momentum_grid
from .decay import decay_report, cadence_scan


def fetch(ticker, range_="20y"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_}&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)["chart"]["result"][0]
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose") or res["indicators"]["quote"][0]["close"]
    s = pd.Series(adj, index=pd.to_datetime(res["timestamp"], unit="s").normalize(), dtype=float)
    return s[~s.index.duplicated(keep="last")].dropna()


def format_report(r) -> str:
    L = []
    a = L.append
    a(f"Candidates: {r['n_candidates']}   Observations: {r['n_obs']}   Folds: {r['n_folds']}")
    a(f"Naive backtest: best candidate {r['naive_best_candidate']}, Sharpe {r['naive_best_sharpe']:.2f}")
    a(f"  Deflated Sharpe (prob. true Sharpe > 0 after picking best of {r['n_candidates']}): {r['deflated_sharpe_prob']:.2f}")
    a(f"Walk-forward: in-sample Sharpe (mean of folds) {r['is_sharpe_mean']:.2f} -> out-of-sample {r['oos_sharpe_stitched']:.2f}")
    a(f"  Sharpe retention: {r['sharpe_retention']:.0%}   Chosen candidate's median out-of-sample rank: top {r['median_oos_rank_pct']:.0%}")
    a(f"  Parameter switch rate between folds: {r['switch_rate']:.0%}")
    if "oos_sharpe_slope_per_fold" in r:
        a(f"Decay: OOS Sharpe first half {r['oos_sharpe_first_half']:.2f}, second half {r['oos_sharpe_second_half']:.2f}; "
          f"trend {r['oos_sharpe_slope_per_fold']:+.3f}/fold (p={r['oos_sharpe_slope_p']:.2f})")
    a(f"PBO (CSCV, {r['pbo_splits']} splits): {r['pbo']:.2f}")
    a(f"OOS drawdown profile: max {r['oos_max_drawdown']:.1%}, longest underwater {r['oos_longest_underwater_days']} days, "
      f"worst fold {r['worst_fold_return']:.1%}, profitable folds {r['hit_rate_folds']:.0%}")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(prog="wfdecay")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--csv", help="CSV with a date index column and one price column; overrides --ticker")
    p.add_argument("--strategy", choices=["sma", "momentum"], default="sma")
    p.add_argument("--train", type=int, default=504)
    p.add_argument("--test", type=int, default=63)
    p.add_argument("--embargo", type=int, default=0)
    p.add_argument("--anchored", action="store_true")
    p.add_argument("--cost-bps", type=float, default=1.0)
    p.add_argument("--scan-cadence", action="store_true")
    a = p.parse_args(argv)
    px = pd.read_csv(a.csv, index_col=0, parse_dates=True).iloc[:, 0] if a.csv else fetch(a.ticker)
    grid = (sma_crossover_grid if a.strategy == "sma" else momentum_grid)(px, cost_bps=a.cost_bps)
    r = decay_report(grid, a.train, a.test, a.embargo, a.anchored)
    print(format_report(r))
    if a.scan_cadence:
        print("\nRetraining cadence (same data, same train window):")
        print(cadence_scan(grid, a.train, embargo=a.embargo, anchored=a.anchored).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
