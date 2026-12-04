"""Decay and drawdown diagnostics built on a walk-forward result."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from .overfit import sharpe_ratio, pbo_cscv, deflated_sharpe
from .walkforward import walk_forward


def max_drawdown(r):
    eq = (1 + pd.Series(r)).cumprod()
    dd = eq / eq.cummax() - 1
    return float(dd.min())


def longest_underwater(r):
    eq = (1 + pd.Series(np.asarray(r))).cumprod()
    under = eq < eq.cummax()
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return int(best)


def decay_report(trials: pd.DataFrame, train_size=504, test_size=63, embargo=0, anchored=False,
                 n_blocks=16, periods=252):
    """Full diagnostic for a set of candidate strategies. Returns a dict of numbers."""
    wf = walk_forward(trials, train_size, test_size, embargo, anchored)
    f = wf.folds
    oos = wf.oos_returns
    out = {"n_obs": len(trials), "n_candidates": trials.shape[1], "n_folds": len(f)}
    out["is_sharpe_mean"] = float(f.is_sharpe.mean())
    out["oos_sharpe_mean_of_folds"] = float(f.oos_sharpe.mean())
    out["oos_sharpe_stitched"] = float(sharpe_ratio(oos, periods))
    out["sharpe_retention"] = float(out["oos_sharpe_stitched"] / out["is_sharpe_mean"]) if out["is_sharpe_mean"] > 0 else np.nan
    out["median_oos_rank_pct"] = float(f.oos_rank_of_N.median() / trials.shape[1])
    out["switch_rate"] = float(f.switched.iloc[1:].mean()) if len(f) > 1 else np.nan
    # decay: trend of out-of-sample fold Sharpe over time
    if len(f) >= 4:
        lr = stats.linregress(np.arange(len(f)), f.oos_sharpe.values)
        out["oos_sharpe_slope_per_fold"] = float(lr.slope)
        out["oos_sharpe_slope_p"] = float(lr.pvalue)
        h = len(f) // 2
        out["oos_sharpe_first_half"] = float(sharpe_ratio(pd.concat([oos.loc[a:b] for a, b in zip(f.test_start[:h], f.test_end[:h])]), periods))
        out["oos_sharpe_second_half"] = float(sharpe_ratio(pd.concat([oos.loc[a:b] for a, b in zip(f.test_start[h:], f.test_end[h:])]), periods))
    out["hit_rate_folds"] = float((f.oos_return > 0).mean())
    out["oos_max_drawdown"] = max_drawdown(oos)
    out["oos_longest_underwater_days"] = longest_underwater(oos)
    out["worst_fold_return"] = float(f.oos_return.min())
    out["oos_ann_return"] = float((1 + oos).prod() ** (periods / len(oos)) - 1)
    # overfitting of the selection process
    try:
        p = pbo_cscv(trials, n_blocks=n_blocks)
        out["pbo"] = p["pbo"]
        out["pbo_splits"] = p["n_splits"]
    except ValueError:
        out["pbo"] = np.nan
    # deflated Sharpe of the best single candidate over the full sample (what a naive backtest reports)
    srs = trials.apply(lambda c: c.mean() / c.std(ddof=1))
    best = srs.idxmax()
    d = deflated_sharpe(trials[best].values, srs.values)
    out["naive_best_candidate"] = best
    out["naive_best_sharpe"] = float(sharpe_ratio(trials[best].values, periods))
    out["deflated_sharpe_prob"] = d["dsr"]
    out["_wf"] = wf
    return out


def cadence_scan(trials, train_size=504, test_sizes=(21, 63, 126, 252), **kw):
    """Same strategy set, different retraining cadence (= test window length)."""
    rows = []
    for ts in test_sizes:
        try:
            r = decay_report(trials, train_size=train_size, test_size=ts, **kw)
        except ValueError:
            continue
        rows.append({"retrain_every_days": ts, "folds": r["n_folds"], "oos_sharpe": r["oos_sharpe_stitched"],
                     "oos_max_dd": r["oos_max_drawdown"], "switch_rate": r["switch_rate"]})
    return pd.DataFrame(rows)
