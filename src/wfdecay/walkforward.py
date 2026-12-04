"""Walk-forward validation over a matrix of candidate strategy returns.

At each fold the best candidate on the training window (by Sharpe) is chosen and
then held for the next `test_size` days, which the choice never saw. Stitching the
test windows gives one genuine out-of-sample return stream. `embargo` days are
skipped between train and test (use it when the signals look back over overlapping
windows or the strategy holds positions for several days)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .overfit import sharpe_ratio


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame      # one row per fold
    oos_returns: pd.Series   # stitched out-of-sample returns
    mode: str
    train_size: int
    test_size: int


def make_folds(n, train_size, test_size, embargo=0, anchored=False):
    """Yield (train_slice, test_slice) as index ranges. Test windows never overlap
    and never touch the train window."""
    start = 0
    t_end = train_size
    while t_end + embargo + test_size <= n:
        tr = slice(0 if anchored else start, t_end)
        te = slice(t_end + embargo, t_end + embargo + test_size)
        yield tr, te
        start += test_size
        t_end += test_size


def walk_forward(trials: pd.DataFrame, train_size=504, test_size=63, embargo=0, anchored=False):
    if trials.shape[0] < train_size + embargo + test_size:
        raise ValueError("not enough data for a single fold")
    rows, parts = [], []
    prev = None
    for k, (tr, te) in enumerate(make_folds(len(trials), train_size, test_size, embargo, anchored)):
        train, test = trials.iloc[tr], trials.iloc[te]
        sr_train = train.apply(sharpe_ratio).fillna(-np.inf)  # constant series cannot win
        best = sr_train.idxmax()
        oos = test[best]
        # rank of the chosen candidate on the test window (1 = best of N)
        sr_test_all = test.apply(sharpe_ratio)
        rank = int((sr_test_all > sr_test_all[best]).sum()) + 1
        rows.append({
            "fold": k, "train_start": train.index[0], "train_end": train.index[-1],
            "test_start": test.index[0], "test_end": test.index[-1], "chosen": best,
            "is_sharpe": sr_train[best], "oos_sharpe": float(np.nan_to_num(sharpe_ratio(oos))),  # flat window (no position) = 0
            "oos_return": float((1 + oos).prod() - 1), "oos_rank_of_N": rank,
            "switched": prev is not None and best != prev,
        })
        prev = best
        parts.append(oos)
    folds = pd.DataFrame(rows)
    return WalkForwardResult(folds, pd.concat(parts).rename("oos"), "anchored" if anchored else "rolling",
                             train_size, test_size)
