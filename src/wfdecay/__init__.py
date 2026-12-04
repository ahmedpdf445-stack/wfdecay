"""wfdecay: walk-forward validation, overfitting and decay diagnostics."""
from .walkforward import walk_forward, WalkForwardResult, make_folds
from .overfit import pbo_cscv, deflated_sharpe, sharpe_ratio
from .strategies import sma_crossover_grid, momentum_grid
from .decay import decay_report, cadence_scan
__version__ = "0.1.0"
