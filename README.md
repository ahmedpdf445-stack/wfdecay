# wfdecay

Walk-forward validation, overfitting probability and decay measurement for trading strategies. Small, tested, no framework.

A single backtest answers "what would the best parameters have earned on this history". That number is biased upward by the search that found the parameters. `wfdecay` answers the questions that matter after that:

1. **Walk-forward.** Pick the best candidate on a training window, hold it on the next window it never saw, roll forward, stitch the unseen windows into one out-of-sample stream. Compare in-sample and out-of-sample Sharpe.
2. **Probability of Backtest Overfitting (PBO).** Combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado, Zhu 2017): how often does the in-sample winner land in the bottom half out of sample.
3. **Deflated Sharpe Ratio.** Bailey and Lopez de Prado (2014): probability the true Sharpe is above zero after correcting for how many candidates you tried and for skew and kurtosis.
4. **Decay.** Out-of-sample Sharpe in the first half vs the second half of the test, plus the trend per fold with its p-value.
5. **Drawdown profile** of the stitched out-of-sample stream: max drawdown, longest time underwater, worst fold.
6. **Retraining cadence.** Same strategies, same data, retrain every 21, 63, 126 or 252 days, side by side.

## Install and run

```bash
pip install -e .[dev]
pytest -q                                              # 8 tests
python examples/synthetic_control.py                   # controls with known ground truth
python -m wfdecay --ticker SPY --strategy sma --scan-cadence   # real data (Yahoo Finance)
python -m wfdecay --csv prices.csv --strategy momentum --train 756 --test 126 --embargo 5
```

```python
from wfdecay import sma_crossover_grid, decay_report
grid = sma_crossover_grid(prices)          # DataFrame: one column of daily returns per parameter set
rep = decay_report(grid, train_size=504, test_size=63)
rep["oos_sharpe_stitched"], rep["pbo"], rep["deflated_sharpe_prob"]
```

Your own strategy: build a `DataFrame` (days x candidates) of daily strategy returns where each position uses information up to the previous day only, then pass it in. Costs go in the returns.

## What it shows

### Controls with known ground truth

`examples/synthetic_control.py`: 3,919 days, 24 SMA-crossover candidates, 504-day train, 63-day test. The prices are generated, so the truth is known.

| Case | Naive best Sharpe | In-sample (folds) | Out-of-sample | PBO |
|---|---:|---:|---:|---:|
| A. Pure noise | 0.27 | 0.68 | 0.09 | 0.56 |
| B. Real trend edge (AR(1) 0.12) | 0.64 | 0.88 | 0.25 | 0.06 |
| C. Edge that dies halfway | 0.47 | 0.79 | 0.08 | 0.21 |

On noise, the in-sample Sharpe of the selected candidate is 0.68 and it keeps 14% of that out of sample. PBO is near 0.5, which is what pure selection noise should give. With a real edge PBO falls to 0.06. In case C the second-half out-of-sample Sharpe is -0.01 against 0.18 in the first half, but the fold-by-fold trend is not statistically significant (p=0.87): 54 folds of 63 days are too noisy to prove decay. Treat the decay numbers as evidence, not proof.

### Real data

`python examples/real_data.py` (full output in [docs/RESULTS.txt](docs/RESULTS.txt), data 2006-12-04 to 2026-12-04, 1 bp cost per position change, long/flat strategies):

| Asset, strategy | In-sample | Out-of-sample | Buy and hold | PBO |
|---|---:|---:|---:|---:|
| SPY, SMA grid | 1.26 | 0.55 | 0.61 | 0.76 |
| SPY, momentum grid | 1.21 | 0.65 | 0.61 | 0.68 |
| EEM, SMA grid | 0.73 | 0.27 | 0.30 | 0.55 |
| GLD, SMA grid | 0.75 | 0.52 | 0.55 | 0.36 |

Reading it honestly:

- In-sample Sharpe is roughly double the out-of-sample Sharpe for equities. That gap is the overfitting the single backtest hides.
- Only SPY momentum edges buy and hold on Sharpe (0.65 vs 0.61), which is within noise. The others are at or below it. The drawdown profile stays large: SPY SMA out-of-sample max drawdown is -29.7%, longest underwater 1,027 days.
- The Deflated Sharpe is close to 1.0 for SPY. That is not evidence of skill: it tests against zero, and a long/flat strategy on a rising index earns the market's drift. Compare to buy and hold as above.
- Retraining cadence made little difference for SPY (Sharpe 0.55 to 0.66 across 21 to 252 days) and a mild one for EEM (0.27 at 21 and 63 days, 0.15 at 252). With one asset and one grid this is an observation, not a rule.
- GLD momentum shows a significant upward trend in out-of-sample Sharpe (p=0.04), the only decay trend test below 0.05 in RESULTS.txt. Across the 6 strategy-asset tests in RESULTS.txt, one p-value under 0.05 is not surprising by chance.

## Method notes

- Signals use data to day t-1 only (position is shifted one day), so slicing the return matrix by date cannot leak the future. A test checks this by changing the future and confirming the past does not move.
- Folds never overlap, the test window never touches training, and `--embargo N` skips N days between them. Another test checks the chosen parameters do not depend on future data.
- PBO uses block-wise sums for speed: equal blocks, every split of half the blocks as in-sample (12,870 for 16 blocks), in-sample winner by Sharpe, out-of-sample relative rank, logit, PBO = share of logits at or below 0.
- The stitched out-of-sample Sharpe uses annualisation sqrt(252) on daily returns.

## Limitations

- Candidate set matters. PBO and DSR only know about the candidates you pass in. If you tried 500 variants by hand and pass 5, the numbers are optimistic.
- Fold-level decay tests are low power with short histories. A flat window (no position) counts as Sharpe 0.
- Sharpe only. No regime model, no transaction-cost model beyond a flat bps per position change, no shorting or leverage logic in the built-in grids.
- Yahoo Finance is an unofficial endpoint; results change as data arrives.
- Not investment advice. MIT licensed.

## References

- Bailey, Borwein, Lopez de Prado, Zhu (2017), The Probability of Backtest Overfitting, Journal of Computational Finance.
- Bailey, Lopez de Prado (2014), The Deflated Sharpe Ratio, Journal of Portfolio Management.
