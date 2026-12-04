import numpy as np, pandas as pd, pytest
from scipy import stats
from wfdecay import walk_forward, make_folds, pbo_cscv, deflated_sharpe, sharpe_ratio, sma_crossover_grid, decay_report
from wfdecay.overfit import expected_max_sharpe


def noise(T=2000, N=20, seed=0, mu=0.0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(mu, 0.01, (T, N)), index=pd.bdate_range("2010-01-04", periods=T),
                        columns=[f"c{i}" for i in range(N)])


def test_folds_never_overlap_or_leak():
    folds = list(make_folds(1000, 300, 50, embargo=5))
    assert folds
    for tr, te in folds:
        assert tr.stop + 5 == te.start
        assert te.stop - te.start == 50
    tests = [(te.start, te.stop) for _, te in folds]
    assert all(a[1] <= b[0] for a, b in zip(tests, tests[1:]))


def test_selection_ignores_future():
    X = noise()
    a = walk_forward(X, 500, 50)
    Y = X.copy()
    Y.iloc[1200:] = np.random.default_rng(9).normal(5, 3, Y.iloc[1200:].shape)  # corrupt the far future
    b = walk_forward(Y, 500, 50)
    k = int((1200 - 500) // 50) - 1  # folds whose train and test end before index 1200
    assert list(a.folds.chosen[:k]) == list(b.folds.chosen[:k])


def test_pbo_high_for_noise_low_for_real_edge():
    p_noise = pbo_cscv(noise(), n_blocks=10)["pbo"]
    X = noise()
    X["c0"] += 0.002  # one candidate with a genuine, large edge
    p_edge = pbo_cscv(X, n_blocks=10)["pbo"]
    assert 0.3 < p_noise < 0.7
    assert p_edge < 0.1


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(0.01, 100) > expected_max_sharpe(0.01, 10) > 0
    # N=2 closed form check: E[max of 2 std normals] ~ 0.564; the Euler approximation is close
    assert abs(expected_max_sharpe(1.0, 2) - 0.564) < 0.1


def test_dsr_penalises_many_trials():
    r = np.random.default_rng(1).normal(0.0006, 0.01, 1500)
    sr = r.mean() / r.std(ddof=1)
    few = deflated_sharpe(r, np.array([sr, sr * 0.5]), n_trials=2)["dsr"]
    many = deflated_sharpe(r, np.array([sr, sr * 0.5]), n_trials=500)["dsr"]
    assert many < few


def test_noise_oos_sharpe_near_zero_and_retention_low():
    rep = decay_report(noise(T=3000, N=30, seed=3), 500, 50, n_blocks=10)
    assert abs(rep["oos_sharpe_stitched"]) < 1.0
    assert rep["is_sharpe_mean"] > 0.5  # in-sample winners look good by construction
    assert rep["sharpe_retention"] < 0.5


def test_real_edge_survives_walk_forward():
    X = noise(T=3000, N=30, seed=4)
    X["c5"] += 0.0015
    rep = decay_report(X, 500, 50, n_blocks=10)
    assert rep["oos_sharpe_stitched"] > 1.0
    assert rep["pbo"] < 0.1


def test_strategy_signals_do_not_look_ahead():
    px = pd.Series(100 * np.cumprod(1 + np.random.default_rng(0).normal(0, .01, 600)), index=pd.bdate_range("2015-01-01", periods=600))
    a = sma_crossover_grid(px, (5,), (20,))
    px2 = px.copy(); px2.iloc[400:] *= 3  # change the future
    b = sma_crossover_grid(px2, (5,), (20,))
    pd.testing.assert_series_equal(a.iloc[:375, 0], b.iloc[:375, 0])
