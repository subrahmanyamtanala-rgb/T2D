import numpy as np

from t2d.robustness import apply_recalibration, fit_recalibration, mean_jaccard, nogueira


def test_nogueira_identical_subsets_is_one():
    Z = np.array([[1, 1, 0, 0]] * 5)
    assert nogueira(Z) == 1.0
    assert mean_jaccard(Z) == 1.0


def test_nogueira_random_subsets_near_zero():
    rng = np.random.default_rng(0)
    Z = np.zeros((400, 20), dtype=int)
    for row in Z:
        row[rng.choice(20, 8, replace=False)] = 1
    assert abs(nogueira(Z)) < 0.05


def test_recalibration_removes_intercept_offset():
    rng = np.random.default_rng(1)
    true = rng.uniform(0.05, 0.6, 4000)
    y = rng.binomial(1, true)
    shifted = 1 / (1 + np.exp(-(np.log(true / (1 - true)) + 0.6)))  # overestimates risk
    a, b = fit_recalibration(y, shifted)
    assert abs(a + 0.6) < 0.15 and abs(b - 1) < 0.1
    fixed = apply_recalibration(shifted, a, b)
    assert abs(fixed.mean() - y.mean()) < 0.01
