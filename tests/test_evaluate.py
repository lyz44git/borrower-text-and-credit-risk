import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btcr.evaluate import Clustered, psi  # noqa: E402


def test_bootstrap_draw_auc_matches_resampled_loans():
    rng = np.random.default_rng(3)
    n = 3000
    state = rng.choice(list("ABCDEFG"), n)
    y = rng.integers(0, 2, n)
    s = np.round(y * 0.4 + rng.normal(size=n), 1)
    T = Clustered(y, state, reps=5, seed=1)
    point, draws = T.auc([s])
    assert abs(point - roc_auc_score(y, s)) < 1e-12
    for c, a in zip(T.C, draws):
        w = c[T.codes]
        assert abs(a - roc_auc_score(y, s, sample_weight=w)) < 1e-12


def test_defaults_avoided_counts():
    y = np.array([1, 0, 1, 0, 1, 0])
    state = np.array(list("AABBCC"))
    new = np.array([1, 0, 1, 0, 0, 0], bool)
    old = np.array([0, 1, 1, 0, 0, 0], bool)
    out = Clustered(y, state, reps=3).defaults_avoided(new, old)
    assert out["declined_by_new_only"] == 1 and out["declined_by_old_only"] == 1
    assert out["defaults_among_new_only"] == 1 and out["defaults_among_old_only"] == 0
    # new declines two defaults, old declines one: one more default avoided in six loans
    assert np.isclose(out["defaults_avoided_per_10000"]["estimate"], 1 / 6 * 1e4)


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9


def test_defaults_avoided_equals_swap_set_difference():
    rng = np.random.default_rng(5)
    n = 2000
    y = rng.integers(0, 2, n)
    state = rng.choice(list("ABCDE"), n)
    new, old = rng.random(n) < 0.1, rng.random(n) < 0.1
    out = Clustered(y, state, reps=3).defaults_avoided(new, old)
    diff = (out["defaults_among_new_only"] - out["defaults_among_old_only"]) / n * 1e4
    assert np.isclose(out["defaults_avoided_per_10000"]["estimate"], diff)
