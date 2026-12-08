import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btcr.models import auc_from, bootstrap_counts, declined, pair_matrix, shuffle_within  # noqa: E402
from btcr.sample import clean_description, clean_title, description_splits  # noqa: E402


def test_cluster_pair_matrix_gives_the_usual_auc_with_unit_weights_and_ties():
    rng = np.random.default_rng(1)
    score = rng.integers(0, 20, 3000).astype(float)
    y = (rng.random(3000) < 0.2).astype(int)
    cl = rng.choice(list("abcde"), 3000)
    N, P, Q = pair_matrix(score, y, cl, list("abcde"))
    assert np.isclose(auc_from(N, P, Q, np.ones(5)), roc_auc_score(y, score))


def test_cluster_counts_reweight_like_duplicating_rows():
    rng = np.random.default_rng(2)
    score, y = rng.random(2000), (rng.random(2000) < 0.3).astype(int)
    cl = rng.choice(["a", "b", "c"], 2000)
    N, P, Q = pair_matrix(score, y, cl, ["a", "b", "c"])
    c = np.array([2.0, 0.0, 1.0])
    w = np.select([cl == "a", cl == "b"], [2.0, 0.0], 1.0)
    assert np.isclose(auc_from(N, P, Q, c), roc_auc_score(y, score, sample_weight=w))
    assert bootstrap_counts(5, reps=3).sum(axis=1).tolist() == [5, 5, 5]


def test_placebo_permutes_only_within_cells_and_only_eligible_rows():
    rng = np.random.default_rng(3)
    v = np.array(["a", "b", "c", "d", "e", "f"], dtype=object)
    k1 = np.array([1, 1, 1, 2, 2, 2])
    elig = np.array([True, True, True, True, True, False])
    out = shuffle_within(v, [k1], rng, eligible=elig)
    assert sorted(out[:3]) == ["a", "b", "c"] and sorted(out[3:5]) == ["d", "e"] and out[5] == "f"


def test_decline_share_is_ten_percent_within_each_year():
    rng = np.random.default_rng(4)
    year = np.repeat([2014, 2015], [100, 300])
    d = declined(rng.random(400), year, rng)
    assert d[year == 2014].sum() == 10 and d[year == 2015].sum() == 30


def test_text_cleaning():
    assert clean_description("Borrower added on 01/02/12 > Pay off cards<br>thanks") == ("Pay off cards thanks", 1)
    assert clean_description(None) == ("", 0)
    assert clean_title("  R.N. / Nurse ") == "r n nurse"


def test_description_window_split_is_by_months_in_time_order():
    months = [f"2010-{m:02d}" for m in range(1, 13)] + ["2014-03", "2014-04"]
    s = description_splits(months)
    assert "2014-04" not in s and list(s.values()).count("fit") == round(0.6 * 13)
