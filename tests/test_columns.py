import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btcr.columns import BUREAU_APPLICATION, CATEGORICAL, GRADE, check_features, forbidden  # noqa: E402


def test_the_fixed_feature_list_contains_nothing_known_after_issue():
    assert forbidden(BUREAU_APPLICATION + [GRADE]) == []
    assert set(CATEGORICAL) <= set(BUREAU_APPLICATION)


@pytest.mark.parametrize("col", ["total_pymnt", "recoveries", "last_fico_range_low", "hardship_status",
                                 "settlement_amount", "int_rate", "installment", "loan_status"])
def test_a_post_issue_or_grade_derived_column_is_refused(col):
    with pytest.raises(ValueError):
        check_features(BUREAU_APPLICATION + [col])
