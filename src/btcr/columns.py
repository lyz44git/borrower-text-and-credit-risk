"""Column lists fixed in design/analysis_plan.md ("Data")."""

# Bureau and application features, known at application.
BUREAU_APPLICATION = [
    "loan_amnt", "log_annual_inc", "verification_status", "dti", "emp_length", "home_ownership", "purpose",
    "addr_state", "fico", "credit_history_months", "open_acc", "total_acc", "revol_bal", "revol_util",
    "inq_last_6mths", "delinq_2yrs", "pub_rec", "mths_since_last_delinq",
]
CATEGORICAL = ["verification_status", "emp_length", "home_ownership", "purpose", "addr_state"]

# The platform's grade: the incumbent score, and a feature in the later layers.
GRADE = "sub_grade"

# Set from the grade, so never a feature.
SET_FROM_GRADE = ["int_rate", "installment", "grade"]

# Known only after the loan was issued. A feature matrix that contains any of these is an error.
NEVER_USED = [
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_high", "last_fico_range_low", "out_prncp", "out_prncp_inv", "pymnt_plan", "funded_amnt_inv",
    "debt_settlement_flag", "loan_status",
]
NEVER_USED_PREFIXES = ["hardship_", "settlement_", "orig_projected_additional_accrued_interest"]


def forbidden(columns):
    """Columns of a feature matrix that the plan does not allow."""
    bad = [c for c in columns if c in NEVER_USED or c in SET_FROM_GRADE]
    bad += [c for c in columns if any(c.startswith(p) for p in NEVER_USED_PREFIXES)]
    return sorted(set(bad))


def check_features(columns):
    bad = forbidden(columns)
    if bad:
        raise ValueError(f"columns not allowed as features: {bad}")
