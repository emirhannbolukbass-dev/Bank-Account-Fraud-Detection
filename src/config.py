"""Central configuration for the FET445 DevTeam58 Bank Account Fraud Detection project.

All file paths are relative to the repository root to guarantee reproducibility
across team members and grading environments.
"""

from pathlib import Path

# Reproducibility seed
RANDOM_STATE = 42

# Relative paths (must work when run from repository root or notebooks in root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Base.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# Target and structural columns
TARGET_COL = "fraud_bool"
TIME_COL = "month"
ZERO_VARIANCE_COL = "device_fraud_count"
DROPPED_COLS = [ZERO_VARIANCE_COL, TIME_COL]

# Feature groups (31 raw features = 19 numeric + 5 categorical + 6 binary + 1 time;
# dropping device_fraud_count and month leaves 29 raw modeling features)
CATEGORICAL_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]

BINARY_COLS = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]

NUMERIC_COLS = [
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "bank_months_count",
    "proposed_credit_limit",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]

# Columns where sentinel negative values encode missingness
# (verified during EDA on the training split)
MINUS_ONE_MISSING_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "device_distinct_emails_8w",
]
NEGATIVE_MISSING_COLS = [
    "intended_balcon_amount",
    "session_length_in_minutes",
]

# Split protocol ("temporal" matches BAF NeurIPS 2022 & submitted outline;
# "stratified" is supported as a single-flag alternative if required)
SPLIT_MODE = "temporal"
TRAIN_MONTHS = [0, 1, 2, 3, 4, 5]
TEST_MONTHS = [6, 7]
TEMPORAL_CV_FOLDS = [
    ([0, 1, 2], [3]),
    ([0, 1, 2, 3], [4]),
    ([0, 1, 2, 3, 4], [5]),
]
STRATIFIED_TEST_SIZE = 0.20
STRATIFIED_N_SPLITS = 5

# Evaluation protocol (4 common metrics; PR-AUC is primary)
PRIMARY_METRIC = "pr_auc"
COMMON_METRICS = ["pr_auc", "tpr_at_5fpr", "roc_auc", "f1_macro"]
FPR_BUDGET = 0.05
PROTECTED_AGE_COL = "customer_age"
AGE_GROUP_THRESHOLD = 50
BOOTSTRAP_N_RESAMPLES = 1000
