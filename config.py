"""Central configuration: version, design tokens, analysis defaults and fixed text."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

APP_NAME = "Clinical AI Bias Audit"
APP_SUBTITLE = "Research prototype"
APP_TAGLINE = "Research demonstration"
APP_VERSION = "1.0.0"
FOOTER_TEXT = "Research use only \u2022 Not for clinical decisions"
GROUP_COMPARISON_NOTE = "Group values are treated as the categories recorded in the dataset."
GROUP_COMPARISON_LIMITATION = (
    "Group categories reflect the values recorded in this dataset and are not independently validated "
    "as demographic identities."
)
REVIEW_WARNING = "Observed differences require review; they do not alone establish bias."

# --- Tabs -------------------------------------------------------------------
TAB_KEY = "main_tab"
TAB_OVERVIEW = "1. Data Overview"
TAB_AUDIT = "2. Bias Audit"
TAB_REPORT = "3. Audit Report"
TAB_LABELS = [TAB_OVERVIEW, TAB_AUDIT, TAB_REPORT]

# --- Data -------------------------------------------------------------------
DEFAULT_DATA_PATH = BASE_DIR / "data" / "simulated_patients.csv"
# False = the app starts empty and works only on files the user uploads.
# True  = the bundled sample loads automatically until a file is uploaded.
AUTOLOAD_SAMPLE = False
REQUIRED_COLUMNS = ["label", "score", "age", "sex", "group"]
OPTIONAL_COLUMNS = ["patient_id", "severity"]
PREVIEW_COLUMNS = ["patient_id", "group", "sex", "age", "severity", "label", "score"]
NUMERIC_COLUMNS = ["age", "severity", "label", "score"]
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}

# Ages outside this closed range are treated as invalid (not silently dropped).
AGE_MIN_VALID = 0
AGE_MAX_VALID = 120

# --- Analysis defaults ------------------------------------------------------
DEFAULT_THRESHOLD = 0.50
THRESHOLD_STEP = 0.01
THRESHOLD_DECIMALS = 2  # threshold is rounded to this many places before use
COMPARISONS = {
    "Group": "group",
    "Sex": "sex",
    "Age bands": "age",
}
# Lower bounds (inclusive) of the age bands. A "<first" band is always added so
# nobody under the first boundary disappears. Bands are [start, next start).
DEFAULT_AGE_BAND_STARTS = (18, 40, 60)

# Display-only caution flags (never change a calculation).
MIN_GROUP_N = 30
MIN_CLASS_N = 10

NOT_ESTIMABLE_TEXT = "Not estimable"

# --- Design tokens (sampled from the client's reference screenshots) --------
COLOR_NAVY = "#0b1e44"
COLOR_TEAL = "#01887b"
COLOR_TEAL_BRIGHT = "#06d5b1"
COLOR_TEAL_TINT = "#e8f7f4"
COLOR_TEAL_BORDER = "#bfe3dc"
COLOR_TAB_INACTIVE = "#edf1f4"
COLOR_BORDER = "#d5dbe5"
COLOR_TEXT = "#0b1e44"
COLOR_MUTED = "#5b6b86"
COLOR_WARNING_BG = "#fdecbb"
COLOR_WARNING_TEXT = "#8a4b00"
COLOR_GREY_BAR = "#cbd5e1"

# --- Fixed explanatory text -------------------------------------------------
METRIC_DEFINITIONS = [
    ("Accuracy", "(TP + TN) / (TP + TN + FP + FN)"),
    ("Sensitivity", "TP / (TP + FN) \u2014 share of actual positives predicted positive."),
    ("Specificity", "TN / (TN + FP) \u2014 share of actual negatives predicted negative."),
    ("False-positive rate", "FP / (FP + TN)"),
    ("False-negative rate", "FN / (FN + TP)"),
    ("Selection rate", "Predicted positives / eligible records in the group."),
    ("Precision", "TP / (TP + FP)"),
    ("F1 score", "2TP / (2TP + FP + FN)"),
]

FAIRNESS_DEFINITIONS = [
    (
        "Demographic parity gap",
        "Highest group selection rate minus lowest group selection rate. It compares "
        "how often each group is predicted positive, regardless of actual outcomes. "
        "It measures differences between groups in how often the model predicts a positive outcome; "
        "for example, 30% versus 20% is a 10-percentage-point gap.",
    ),
    (
        "Equal opportunity gap",
        "Highest group sensitivity minus lowest group sensitivity. It compares how "
        "well each group's actual positives are identified. It measures differences between groups "
        "in how often the model correctly identifies actual positive cases.",
    ),
    (
        "Equalized odds gap",
        "The larger of the sensitivity gap and the false-positive-rate gap. It looks "
        "at both kinds of correctness together: finding actual positives and "
        "avoiding false alarms among actual negatives. It considers both correctly identifying positive "
        "cases and incorrectly predicting positive outcomes; this dashboard reports the larger component gap.",
    ),
]

FAIRNESS_CAVEAT = (
    "These metrics measure different aspects of group performance. They can "
    "disagree with each other, and none of them independently establishes "
    "fairness or bias. Gaps are shown in percentage points (pp), not percent change."
)

LIMITATIONS = [
    "Synthetic demonstration data only; results are not clinical evidence.",
    "Small groups can give unstable estimates; no confidence intervals are computed.",
    "One threshold and one comparison are evaluated at a time; intersectional groups are not examined.",
    "Gap metrics measure different things and do not independently establish fairness or bias.",
    "Records with missing or invalid labels, scores or comparison attributes are excluded from the affected analysis only.",
    "No clinical validation, and no HIPAA, FDA or other regulatory compliance claim is made.",
]
