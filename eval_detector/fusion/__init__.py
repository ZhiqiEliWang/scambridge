"""Provenance/entity layer + ScamBridge content layer + calibrated late fusion."""

from eval_detector.fusion.features import (
    DEFAULT_BRAND_DOMAINS,
    LIVENESS_DEPENDENT,
    build_feature_frame,
    extract_urls,
    frozen_metadata_features,
    message_features,
)
from eval_detector.fusion.late_fusion import (
    LateFusion,
    ProbabilityCalibrator,
    TemperatureScaler,
    out_of_fold_scores,
    unweighted_average,
)
from eval_detector.fusion.metrics import (
    complementarity_table,
    confound_audit,
    evaluate_arm,
    expected_calibration_error,
    mcnemar_test,
    paired_bootstrap_ci,
    recall_at_fpr,
    stratified_report,
)

__all__ = [
    "DEFAULT_BRAND_DOMAINS",
    "LIVENESS_DEPENDENT",
    "LateFusion",
    "ProbabilityCalibrator",
    "TemperatureScaler",
    "build_feature_frame",
    "complementarity_table",
    "confound_audit",
    "evaluate_arm",
    "expected_calibration_error",
    "extract_urls",
    "frozen_metadata_features",
    "mcnemar_test",
    "message_features",
    "out_of_fold_scores",
    "paired_bootstrap_ci",
    "recall_at_fpr",
    "stratified_report",
    "unweighted_average",
]
