"""Centralized path definitions for ChurnSense AI.

Provides absolute path constants to ensure robust file access
regardless of the current working directory of the caller.
"""

from pathlib import Path

# Project root: two levels up from this file (src/utils/paths.py -> project root)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Directories
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# Specific Files
DEFAULT_DATA_PATH: Path = DATA_DIR / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
METRICS_CSV_PATH: Path = REPORTS_DIR / "model_metrics.csv"
SUMMARY_PATH: Path = REPORTS_DIR / "best_model_summary.md"

# SHAP Explanations
SHAP_SUMMARY_PATH: Path = REPORTS_DIR / "shap_summary.png"
SHAP_BAR_PATH: Path = REPORTS_DIR / "shap_feature_importance.png"
SHAP_WATERFALL_PATH: Path = REPORTS_DIR / "shap_waterfall.png"
GLOBAL_IMPORTANCE_CSV_PATH: Path = REPORTS_DIR / "global_feature_importance.csv"
