"""Main training pipeline for ChurnSense AI.

Workflow:
    1. Load dataset
    2. Clean and preprocess data
    3. Split data into training and testing sets
    4. Build preprocessing pipeline
    5. Train all machine learning models
    6. Evaluate and compare model performance
    7. Save best model and generate reports
"""

import logging

from sklearn.model_selection import train_test_split

from src.analysis.eda_report import EDAReportGenerator
from src.data.loader import load_data
from src.data.pipeline import get_preprocessing_pipeline
from src.data.preprocess import DataPreprocessor
from src.models.evaluate import ModelEvaluator
from src.models.save import ModelPersistence
from src.models.train import ModelTrainer
from src.utils.config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Execute the complete model training pipeline."""
    setup_logging()

    logger.info("=" * 60)
    logger.info("        ChurnSense AI - Training Pipeline")
    logger.info("=" * 60)

    # -------------------------------------------------------
    # 1. Load Dataset
    # -------------------------------------------------------

    logger.info("[1/7] Loading dataset...")

    df = load_data()

    logger.info("Dataset Shape : %s", df.shape)

    # -------------------------------------------------------
    # 2. Data Preprocessing
    # -------------------------------------------------------

    logger.info("[2/7] Cleaning dataset...")

    preprocessor = DataPreprocessor()

    df = preprocessor.preprocess(df)

    logger.info("Clean Dataset Shape : %s", df.shape)

    # Generate EDA Reports
    eda_generator = EDAReportGenerator()
    eda_generator.generate_all(df)

    # -------------------------------------------------------
    # 3. Split Features and Target
    # -------------------------------------------------------

    logger.info("[3/7] Splitting features and target...")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info("Training Samples : %d", len(X_train))
    logger.info("Testing Samples  : %d", len(X_test))

    # -------------------------------------------------------
    # 4. Build Preprocessing Pipeline
    # -------------------------------------------------------

    logger.info("[4/7] Building preprocessing pipeline...")

    preprocessing_pipeline = get_preprocessing_pipeline()

    # -------------------------------------------------------
    # 5. Train Models
    # -------------------------------------------------------

    logger.info("[5/7] Training models...")

    trainer = ModelTrainer(preprocessing_pipeline)

    trained_models = trainer.train_all_models(
        X_train,
        y_train,
    )

    # -------------------------------------------------------
    # 6. Evaluate Models
    # -------------------------------------------------------

    logger.info("[6/7] Evaluating models...")

    evaluator = ModelEvaluator()

    results = evaluator.evaluate_all_models(
        trained_models,
        X_test,
        y_test,
    )

    logger.info(
        "\nModel Comparison\n%s\n%s",
        "-" * 60,
        results.sort_values(by="ROC AUC", ascending=False).to_string(index=False),
    )

    # -------------------------------------------------------
    # 7. Save Best Model & Reports
    # -------------------------------------------------------

    logger.info("[7/7] Saving best model and reports...")

    best = evaluator.get_best_model(results)
    best_name: str = str(best["Model"])
    best_pipeline = trained_models[best_name]

    logger.info("Best model: %s (ROC AUC = %.4f)", best_name, float(best["ROC AUC"]))

    persistence = ModelPersistence()

    persistence.save_model(best_pipeline, best_name)
    persistence.save_metrics(results)
    persistence.save_best_model_summary(best)

    # Save Visual Evaluation Artifacts
    evaluator.save_evaluation_plots(best_pipeline, X_test, y_test)

    # Generate Global SHAP artifacts
    logger.info("Generating global SHAP artifacts...")
    from src.models.explain import SHAPExplainer

    try:
        explainer = SHAPExplainer()
        # Subsample background data to speed up SHAP generation during training
        explainer.fit_background(
            X_train.sample(min(100, len(X_train)), random_state=42)
        )
        explainer.generate_summary_plot()
        explainer.generate_bar_plot()
        explainer.get_global_feature_importance()
    except Exception as exc:  # pragma: no cover
        logger.warning(
            "Failed to generate global SHAP artifacts during training: %s", exc
        )

    # -------------------------------------------------------
    # Summary
    # -------------------------------------------------------

    logger.info("Training completed successfully!")

    for model_name in trained_models:
        logger.info("  ✓ %s", model_name)

    logger.info("Pipeline execution finished.")


if __name__ == "__main__":
    main()
