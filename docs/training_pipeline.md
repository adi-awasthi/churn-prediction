# Training Pipeline

The training pipeline in `src/train_pipeline.py` orchestrates the entire model building process.

## Flow
1. **Data Loading**: Loads the raw dataset from `data/raw/` using `src.data.loader`.
2. **Preprocessing**: The `DataPreprocessor` handles domain-specific cleaning (e.g., dropping empty values, fixing data types).
3. **Splitting**: Stratified splitting into 80/20 train/test sets.
4. **ColumnTransformer**: Instantiates the sklearn preprocessing pipeline (imputation, scaling, encoding) from `src.data.pipeline`.
5. **Training**: The `ModelTrainer` iterates through `Logistic Regression`, `Decision Tree`, `Random Forest`, and `XGBoost`, fitting each inside a complete `Pipeline`.
6. **Evaluation**: Computes accuracy, precision, recall, F1, and ROC AUC for all models. Selects the best model based on ROC AUC.
7. **Persistence**: Saves the best pipeline as `best_model.joblib` and generates visual artifacts (`confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`) and SHAP plots (`shap_summary.png`, `shap_feature_importance.png`, `global_feature_importance.csv`).
