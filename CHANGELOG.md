# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-08-03

### Added
- **Machine Learning Pipeline**: Complete `src.train_pipeline` for data loading, preprocessing, model training, and evaluation.
- **Explainable AI**: Integration with SHAP (`src.models.explain`) for global and local explainability.
- **REST API**: FastAPI implementation (`api/`) featuring strict Pydantic V2 validation, dependency injection, and comprehensive error handling.
- **Frontend Dashboard**: Streamlit interface (`app/`) for interactive churn prediction and performance visualization.
- **Project Configuration**: `pyproject.toml` with Ruff, Black, and Pyright integration.
- **Testing**: Pytest suite covering 92% of the backend (`tests/`).
- **Developer Experience**: `Makefile`, `pre-commit`, and comprehensive documentation in `docs/`.

### Changed
- Refactored legacy preprocessing scripts into the robust `DataPreprocessor` and `get_preprocessing_pipeline` classes.
- Decoupled `sklearn` completely from the API and Frontend layers.
