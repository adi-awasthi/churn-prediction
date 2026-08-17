# Release Notes: v0.1.0 (Initial Open-Source Release)

We are thrilled to announce the v0.1.0 release of **ChurnSense AI**!

This release marks the transition from a functional ML prototype into a hardened, open-source-quality production system.

## Highlights
- **Decoupled Architecture**: The machine learning algorithms have been entirely isolated into the `src/` directory, exposing their capabilities strictly through the `PredictionService` and `SHAPExplainer`.
- **FastAPI Integration**: A new REST API layer (`api/`) allows integration with external services with zero risk of breaking the ML code.
- **Explainability First**: SHAP is built into the core pipeline, providing visual waterfall and summary plots to understand exactly *why* a customer is flagged.
- **Production CI/CD Ready**: Integrated `Ruff`, `Black`, `Pyright`, and `Pre-commit` to guarantee code quality going forward.

## Breaking Changes
*(None, this is the initial public release)*

## Known Issues
- The SHAP explainer uses a hardcoded `N=100` background dataset for API initialization speed. This will be moved to the configuration in v0.2.0.
- Streamlit application layout on extremely small mobile screens may overlap slightly.
