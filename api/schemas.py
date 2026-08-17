from typing import Literal

from pydantic import BaseModel, Field


class CustomerData(BaseModel):
    """Pydantic schema for strict validation of incoming customer records."""

    gender: Literal["Female", "Male"] = Field(..., description="Customer's gender")
    SeniorCitizen: Literal[0, 1] = Field(
        ..., description="Whether the customer is a senior citizen (1) or not (0)"
    )
    Partner: Literal["No", "Yes"] = Field(
        ..., description="Whether the customer has a partner or not"
    )
    Dependents: Literal["No", "Yes"] = Field(
        ..., description="Whether the customer has dependents or not"
    )
    tenure: int = Field(
        ...,
        ge=0,
        description="Number of months the customer has stayed with the company",
    )
    PhoneService: Literal["No", "Yes"] = Field(
        ..., description="Whether the customer has a phone service or not"
    )
    MultipleLines: Literal["No", "Yes", "No phone service"] = Field(
        ..., description="Whether the customer has multiple lines or not"
    )
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(
        ..., description="Customer's internet service provider"
    )
    OnlineSecurity: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has online security or not"
    )
    OnlineBackup: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has online backup or not"
    )
    DeviceProtection: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has device protection or not"
    )
    TechSupport: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has tech support or not"
    )
    StreamingTV: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has streaming TV or not"
    )
    StreamingMovies: Literal["No", "Yes", "No internet service"] = Field(
        ..., description="Whether the customer has streaming movies or not"
    )
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., description="The contract term of the customer"
    )
    PaperlessBilling: Literal["No", "Yes"] = Field(
        ..., description="Whether the customer has paperless billing or not"
    )
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="The customer's payment method")
    MonthlyCharges: float = Field(
        ..., ge=0.0, description="The amount charged to the customer monthly"
    )
    TotalCharges: float = Field(
        ..., ge=0.0, description="The total amount charged to the customer"
    )


class PredictionResponse(BaseModel):
    """Schema for prediction output."""

    prediction: int = Field(
        ..., description="Predicted class (0 for No Churn, 1 for Churn)"
    )
    label: str = Field(..., description="Human-readable prediction label")
    probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of churn (class 1)"
    )


class ExplanationResponse(BaseModel):
    """Schema for SHAP explanation output."""

    prediction: int = Field(..., description="Predicted class (0 or 1)")
    probability: float = Field(..., description="Probability of churn")
    top_positive_features: list[dict] = Field(
        ..., description="Features that push the model towards predicting churn"
    )
    top_negative_features: list[dict] = Field(
        ..., description="Features that push the model towards predicting no churn"
    )


class HealthResponse(BaseModel):
    """Schema for health check."""

    status: str
    model_loaded: bool


class RootResponse(BaseModel):
    """Schema for root endpoint."""

    project: str
    status: str
    version: str
