
"""API REST FastAPI pour la prédiction du churn."""

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, load_scaler, predict_model


# Chemins des fichiers
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
SCALER_PATH = BASE_DIR / "scaler.joblib"


# Création de l'application
app = FastAPI(
    title="Churn Prediction API",
    description="API de prédiction du churn des clients bancaires.",
    version="1.0.0",
)


# Chargement du modèle et du scaler une seule fois
model = load_model(str(MODEL_PATH))
scaler = load_scaler(str(SCALER_PATH))


# Schéma des données attendues
class CustomerData(BaseModel):
    CreditScore: int = Field(ge=0)
    Gender: int = Field(ge=0, le=1)
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)

    model_config = {"extra": "forbid"}

@app.get("/health")
def health_check():
    """Vérifier l'état de santé de l'API."""

    return {
        "status": "healthy",
        "message": "Churn Prediction API is operational"
    }
@app.get("/")
def home():
    """Vérifier que l'API fonctionne."""
    return {"message": "Churn Prediction API is running"}


@app.post("/predict")
def predict(customer: CustomerData):
    """Prédire si un client risque de quitter la banque."""

    try:
        # Respecter exactement l'ordre des features de l'entraînement
        features = [
            customer.CreditScore,
            customer.Gender,
            customer.Age,
            customer.Tenure,
            customer.Balance,
            customer.NumOfProducts,
            customer.HasCrCard,
            customer.IsActiveMember,
            customer.EstimatedSalary,
        ]

        # Réutiliser la fonction de prédiction du projet
        predictions = predict_model(
            model,
            scaler,
            np.array([features]),
        )

        prediction = int(predictions[0])

        return {
            "prediction": prediction,
            "churn": bool(prediction),
            "message": (
                "Le client risque de quitter la banque."
                if prediction == 1
                else "Le client ne risque pas de quitter la banque."
            ),
        }

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Erreur interne pendant la prédiction.",
        ) from exc
