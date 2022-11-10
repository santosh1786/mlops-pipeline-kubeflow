"""Model serving API."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="ML Model API", version="1.0.0")


class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: float
    probability: float | None = None


model = None


@app.on_event("startup")
async def load_model():
    global model
    try:
        model = joblib.load("models/model.joblib")
    except FileNotFoundError:
        print("Warning: No model found. Train a model first.")


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    features = np.array(request.features).reshape(1, -1)
    prediction = float(model.predict(features)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(features).max())
    return PredictionResponse(prediction=prediction, probability=probability)


@app.get("/health")
async def health():
    return {"status": "healthy", "model_loaded": model is not None}
