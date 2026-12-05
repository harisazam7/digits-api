"""FastAPI service that classifies 8x8 handwritten digits."""

from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Digits classifier", version="1.0.0")


class Image(BaseModel):
    pixels: list[float] = Field(
        ...,
        min_length=64,
        max_length=64,
        description="64 pixel values (8x8 image, row by row), each between 0 and 16",
    )


class Prediction(BaseModel):
    digit: int
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(image: Image) -> Prediction:
    x = np.clip(np.asarray(image.pixels, dtype=float), 0, 16).reshape(1, -1)
    proba = model.predict_proba(x)[0]
    return Prediction(
        digit=int(model.classes_[proba.argmax()]),
        probabilities={
            str(c): round(float(p), 4) for c, p in zip(model.classes_, proba, strict=True)
        },
    )
