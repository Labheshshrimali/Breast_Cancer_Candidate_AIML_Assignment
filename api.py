"""Optional FastAPI interface for the saved educational classifier."""

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from predict import InputValidationError, predict


class PredictionRequest(BaseModel):
    values: list[Any]


app = FastAPI(
    title="Breast Cancer Classification API",
    description="Educational inference only; not a clinical diagnosis service.",
)


@app.post("/predict")
def predict_endpoint(request: PredictionRequest) -> dict:
    """Return one prediction after applying the shared CLI validation."""
    try:
        result = predict(request.values)
    except InputValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        **result,
        "note": "Educational tool only; this is not a clinical diagnosis.",
    }
