"""Prototype scoring service. Run:  uvicorn src.api:app --host 127.0.0.1 --port 8000"""
from __future__ import annotations

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.scoring import load_artifact, score_frame


class CustomerFeatures(BaseModel):
    """Primary-model inputs only (month 1-9 aggregates). Unknown fields - including Status,
    Customer Value and Age - are rejected."""

    model_config = ConfigDict(extra="forbid", strict=True)

    call_failure: int = Field(ge=0, title="Call Failure")
    complains: int = Field(ge=0, le=1, title="Complains")
    subscription_length: int = Field(ge=0, title="Subscription Length")
    charge_amount: int = Field(ge=0, le=10, title="Charge Amount")
    seconds_of_use: int = Field(ge=0, title="Seconds of Use")
    frequency_of_use: int = Field(ge=0, title="Frequency of use")
    frequency_of_sms: int = Field(ge=0, title="Frequency of SMS")
    distinct_called_numbers: int = Field(ge=0, title="Distinct Called Numbers")
    age_group: int = Field(ge=1, le=5, title="Age Group")
    tariff_plan: int = Field(ge=1, le=2, title="Tariff Plan")

    def to_frame(self) -> pd.DataFrame:
        titles = {name: f.title for name, f in type(self).model_fields.items()}
        return pd.DataFrame([{titles[k]: v for k, v in self.model_dump().items()}])


class Prediction(BaseModel):
    """`churn_score` is a calibrated ranking score, not a probability of churn."""

    churn_score: float
    score_type: str
    predicted_label: int
    operating_threshold: float
    operating_rule: str
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = load_artifact()
    yield


app = FastAPI(title="Churn-risk prototype scoring service", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model_version": request.app.state.artifact["metadata"]["model_version"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: CustomerFeatures, request: Request) -> Prediction:
    art = request.app.state.artifact
    meta = art["metadata"]
    out = score_frame(art, customer.to_frame()).iloc[0]
    return Prediction(churn_score=float(out["churn_score"]), score_type=meta["score_type"],
                      predicted_label=int(out["predicted_label"]),
                      operating_threshold=meta["operating_rule"]["threshold"],
                      operating_rule=meta["operating_rule"]["description"], model_version=meta["model_version"])
