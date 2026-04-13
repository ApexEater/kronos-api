"""
Pydantic models for API request/response schemas.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Interval(str, Enum):
    ONE_MIN = "1m"
    FIVE_MIN = "5m"
    FIFTEEN_MIN = "15m"
    ONE_HOUR = "1h"
    ONE_DAY = "1d"
    ONE_WEEK = "1wk"


class PredictionType(str, Enum):
    PRICE = "price"
    RETURN = "return"
    VOLATILITY = "volatility"


class PredictionRequest(BaseModel):
    ticker: str = Field(..., description="Stock ticker symbol, e.g. AAPL")
    interval: Interval = Field(default=Interval.ONE_DAY, description="K-line interval")
    lookback: int = Field(default=256, ge=32, le=512, description="Number of historical K-lines to use as context")
    horizon: int = Field(default=30, ge=1, le=120, description="Number of future steps to predict")
    prediction_type: PredictionType = Field(default=PredictionType.PRICE)
    num_rollouts: int = Field(default=20, ge=1, le=100, description="Monte Carlo rollouts for confidence bands")


class KlinePoint(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class PredictionPoint(BaseModel):
    timestamp: str
    value: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class PredictionResponse(BaseModel):
    ticker: str
    interval: str
    prediction_type: str
    historical: list[KlinePoint]
    predictions: list[PredictionPoint]
    metadata: dict = Field(default_factory=dict)


class TickerSearchResult(BaseModel):
    symbol: str
    name: str
    exchange: str


class MarketDataResponse(BaseModel):
    ticker: str
    interval: str
    data: list[KlinePoint]
