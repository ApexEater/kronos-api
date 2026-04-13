"""
Prediction endpoints — runs Kronos model inference on market data.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from app.models import PredictionRequest, PredictionResponse, PredictionPoint, PredictionType
from app.services.market_service import fetch_kline_data

router = APIRouter()

# Approximate interval durations for generating future timestamps
INTERVAL_DELTAS = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
    "1wk": timedelta(weeks=1),
}


@router.post("/", response_model=PredictionResponse)
async def predict(request: Request, body: PredictionRequest):
    """
    Run a Kronos prediction for the given ticker, interval, and prediction type.
    Returns historical data plus predicted values with confidence bands.
    """
    kronos = request.app.state.kronos

    # Fetch historical data
    try:
        kline_points, ohlcva = fetch_kline_data(
            body.ticker.upper(), body.interval.value, body.lookback
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching market data: {str(e)}")

    # Run the appropriate prediction
    try:
        if body.prediction_type == PredictionType.PRICE:
            result = kronos.predict_price(ohlcva, body.horizon, body.num_rollouts)
        elif body.prediction_type == PredictionType.RETURN:
            result = kronos.predict_returns(ohlcva, body.horizon, body.num_rollouts)
        elif body.prediction_type == PredictionType.VOLATILITY:
            result = kronos.predict_volatility(ohlcva, body.horizon, body.num_rollouts)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown prediction type: {body.prediction_type}")
    except NotImplementedError:
        raise HTTPException(
            status_code=501,
            detail="Kronos model not yet wired up. Update kronos_service.py with your model loading code."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

    # Generate future timestamps
    last_ts = kline_points[-1].timestamp
    try:
        last_dt = pd.Timestamp(last_ts)
    except Exception:
        last_dt = datetime.now()

    delta = INTERVAL_DELTAS.get(body.interval.value, timedelta(days=1))

    predictions = []
    for i in range(body.horizon):
        future_dt = last_dt + delta * (i + 1)
        predictions.append(PredictionPoint(
            timestamp=future_dt.isoformat(),
            value=round(result["mean"][i], 6),
            lower_bound=round(result["lower"][i], 6),
            upper_bound=round(result["upper"][i], 6),
        ))

    return PredictionResponse(
        ticker=body.ticker.upper(),
        interval=body.interval.value,
        prediction_type=body.prediction_type.value,
        historical=kline_points,
        predictions=predictions,
        metadata={
            "model_mode": "demo" if kronos.model == "demo" else "kronos",
            "num_rollouts": body.num_rollouts,
            "lookback": body.lookback,
        },
    )
