"""
Kronos Web API — FastAPI backend for serving Kronos financial predictions.
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import predictions, market_data
from app.services.kronos_service import KronosService

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Kronos model on startup, release on shutdown."""
    kronos = KronosService()
    await kronos.load_model()
    app.state.kronos = kronos
    yield
    # Cleanup
    del app.state.kronos


app = FastAPI(
    title="Kronos Predictions API",
    description="Web API for Kronos financial K-line foundation model predictions",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the frontend origin
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(market_data.router, prefix="/api/market", tags=["Market Data"])
app.include_router(predictions.router, prefix="/api/predict", tags=["Predictions"])


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "model_loaded": hasattr(app.state, "kronos")}
