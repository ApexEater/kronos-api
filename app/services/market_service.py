"""
Market data service — fetches historical K-line data via yfinance.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import yfinance as yf

from app.models import Interval, KlinePoint

logger = logging.getLogger(__name__)

# Map our intervals to yfinance period/interval params
INTERVAL_TO_PERIOD = {
    "1m": "7d",
    "5m": "60d",
    "15m": "60d",
    "1h": "730d",
    "1d": "2y",
    "1wk": "5y",
}

# Common US equities for search suggestions
POPULAR_TICKERS = [
    {"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "exchange": "NASDAQ"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "exchange": "NASDAQ"},
    {"symbol": "AMZN", "name": "Amazon.com Inc.", "exchange": "NASDAQ"},
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "exchange": "NASDAQ"},
    {"symbol": "META", "name": "Meta Platforms Inc.", "exchange": "NASDAQ"},
    {"symbol": "TSLA", "name": "Tesla Inc.", "exchange": "NASDAQ"},
    {"symbol": "JPM", "name": "JPMorgan Chase & Co.", "exchange": "NYSE"},
    {"symbol": "V", "name": "Visa Inc.", "exchange": "NYSE"},
    {"symbol": "JNJ", "name": "Johnson & Johnson", "exchange": "NYSE"},
    {"symbol": "WMT", "name": "Walmart Inc.", "exchange": "NYSE"},
    {"symbol": "UNH", "name": "UnitedHealth Group Inc.", "exchange": "NYSE"},
    {"symbol": "MA", "name": "Mastercard Inc.", "exchange": "NYSE"},
    {"symbol": "PG", "name": "Procter & Gamble Co.", "exchange": "NYSE"},
    {"symbol": "HD", "name": "Home Depot Inc.", "exchange": "NYSE"},
    {"symbol": "DIS", "name": "The Walt Disney Company", "exchange": "NYSE"},
    {"symbol": "BAC", "name": "Bank of America Corp.", "exchange": "NYSE"},
    {"symbol": "XOM", "name": "Exxon Mobil Corporation", "exchange": "NYSE"},
    {"symbol": "KO", "name": "The Coca-Cola Company", "exchange": "NYSE"},
    {"symbol": "PFE", "name": "Pfizer Inc.", "exchange": "NYSE"},
    {"symbol": "NFLX", "name": "Netflix Inc.", "exchange": "NASDAQ"},
    {"symbol": "AMD", "name": "Advanced Micro Devices", "exchange": "NASDAQ"},
    {"symbol": "INTC", "name": "Intel Corporation", "exchange": "NASDAQ"},
    {"symbol": "CRM", "name": "Salesforce Inc.", "exchange": "NYSE"},
    {"symbol": "SPY", "name": "SPDR S&P 500 ETF Trust", "exchange": "NYSE"},
    {"symbol": "QQQ", "name": "Invesco QQQ Trust", "exchange": "NASDAQ"},
]


def search_tickers(query: str) -> list[dict]:
    """Search for tickers matching the query string."""
    query_lower = query.lower()
    results = [
        t for t in POPULAR_TICKERS
        if query_lower in t["symbol"].lower() or query_lower in t["name"].lower()
    ]
    return results[:10]


def fetch_kline_data(ticker: str, interval: str, lookback: int = 256) -> tuple[list[KlinePoint], np.ndarray]:
    """
    Fetch historical K-line (OHLCVA) data for a ticker.

    Returns:
        tuple of (list of KlinePoint for API response, numpy array of shape (T, 6) for model input)
    """
    period = INTERVAL_TO_PERIOD.get(interval, "1y")

    logger.info(f"Fetching {ticker} data: interval={interval}, period={period}")
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(f"No data found for ticker {ticker}")

    # Take the last `lookback` rows
    df = df.tail(lookback)

    kline_points = []
    for idx, row in df.iterrows():
        ts = idx.isoformat() if hasattr(idx, "isoformat") else str(idx)
        kline_points.append(KlinePoint(
            timestamp=ts,
            open=round(float(row["Open"]), 4),
            high=round(float(row["High"]), 4),
            low=round(float(row["Low"]), 4),
            close=round(float(row["Close"]), 4),
            volume=float(row["Volume"]),
        ))

    # Build OHLCVA numpy array for model input
    # Amount ≈ Close * Volume (approximation since yfinance doesn't provide Amount directly)
    ohlcva = np.column_stack([
        df["Open"].values,
        df["High"].values,
        df["Low"].values,
        df["Close"].values,
        df["Volume"].values,
        df["Close"].values * df["Volume"].values,  # Amount approximation
    ])

    return kline_points, ohlcva
