"""
Market data endpoints — ticker search and historical K-line data.
"""

from fastapi import APIRouter, HTTPException, Query

from app.models import MarketDataResponse, Interval
from app.services.market_service import search_tickers, fetch_kline_data

router = APIRouter()


@router.get("/search")
async def search(q: str = Query(..., min_length=1, description="Search query for ticker symbol or company name")):
    """Search for US equity tickers by symbol or company name."""
    results = search_tickers(q)
    return results


@router.get("/kline", response_model=MarketDataResponse)
async def get_kline(
    ticker: str = Query(..., description="Stock ticker symbol"),
    interval: Interval = Query(default=Interval.ONE_DAY),
    lookback: int = Query(default=256, ge=32, le=512),
):
    """Fetch historical K-line data for a given ticker."""
    try:
        kline_points, _ = fetch_kline_data(ticker.upper(), interval.value, lookback)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching data: {str(e)}")

    return MarketDataResponse(
        ticker=ticker.upper(),
        interval=interval.value,
        data=kline_points,
    )
