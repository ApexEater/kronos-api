"""
Kronos model service — loads the model and runs inference.
Uses the official Kronos API from https://github.com/shiyu-coder/Kronos
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)


class KronosService:
    """
    Manages loading and inference for the Kronos K-line foundation model.
    """

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.predictor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_size = os.getenv("KRONOS_MODEL_SIZE", "base")

    async def load_model(self):
        """Load the Kronos model and tokenizer from HuggingFace."""
        logger.info(f"Loading Kronos {self.model_size} on {self.device}...")

        try:
            import sys
            # Add the cloned Kronos repo to the Python path
            kronos_repo = os.path.join(os.path.dirname(__file__), "..", "..", "kronos-repo")
            kronos_repo = os.path.abspath(kronos_repo)
            if kronos_repo not in sys.path:
                sys.path.insert(0, kronos_repo)

            from model import Kronos, KronosTokenizer, KronosPredictor

            tokenizer_id = f"NeoQuasar/Kronos-Tokenizer-{self.model_size}"
            model_id = f"NeoQuasar/Kronos-{self.model_size}"

            logger.info(f"Downloading tokenizer from {tokenizer_id}...")
            self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
            logger.info(f"Downloading model from {model_id}...")
            self.model = Kronos.from_pretrained(model_id)
            self.predictor = KronosPredictor(
                self.model, self.tokenizer,
                device=self.device, max_context=512
            )
            logger.info("Kronos model loaded successfully!")

        except ImportError as e:
            logger.warning(
                f"Could not import Kronos: {e}\n"
                "Make sure you cloned the repo: git clone https://github.com/shiyu-coder/Kronos.git kronos-repo\n"
                "Falling back to demo mode."
            )
            self.model = "demo"
        except Exception as e:
            logger.error(f"Failed to load Kronos model: {e}")
            logger.info("Falling back to demo mode.")
            self.model = "demo"

    def _run_kronos_prediction(
        self,
        ohlcva: np.ndarray,
        horizon: int,
        num_rollouts: int,
        target_col: str = "close",
    ) -> dict:
        """
        Run the real Kronos model for multiple rollouts.

        Args:
            ohlcva: array of shape (T, 6) — [Open, High, Low, Close, Volume, Amount]
            horizon: steps to predict
            num_rollouts: Monte Carlo rollouts
            target_col: which column to extract from predictions

        Returns:
            dict with mean, lower, upper arrays
        """
        # Build the input DataFrame that Kronos expects
        col_map = {"close": 3, "open": 0, "high": 1, "low": 2}
        target_idx = col_map.get(target_col, 3)

        # Create historical timestamps (Kronos needs these)
        hist_timestamps = pd.date_range(end=pd.Timestamp.now(), periods=len(ohlcva), freq="D")
        future_timestamps = pd.date_range(start=hist_timestamps[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")

        df = pd.DataFrame({
            "timestamp": hist_timestamps,
            "open": ohlcva[:, 0],
            "high": ohlcva[:, 1],
            "low": ohlcva[:, 2],
            "close": ohlcva[:, 3],
            "volume": ohlcva[:, 4],
            "amount": ohlcva[:, 5],
        })

        all_rollouts = []
        for _ in range(num_rollouts):
            try:
                result = self.predictor.predict(
                    df, x_timestamp=hist_timestamps, y_timestamp=future_timestamps
                )
                # Extract the target column from predictions
                if hasattr(result, target_col):
                    predicted_values = getattr(result, target_col).values
                elif isinstance(result, pd.DataFrame) and target_col in result.columns:
                    predicted_values = result[target_col].values
                else:
                    # Fallback: try to get close prices from whatever format is returned
                    predicted_values = np.array(result)[:, target_idx] if hasattr(result, '__getitem__') else np.zeros(horizon)

                all_rollouts.append(predicted_values[:horizon])
            except Exception as e:
                logger.warning(f"Rollout failed: {e}")
                continue

        if len(all_rollouts) == 0:
            raise RuntimeError("All Kronos rollouts failed")

        rollouts = np.array(all_rollouts)
        return {
            "mean": np.mean(rollouts, axis=0).tolist(),
            "lower": np.percentile(rollouts, 10, axis=0).tolist(),
            "upper": np.percentile(rollouts, 90, axis=0).tolist(),
        }

    def predict_price(self, ohlcva: np.ndarray, horizon: int = 30, num_rollouts: int = 20) -> dict:
        """Predict future close prices."""
        if self.model == "demo":
            return self._demo_price_prediction(ohlcva, horizon, num_rollouts)
        return self._run_kronos_prediction(ohlcva, horizon, num_rollouts, target_col="close")

    def predict_returns(self, ohlcva: np.ndarray, horizon: int = 30, num_rollouts: int = 20) -> dict:
        """Predict future returns derived from predicted close prices."""
        if self.model == "demo":
            return self._demo_return_prediction(ohlcva, horizon, num_rollouts)

        # Get price predictions, then convert to returns
        price_result = self._run_kronos_prediction(ohlcva, horizon, num_rollouts, target_col="close")
        last_close = ohlcva[-1, 3]

        # Convert mean prices to returns
        prices = [last_close] + price_result["mean"]
        returns_mean = [(prices[i+1] - prices[i]) / prices[i] for i in range(len(prices)-1)]

        prices_lower = [last_close] + price_result["lower"]
        returns_lower = [(prices_lower[i+1] - prices_lower[i]) / prices_lower[i] for i in range(len(prices_lower)-1)]

        prices_upper = [last_close] + price_result["upper"]
        returns_upper = [(prices_upper[i+1] - prices_upper[i]) / prices_upper[i] for i in range(len(prices_upper)-1)]

        return {"mean": returns_mean, "lower": returns_lower, "upper": returns_upper}

    def predict_volatility(self, ohlcva: np.ndarray, horizon: int = 30, num_rollouts: int = 20) -> dict:
        """Predict future volatility derived from predicted price dispersion."""
        if self.model == "demo":
            return self._demo_volatility_prediction(ohlcva, horizon, num_rollouts)

        # Use the spread across rollouts as a volatility estimate
        price_result = self._run_kronos_prediction(ohlcva, horizon, num_rollouts, target_col="close")
        mean_prices = np.array(price_result["mean"])
        upper_prices = np.array(price_result["upper"])

        # Implied volatility from the confidence band width
        vol_estimate = (upper_prices - mean_prices) / mean_prices
        vol_lower = vol_estimate * 0.7
        vol_upper = vol_estimate * 1.3

        return {
            "mean": vol_estimate.tolist(),
            "lower": vol_lower.tolist(),
            "upper": vol_upper.tolist(),
        }

    # ------------------------------------------------------------------
    # Demo mode fallbacks (used when Kronos package isn't installed)
    # ------------------------------------------------------------------

    def _demo_price_prediction(self, ohlcva: np.ndarray, horizon: int, num_rollouts: int) -> dict:
        closes = ohlcva[:, 3]
        last_price = closes[-1]
        daily_returns = np.diff(np.log(closes))
        mu = np.mean(daily_returns)
        sigma = np.std(daily_returns)

        rollouts = []
        for _ in range(num_rollouts):
            shocks = np.random.normal(mu, sigma, horizon)
            path = last_price * np.exp(np.cumsum(shocks))
            rollouts.append(path)

        rollouts = np.array(rollouts)
        return {
            "mean": np.mean(rollouts, axis=0).tolist(),
            "lower": np.percentile(rollouts, 10, axis=0).tolist(),
            "upper": np.percentile(rollouts, 90, axis=0).tolist(),
        }

    def _demo_return_prediction(self, ohlcva: np.ndarray, horizon: int, num_rollouts: int) -> dict:
        closes = ohlcva[:, 3]
        daily_returns = np.diff(np.log(closes))
        mu = np.mean(daily_returns)
        sigma = np.std(daily_returns)

        rollouts = []
        for _ in range(num_rollouts):
            returns = np.random.normal(mu, sigma, horizon)
            rollouts.append(returns)

        rollouts = np.array(rollouts)
        return {
            "mean": np.mean(rollouts, axis=0).tolist(),
            "lower": np.percentile(rollouts, 10, axis=0).tolist(),
            "upper": np.percentile(rollouts, 90, axis=0).tolist(),
        }

    def _demo_volatility_prediction(self, ohlcva: np.ndarray, horizon: int, num_rollouts: int) -> dict:
        closes = ohlcva[:, 3]
        daily_returns = np.diff(np.log(closes))
        hist_vol = np.std(daily_returns)

        rollouts = []
        for _ in range(num_rollouts):
            vols = [hist_vol]
            for _ in range(horizon - 1):
                next_vol = 0.9 * vols[-1] + 0.1 * hist_vol + np.random.normal(0, hist_vol * 0.1)
                vols.append(max(next_vol, 0.001))
            rollouts.append(vols)

        rollouts = np.array(rollouts)
        return {
            "mean": np.mean(rollouts, axis=0).tolist(),
            "lower": np.percentile(rollouts, 10, axis=0).tolist(),
            "upper": np.percentile(rollouts, 90, axis=0).tolist(),
        }
