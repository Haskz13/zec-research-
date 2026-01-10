"""
Momentum Indicators for ZEC Technical Analysis.

Includes:
- RSI (Relative Strength Index) with smoothed variants
- Stochastic RSI
- MACD (Multiple parameter sets)
- ROC (Rate of Change)
- Williams %R
- CCI (Commodity Channel Index)
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from .base import BaseIndicator, IndicatorResult, IndicatorUtils


class RSI(BaseIndicator):
    """
    Relative Strength Index.

    Measures the speed and magnitude of price changes to identify
    overbought and oversold conditions.

    Signals:
    - Oversold: RSI < 30
    - Overbought: RSI > 70
    - Bullish divergence
    - Bearish divergence
    """

    def __init__(self, params: Dict = None):
        super().__init__("RSI", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 14,
            "overbought": 70,
            "oversold": 30,
            "smoothing": None,  # Optional: "ema", "sma", period
            "smoothing_period": 3
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]
        period = self.params["period"]

        # Calculate price changes
        delta = close.diff()

        # Separate gains and losses
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)

        # Calculate average gain/loss using Wilder's smoothing
        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

        # Calculate RS and RSI
        rs = avg_gain / (avg_loss + 1e-10)  # Avoid division by zero
        rsi = 100 - (100 / (1 + rs))

        # Apply smoothing if requested
        if self.params.get("smoothing"):
            rsi = IndicatorUtils.smooth(
                rsi,
                method=self.params["smoothing"],
                period=self.params["smoothing_period"]
            )

        result_df = pd.DataFrame({
            "rsi": rsi,
            "avg_gain": avg_gain,
            "avg_loss": avg_loss
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "period": period,
                "overbought": self.params["overbought"],
                "oversold": self.params["oversold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        rsi = result.values["rsi"]
        ob = result.metadata["overbought"]
        os = result.metadata["oversold"]

        return {
            "rsi_oversold": rsi < os,
            "rsi_overbought": rsi > ob,
            "rsi_oversold_recovery": IndicatorUtils.crossover(rsi, os),
            "rsi_overbought_rejection": IndicatorUtils.crossunder(rsi, ob),
            "rsi_bullish_momentum": (rsi > 50) & (rsi.shift(1) <= 50),
            "rsi_bearish_momentum": (rsi < 50) & (rsi.shift(1) >= 50)
        }


class StochasticRSI(BaseIndicator):
    """
    Stochastic RSI.

    Applies the Stochastic oscillator formula to RSI values,
    making it more sensitive than standard RSI.

    Signals:
    - %K/%D crossovers in oversold/overbought zones
    - Divergences
    """

    def __init__(self, params: Dict = None):
        super().__init__("StochasticRSI", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "rsi_period": 14,
            "stoch_period": 14,
            "k_period": 3,  # Smoothing for %K
            "d_period": 3,  # Smoothing for %D
            "overbought": 80,
            "oversold": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        # First calculate RSI
        rsi_calc = RSI({"period": self.params["rsi_period"]})
        rsi_result = rsi_calc.calculate(df)
        rsi = rsi_result.values["rsi"]

        stoch_period = self.params["stoch_period"]

        # Apply Stochastic formula to RSI
        rsi_min = rsi.rolling(stoch_period).min()
        rsi_max = rsi.rolling(stoch_period).max()

        stoch_rsi = 100 * (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)

        # Smooth to get %K and %D
        k = stoch_rsi.rolling(self.params["k_period"]).mean()
        d = k.rolling(self.params["d_period"]).mean()

        result_df = pd.DataFrame({
            "stoch_rsi": stoch_rsi,
            "k": k,
            "d": d,
            "rsi": rsi
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "overbought": self.params["overbought"],
                "oversold": self.params["oversold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        k = result.values["k"]
        d = result.values["d"]
        ob = result.metadata["overbought"]
        os = result.metadata["oversold"]

        return {
            "stoch_rsi_oversold": k < os,
            "stoch_rsi_overbought": k > ob,
            "stoch_rsi_bullish_cross": IndicatorUtils.crossover(k, d) & (k < 50),
            "stoch_rsi_bearish_cross": IndicatorUtils.crossunder(k, d) & (k > 50),
            "stoch_rsi_extreme_oversold": k < 10,
            "stoch_rsi_extreme_overbought": k > 90
        }


class MACD(BaseIndicator):
    """
    Moving Average Convergence Divergence.

    Shows relationship between two EMAs of price.

    Signals:
    - MACD line / Signal line crossovers
    - Histogram expansion/contraction
    - Zero line crossovers
    - Divergences
    """

    def __init__(self, params: Dict = None):
        super().__init__("MACD", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "fast_period": 12,
            "slow_period": 26,
            "signal_period": 9
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]
        fast = self.params["fast_period"]
        slow = self.params["slow_period"]
        signal = self.params["signal_period"]

        # Calculate EMAs
        ema_fast = IndicatorUtils.ema(close, fast)
        ema_slow = IndicatorUtils.ema(close, slow)

        # MACD line
        macd_line = ema_fast - ema_slow

        # Signal line
        signal_line = IndicatorUtils.ema(macd_line, signal)

        # Histogram
        histogram = macd_line - signal_line

        result_df = pd.DataFrame({
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram,
            "ema_fast": ema_fast,
            "ema_slow": ema_slow
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "fast_period": fast,
                "slow_period": slow,
                "signal_period": signal
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        macd = result.values["macd"]
        signal = result.values["signal"]
        histogram = result.values["histogram"]

        # Histogram momentum (is it growing or shrinking?)
        hist_momentum = histogram > histogram.shift(1)

        return {
            "macd_bullish_cross": IndicatorUtils.crossover(macd, signal),
            "macd_bearish_cross": IndicatorUtils.crossunder(macd, signal),
            "macd_above_zero": macd > 0,
            "macd_below_zero": macd < 0,
            "macd_zero_cross_up": IndicatorUtils.crossover(macd, 0),
            "macd_zero_cross_down": IndicatorUtils.crossunder(macd, 0),
            "macd_histogram_growing": hist_momentum & (histogram > 0),
            "macd_histogram_shrinking": ~hist_momentum & (histogram > 0),
            "macd_histogram_recovering": hist_momentum & (histogram < 0),
            "macd_histogram_declining": ~hist_momentum & (histogram < 0)
        }


class ROC(BaseIndicator):
    """
    Rate of Change.

    Measures the percentage change in price over a period.

    Signals:
    - Zero line crossovers
    - Extreme values
    - Momentum shifts
    """

    def __init__(self, params: Dict = None):
        super().__init__("ROC", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 12,
            "extreme_threshold": 10  # Percentage
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]
        period = self.params["period"]

        # ROC = ((close - close_n) / close_n) * 100
        roc = ((close - close.shift(period)) / close.shift(period)) * 100

        # Smoothed ROC
        roc_smooth = IndicatorUtils.ema(roc, 3)

        result_df = pd.DataFrame({
            "roc": roc,
            "roc_smooth": roc_smooth
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        roc = result.values["roc"]
        threshold = self.params["extreme_threshold"]

        return {
            "roc_positive": roc > 0,
            "roc_negative": roc < 0,
            "roc_zero_cross_up": IndicatorUtils.crossover(roc, 0),
            "roc_zero_cross_down": IndicatorUtils.crossunder(roc, 0),
            "roc_extreme_bullish": roc > threshold,
            "roc_extreme_bearish": roc < -threshold,
            "roc_accelerating": roc > roc.shift(1),
            "roc_decelerating": roc < roc.shift(1)
        }


class WilliamsR(BaseIndicator):
    """
    Williams %R.

    Momentum indicator similar to Stochastic, but inverted scale.
    Ranges from -100 to 0.

    Signals:
    - Overbought: > -20
    - Oversold: < -80
    """

    def __init__(self, params: Dict = None):
        super().__init__("WilliamsR", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 14,
            "overbought": -20,
            "oversold": -80
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        highest_high = high.rolling(period).max()
        lowest_low = low.rolling(period).min()

        williams_r = -100 * (highest_high - close) / (highest_high - lowest_low + 1e-10)

        result_df = pd.DataFrame({
            "williams_r": williams_r,
            "highest_high": highest_high,
            "lowest_low": lowest_low
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "period": period,
                "overbought": self.params["overbought"],
                "oversold": self.params["oversold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        wr = result.values["williams_r"]
        ob = result.metadata["overbought"]
        os = result.metadata["oversold"]

        return {
            "williams_r_oversold": wr < os,
            "williams_r_overbought": wr > ob,
            "williams_r_oversold_exit": IndicatorUtils.crossover(wr, os),
            "williams_r_overbought_exit": IndicatorUtils.crossunder(wr, ob)
        }


class CCI(BaseIndicator):
    """
    Commodity Channel Index.

    Measures the variation of price from its statistical mean.
    Unbounded oscillator.

    Signals:
    - Overbought: > 100
    - Oversold: < -100
    - Zero line crossovers
    """

    def __init__(self, params: Dict = None):
        super().__init__("CCI", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 20,
            "overbought": 100,
            "oversold": -100,
            "constant": 0.015  # Lambert's constant
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        constant = self.params["constant"]

        # Typical Price
        tp = (df["high"] + df["low"] + df["close"]) / 3

        # SMA of Typical Price
        tp_sma = tp.rolling(period).mean()

        # Mean Deviation
        mean_deviation = tp.rolling(period).apply(
            lambda x: np.mean(np.abs(x - x.mean())),
            raw=True
        )

        # CCI
        cci = (tp - tp_sma) / (constant * mean_deviation + 1e-10)

        result_df = pd.DataFrame({
            "cci": cci,
            "typical_price": tp,
            "tp_sma": tp_sma
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "period": period,
                "overbought": self.params["overbought"],
                "oversold": self.params["oversold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        cci = result.values["cci"]
        ob = result.metadata["overbought"]
        os = result.metadata["oversold"]

        return {
            "cci_oversold": cci < os,
            "cci_overbought": cci > ob,
            "cci_zero_cross_up": IndicatorUtils.crossover(cci, 0),
            "cci_zero_cross_down": IndicatorUtils.crossunder(cci, 0),
            "cci_extreme_bullish": cci > 200,
            "cci_extreme_bearish": cci < -200,
            "cci_bullish_reversal": IndicatorUtils.crossover(cci, os),
            "cci_bearish_reversal": IndicatorUtils.crossunder(cci, ob)
        }


# Factory function to create all momentum indicators
def create_momentum_indicators(
    custom_params: Dict[str, Dict] = None
) -> Dict[str, BaseIndicator]:
    """
    Create instances of all momentum indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    return {
        "rsi": RSI(custom_params.get("rsi")),
        "rsi_smooth": RSI({
            "period": 14,
            "smoothing": "ema",
            "smoothing_period": 3,
            **custom_params.get("rsi_smooth", {})
        }),
        "stochastic_rsi": StochasticRSI(custom_params.get("stochastic_rsi")),
        "macd": MACD(custom_params.get("macd")),
        "macd_fast": MACD({
            "fast_period": 8,
            "slow_period": 17,
            "signal_period": 9,
            **custom_params.get("macd_fast", {})
        }),
        "roc": ROC(custom_params.get("roc")),
        "williams_r": WilliamsR(custom_params.get("williams_r")),
        "cci": CCI(custom_params.get("cci"))
    }
