"""
Base classes and utilities for technical indicators.

Provides a standardized framework for indicator implementation,
testing, and signal generation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np

from ..utils.logger import get_logger

logger = get_logger("indicators")


@dataclass
class IndicatorResult:
    """
    Result of an indicator calculation.

    Attributes:
        values: DataFrame with indicator values
        signals: Dict mapping signal names to signal series
        metadata: Additional information about the calculation
    """
    values: pd.DataFrame
    signals: Dict[str, pd.Series] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SignalStats:
    """
    Statistics for an indicator signal.

    Used for backtesting and validation.
    """
    total_signals: int = 0
    win_rate: float = 0.0
    avg_return: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    p_value: float = 1.0  # Statistical significance vs random


class BaseIndicator(ABC):
    """
    Abstract base class for all technical indicators.

    Subclasses must implement:
    - calculate(): Compute indicator values
    - generate_signals(): Generate trading signals from values

    Optional:
    - validate_params(): Check parameter validity
    - get_default_params(): Return default parameters
    """

    def __init__(self, name: str, params: Dict = None):
        """
        Initialize the indicator.

        Args:
            name: Indicator name for identification
            params: Indicator-specific parameters (merged with defaults)
        """
        self.name = name
        defaults = self.get_default_params()
        if params:
            defaults.update(params)
        self.params = defaults
        self._validate_params()

    def _validate_params(self) -> None:
        """Validate parameters (can be overridden)."""
        pass

    @staticmethod
    def get_default_params() -> Dict:
        """Return default parameters (should be overridden)."""
        return {}

    @abstractmethod
    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Calculate indicator values.

        Args:
            df: OHLCV DataFrame with columns: open, high, low, close, volume

        Returns:
            IndicatorResult with calculated values
        """
        pass

    @abstractmethod
    def generate_signals(
        self,
        result: IndicatorResult
    ) -> Dict[str, pd.Series]:
        """
        Generate trading signals from indicator values.

        Args:
            result: IndicatorResult from calculate()

        Returns:
            Dict mapping signal names to boolean Series
            (True = signal active, False = no signal)
        """
        pass

    def analyze(self, df: pd.DataFrame) -> IndicatorResult:
        """
        Full analysis: calculate values and generate signals.

        Args:
            df: OHLCV DataFrame

        Returns:
            IndicatorResult with values and signals
        """
        result = self.calculate(df)
        result.signals = self.generate_signals(result)
        return result


class IndicatorUtils:
    """Utility functions for indicator calculations."""

    @staticmethod
    def validate_ohlcv(df: pd.DataFrame) -> bool:
        """
        Validate that DataFrame has required OHLCV columns.

        Args:
            df: DataFrame to validate

        Returns:
            True if valid, raises ValueError otherwise
        """
        required = ["open", "high", "low", "close"]
        missing = [col for col in required if col not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        return True

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """
        Calculate Exponential Moving Average.

        Args:
            series: Price series
            period: EMA period

        Returns:
            EMA series
        """
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """
        Calculate Simple Moving Average.

        Args:
            series: Price series
            period: SMA period

        Returns:
            SMA series
        """
        return series.rolling(window=period).mean()

    @staticmethod
    def wma(series: pd.Series, period: int) -> pd.Series:
        """
        Calculate Weighted Moving Average.

        Args:
            series: Price series
            period: WMA period

        Returns:
            WMA series
        """
        weights = np.arange(1, period + 1)
        return series.rolling(period).apply(
            lambda x: np.dot(x, weights) / weights.sum(),
            raw=True
        )

    @staticmethod
    def true_range(df: pd.DataFrame) -> pd.Series:
        """
        Calculate True Range.

        Args:
            df: OHLCV DataFrame

        Returns:
            True Range series
        """
        high_low = df["high"] - df["low"]
        high_close = abs(df["high"] - df["close"].shift(1))
        low_close = abs(df["low"] - df["close"].shift(1))

        return pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Calculate Average True Range.

        Args:
            df: OHLCV DataFrame
            period: ATR period

        Returns:
            ATR series
        """
        tr = IndicatorUtils.true_range(df)
        return tr.rolling(window=period).mean()

    @staticmethod
    def crossover(series1: pd.Series, series2: pd.Series) -> pd.Series:
        """
        Detect crossover (series1 crosses above series2).

        Args:
            series1: First series
            series2: Second series (or scalar)

        Returns:
            Boolean series (True where crossover occurs)
        """
        if isinstance(series2, (int, float)):
            series2 = pd.Series(series2, index=series1.index)

        return (series1 > series2) & (series1.shift(1) <= series2.shift(1))

    @staticmethod
    def crossunder(series1: pd.Series, series2: pd.Series) -> pd.Series:
        """
        Detect crossunder (series1 crosses below series2).

        Args:
            series1: First series
            series2: Second series (or scalar)

        Returns:
            Boolean series (True where crossunder occurs)
        """
        if isinstance(series2, (int, float)):
            series2 = pd.Series(series2, index=series1.index)

        return (series1 < series2) & (series1.shift(1) >= series2.shift(1))

    @staticmethod
    def divergence(
        price: pd.Series,
        indicator: pd.Series,
        lookback: int = 14
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Detect bullish and bearish divergences.

        Bullish divergence: price makes lower low, indicator makes higher low
        Bearish divergence: price makes higher high, indicator makes lower high

        Args:
            price: Price series
            indicator: Indicator series (e.g., RSI)
            lookback: Period to look back for comparison

        Returns:
            Tuple of (bullish_divergence, bearish_divergence) boolean series
        """
        # Find local minima and maxima
        price_min = price.rolling(lookback, center=True).min()
        price_max = price.rolling(lookback, center=True).max()
        ind_min = indicator.rolling(lookback, center=True).min()
        ind_max = indicator.rolling(lookback, center=True).max()

        # Bullish: price lower low, indicator higher low
        bullish = (price == price_min) & (indicator > ind_min.shift(lookback))

        # Bearish: price higher high, indicator lower high
        bearish = (price == price_max) & (indicator < ind_max.shift(lookback))

        return bullish, bearish

    @staticmethod
    def normalize(series: pd.Series, period: int = None) -> pd.Series:
        """
        Normalize series to 0-100 range.

        Args:
            series: Series to normalize
            period: Rolling period (None = all data)

        Returns:
            Normalized series
        """
        if period:
            min_val = series.rolling(period).min()
            max_val = series.rolling(period).max()
        else:
            min_val = series.min()
            max_val = series.max()

        return 100 * (series - min_val) / (max_val - min_val + 1e-10)

    @staticmethod
    def smooth(series: pd.Series, method: str = "ema", period: int = 3) -> pd.Series:
        """
        Smooth a series using specified method.

        Args:
            series: Series to smooth
            method: "ema", "sma", or "wma"
            period: Smoothing period

        Returns:
            Smoothed series
        """
        if method == "ema":
            return IndicatorUtils.ema(series, period)
        elif method == "sma":
            return IndicatorUtils.sma(series, period)
        elif method == "wma":
            return IndicatorUtils.wma(series, period)
        else:
            raise ValueError(f"Unknown smoothing method: {method}")
