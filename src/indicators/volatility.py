"""
Volatility Indicators for ZEC Technical Analysis.

Includes:
- Bollinger Bands (with %B and Bandwidth)
- ATR (Average True Range)
- Keltner Channels
- Historical Volatility
- Volatility Ratio
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from .base import BaseIndicator, IndicatorResult, IndicatorUtils


class BollingerBands(BaseIndicator):
    """
    Bollinger Bands.

    Volatility bands placed above and below a moving average.
    Band width expands with volatility and contracts during consolidation.

    Additional calculations:
    - %B: Where price is relative to bands (0 = lower, 1 = upper)
    - Bandwidth: Width of bands as percentage of middle band
    """

    def __init__(self, params: Dict = None):
        super().__init__("BollingerBands", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 20,
            "std_dev": 2.0,
            "ma_type": "sma"  # "sma" or "ema"
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        std_mult = self.params["std_dev"]
        close = df["close"]

        # Middle band (moving average)
        if self.params["ma_type"] == "ema":
            middle = IndicatorUtils.ema(close, period)
        else:
            middle = IndicatorUtils.sma(close, period)

        # Standard deviation
        std = close.rolling(period).std()

        # Upper and lower bands
        upper = middle + (std_mult * std)
        lower = middle - (std_mult * std)

        # %B: Position within bands (0 = at lower, 1 = at upper)
        percent_b = (close - lower) / (upper - lower + 1e-10)

        # Bandwidth: Width as percentage of middle band
        bandwidth = ((upper - lower) / middle) * 100

        result_df = pd.DataFrame({
            "upper": upper,
            "middle": middle,
            "lower": lower,
            "percent_b": percent_b,
            "bandwidth": bandwidth,
            "std": std
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "period": period,
                "std_dev": std_mult,
                "close": close
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]

        upper = df["upper"]
        lower = df["lower"]
        middle = df["middle"]
        percent_b = df["percent_b"]
        bandwidth = df["bandwidth"]

        # Bandwidth percentile (for squeeze detection)
        bw_percentile = bandwidth.rolling(100).apply(
            lambda x: (x.iloc[-1] > x).sum() / len(x) * 100,
            raw=False
        )

        return {
            # Band touches
            "bb_touch_upper": close >= upper,
            "bb_touch_lower": close <= lower,
            "bb_above_upper": close > upper,
            "bb_below_lower": close < lower,

            # Mean reversion signals
            "bb_price_above_middle": close > middle,
            "bb_price_below_middle": close < middle,

            # %B based signals
            "bb_oversold": percent_b < 0,
            "bb_overbought": percent_b > 1,
            "bb_extreme_oversold": percent_b < -0.2,
            "bb_extreme_overbought": percent_b > 1.2,

            # Squeeze (low volatility)
            "bb_squeeze": bw_percentile < 20,
            "bb_expansion": bw_percentile > 80,

            # Breakouts
            "bb_breakout_up": IndicatorUtils.crossover(close, upper),
            "bb_breakout_down": IndicatorUtils.crossunder(close, lower),

            # Walk the band
            "bb_walking_upper": (close > upper.shift(1)) & (close.shift(1) > upper.shift(2)),
            "bb_walking_lower": (close < lower.shift(1)) & (close.shift(1) < lower.shift(2))
        }


class ATRIndicator(BaseIndicator):
    """
    Average True Range.

    Measures market volatility by decomposing the entire range
    of an asset price for that period.

    Can be used for:
    - Position sizing
    - Stop loss placement
    - Volatility filtering
    """

    def __init__(self, params: Dict = None):
        super().__init__("ATR", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 14,
            "smoothing": "wilder"  # "wilder", "ema", or "sma"
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        close = df["close"]

        # True Range components
        high_low = df["high"] - df["low"]
        high_close = abs(df["high"] - close.shift(1))
        low_close = abs(df["low"] - close.shift(1))

        # True Range = max of the three
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

        # ATR with specified smoothing
        if self.params["smoothing"] == "wilder":
            atr = tr.ewm(alpha=1/period, adjust=False).mean()
        elif self.params["smoothing"] == "ema":
            atr = tr.ewm(span=period, adjust=False).mean()
        else:
            atr = tr.rolling(period).mean()

        # ATR as percentage of price
        atr_percent = (atr / close) * 100

        # Normalized ATR (current ATR vs average ATR)
        atr_avg = atr.rolling(100).mean()
        atr_normalized = atr / atr_avg

        result_df = pd.DataFrame({
            "atr": atr,
            "tr": tr,
            "atr_percent": atr_percent,
            "atr_normalized": atr_normalized
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        atr = df["atr"]
        atr_norm = df["atr_normalized"]

        return {
            "atr_expanding": atr > atr.shift(1),
            "atr_contracting": atr < atr.shift(1),
            "atr_high_volatility": atr_norm > 1.5,
            "atr_low_volatility": atr_norm < 0.5,
            "atr_extreme_volatility": atr_norm > 2.0,
            "atr_breakout_volatility": (atr_norm > 1.5) & (atr_norm.shift(1) <= 1.5)
        }


class KeltnerChannels(BaseIndicator):
    """
    Keltner Channels.

    Volatility-based envelope using ATR instead of standard deviation.
    Often used with Bollinger Bands for squeeze detection.

    When BB inside KC = "squeeze" (low volatility, potential breakout)
    """

    def __init__(self, params: Dict = None):
        super().__init__("KeltnerChannels", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "ema_period": 20,
            "atr_period": 10,
            "atr_multiplier": 2.0
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        ema_period = self.params["ema_period"]
        atr_period = self.params["atr_period"]
        multiplier = self.params["atr_multiplier"]

        close = df["close"]

        # Middle line (EMA)
        middle = IndicatorUtils.ema(close, ema_period)

        # ATR
        atr = IndicatorUtils.atr(df, atr_period)

        # Channels
        upper = middle + (multiplier * atr)
        lower = middle - (multiplier * atr)

        # Channel width
        width = upper - lower
        width_percent = (width / middle) * 100

        result_df = pd.DataFrame({
            "upper": upper,
            "middle": middle,
            "lower": lower,
            "atr": atr,
            "width": width,
            "width_percent": width_percent
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "ema_period": ema_period,
                "atr_period": atr_period,
                "multiplier": multiplier,
                "close": close
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]

        upper = df["upper"]
        lower = df["lower"]
        middle = df["middle"]

        return {
            "kc_above_upper": close > upper,
            "kc_below_lower": close < lower,
            "kc_above_middle": close > middle,
            "kc_below_middle": close < middle,
            "kc_breakout_up": IndicatorUtils.crossover(close, upper),
            "kc_breakout_down": IndicatorUtils.crossunder(close, lower),
            "kc_touch_upper": (close >= upper * 0.99) & (close <= upper * 1.01),
            "kc_touch_lower": (close >= lower * 0.99) & (close <= lower * 1.01)
        }


class HistoricalVolatility(BaseIndicator):
    """
    Historical Volatility.

    Measures the standard deviation of log returns,
    annualized to provide comparable volatility metric.
    """

    def __init__(self, params: Dict = None):
        super().__init__("HistoricalVolatility", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 20,
            "annualize": True,
            "trading_days": 365  # Crypto trades 24/7
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        close = df["close"]

        # Log returns
        log_returns = np.log(close / close.shift(1))

        # Rolling standard deviation
        volatility = log_returns.rolling(period).std()

        # Annualize if requested
        if self.params["annualize"]:
            trading_days = self.params["trading_days"]
            volatility = volatility * np.sqrt(trading_days)

        # Volatility percentile (how does current vol compare to history)
        vol_percentile = volatility.rolling(252).apply(
            lambda x: (x.iloc[-1] > x).sum() / len(x) * 100 if len(x) > 0 else 50,
            raw=False
        )

        # Volatility regime
        vol_sma = volatility.rolling(50).mean()

        result_df = pd.DataFrame({
            "volatility": volatility,
            "vol_percentile": vol_percentile,
            "vol_sma": vol_sma,
            "log_returns": log_returns
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period, "annualized": self.params["annualize"]}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        vol = df["volatility"]
        vol_pct = df["vol_percentile"]
        vol_sma = df["vol_sma"]

        return {
            "hv_high": vol_pct > 75,
            "hv_low": vol_pct < 25,
            "hv_extreme_high": vol_pct > 90,
            "hv_extreme_low": vol_pct < 10,
            "hv_rising": vol > vol_sma,
            "hv_falling": vol < vol_sma,
            "hv_expansion": (vol > vol.shift(1)) & (vol.shift(1) > vol.shift(2)),
            "hv_contraction": (vol < vol.shift(1)) & (vol.shift(1) < vol.shift(2))
        }


class VolatilityRatio(BaseIndicator):
    """
    Volatility Ratio.

    Compares short-term volatility to long-term volatility.
    High ratio = recent volatility spike
    Low ratio = recent low volatility (potential squeeze)
    """

    def __init__(self, params: Dict = None):
        super().__init__("VolatilityRatio", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "short_period": 5,
            "long_period": 20,
            "expansion_threshold": 1.5,
            "contraction_threshold": 0.5
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        short_period = self.params["short_period"]
        long_period = self.params["long_period"]
        close = df["close"]

        # Calculate volatility for both periods
        log_returns = np.log(close / close.shift(1))

        short_vol = log_returns.rolling(short_period).std()
        long_vol = log_returns.rolling(long_period).std()

        # Volatility ratio
        vol_ratio = short_vol / (long_vol + 1e-10)

        result_df = pd.DataFrame({
            "vol_ratio": vol_ratio,
            "short_vol": short_vol,
            "long_vol": long_vol
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "short_period": short_period,
                "long_period": long_period,
                "expansion_threshold": self.params["expansion_threshold"],
                "contraction_threshold": self.params["contraction_threshold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        ratio = df["vol_ratio"]
        exp_thresh = result.metadata["expansion_threshold"]
        cont_thresh = result.metadata["contraction_threshold"]

        return {
            "vol_ratio_expansion": ratio > exp_thresh,
            "vol_ratio_contraction": ratio < cont_thresh,
            "vol_ratio_spike": ratio > 2.0,
            "vol_ratio_squeeze": ratio < 0.3,
            "vol_ratio_rising": ratio > ratio.shift(1),
            "vol_ratio_falling": ratio < ratio.shift(1)
        }


class TTMSqueeze(BaseIndicator):
    """
    TTM Squeeze Indicator.

    Detects periods of low volatility (squeeze) that often
    precede significant price moves.

    Squeeze = Bollinger Bands inside Keltner Channels
    """

    def __init__(self, params: Dict = None):
        super().__init__("TTMSqueeze", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "bb_period": 20,
            "bb_std": 2.0,
            "kc_period": 20,
            "kc_atr_period": 10,
            "kc_multiplier": 1.5
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]

        # Bollinger Bands
        bb_middle = close.rolling(self.params["bb_period"]).mean()
        bb_std = close.rolling(self.params["bb_period"]).std()
        bb_upper = bb_middle + (self.params["bb_std"] * bb_std)
        bb_lower = bb_middle - (self.params["bb_std"] * bb_std)

        # Keltner Channels
        kc_middle = IndicatorUtils.ema(close, self.params["kc_period"])
        atr = IndicatorUtils.atr(df, self.params["kc_atr_period"])
        kc_upper = kc_middle + (self.params["kc_multiplier"] * atr)
        kc_lower = kc_middle - (self.params["kc_multiplier"] * atr)

        # Squeeze detection
        squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)
        squeeze_off = ~squeeze_on

        # Momentum (for direction when squeeze fires)
        highest = df["high"].rolling(self.params["kc_period"]).max()
        lowest = df["low"].rolling(self.params["kc_period"]).min()
        momentum = close - ((highest + lowest) / 2 + kc_middle) / 2

        result_df = pd.DataFrame({
            "squeeze_on": squeeze_on,
            "squeeze_off": squeeze_off,
            "momentum": momentum,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "kc_upper": kc_upper,
            "kc_lower": kc_lower
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        squeeze_on = df["squeeze_on"]
        squeeze_off = df["squeeze_off"]
        momentum = df["momentum"]

        # Squeeze just fired (was on, now off)
        squeeze_fired = squeeze_off & squeeze_on.shift(1)

        return {
            "ttm_squeeze_on": squeeze_on,
            "ttm_squeeze_off": squeeze_off,
            "ttm_squeeze_fired": squeeze_fired,
            "ttm_squeeze_bullish_fire": squeeze_fired & (momentum > 0),
            "ttm_squeeze_bearish_fire": squeeze_fired & (momentum < 0),
            "ttm_momentum_bullish": momentum > 0,
            "ttm_momentum_bearish": momentum < 0,
            "ttm_momentum_increasing": momentum > momentum.shift(1),
            "ttm_momentum_decreasing": momentum < momentum.shift(1)
        }


def create_volatility_indicators(
    custom_params: Dict[str, Dict] = None
) -> Dict[str, BaseIndicator]:
    """
    Create instances of all volatility indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    return {
        "bollinger_bands": BollingerBands(custom_params.get("bollinger_bands")),
        "bollinger_bands_tight": BollingerBands({
            "period": 20,
            "std_dev": 1.5,
            **custom_params.get("bollinger_bands_tight", {})
        }),
        "bollinger_bands_wide": BollingerBands({
            "period": 20,
            "std_dev": 2.5,
            **custom_params.get("bollinger_bands_wide", {})
        }),
        "atr": ATRIndicator(custom_params.get("atr")),
        "keltner_channels": KeltnerChannels(custom_params.get("keltner_channels")),
        "historical_volatility": HistoricalVolatility(custom_params.get("historical_volatility")),
        "volatility_ratio": VolatilityRatio(custom_params.get("volatility_ratio")),
        "ttm_squeeze": TTMSqueeze(custom_params.get("ttm_squeeze"))
    }
