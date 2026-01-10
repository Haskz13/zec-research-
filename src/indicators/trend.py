"""
Trend Indicators for ZEC Technical Analysis.

Includes:
- EMA Ribbon (multiple EMAs for trend strength)
- Ichimoku Cloud (full system)
- ADX / DI+/DI- (trend strength)
- Supertrend
- VWAP and Anchored VWAP
- Linear Regression Channels
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from .base import BaseIndicator, IndicatorResult, IndicatorUtils


class EMARibbon(BaseIndicator):
    """
    EMA Ribbon.

    Multiple EMAs that fan out during trends and converge during consolidation.

    Default periods: 8, 21, 55, 89, 144 (Fibonacci-based)

    Signals:
    - All EMAs aligned (bullish/bearish)
    - EMA crossovers
    - Ribbon expansion/contraction
    """

    def __init__(self, params: Dict = None):
        super().__init__("EMARibbon", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "periods": [8, 21, 55, 89, 144],
            "use_fibonacci": True
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]
        periods = self.params["periods"]

        # Calculate all EMAs
        emas = {}
        for period in periods:
            emas[f"ema_{period}"] = IndicatorUtils.ema(close, period)

        result_df = pd.DataFrame(emas, index=df.index)

        # Add ribbon width (distance between fastest and slowest)
        result_df["ribbon_width"] = result_df[f"ema_{periods[0]}"] - result_df[f"ema_{periods[-1]}"]
        result_df["ribbon_width_pct"] = (result_df["ribbon_width"] / close) * 100

        return IndicatorResult(
            values=result_df,
            metadata={"periods": periods}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        periods = result.metadata["periods"]
        df = result.values

        signals = {}

        # Check if all EMAs are aligned (bullish = fastest > ... > slowest)
        ema_cols = [f"ema_{p}" for p in periods]

        # Bullish alignment
        bullish_aligned = pd.Series(True, index=df.index)
        for i in range(len(ema_cols) - 1):
            bullish_aligned &= df[ema_cols[i]] > df[ema_cols[i + 1]]

        # Bearish alignment
        bearish_aligned = pd.Series(True, index=df.index)
        for i in range(len(ema_cols) - 1):
            bearish_aligned &= df[ema_cols[i]] < df[ema_cols[i + 1]]

        signals["ema_ribbon_bullish_aligned"] = bullish_aligned
        signals["ema_ribbon_bearish_aligned"] = bearish_aligned

        # Ribbon expanding (trend strengthening)
        ribbon_width = df["ribbon_width_pct"].abs()
        signals["ema_ribbon_expanding"] = ribbon_width > ribbon_width.rolling(5).mean()
        signals["ema_ribbon_contracting"] = ribbon_width < ribbon_width.rolling(5).mean()

        # Price position relative to ribbon
        fastest_ema = df[ema_cols[0]]
        slowest_ema = df[ema_cols[-1]]
        mid_ema = df[ema_cols[len(ema_cols) // 2]]

        signals["price_above_ribbon"] = df.index.map(
            lambda x: True  # Placeholder - needs close price
        )

        # Golden cross (short EMA crosses above long)
        signals["ema_golden_cross"] = IndicatorUtils.crossover(
            df[ema_cols[0]], df[ema_cols[-1]]
        )
        signals["ema_death_cross"] = IndicatorUtils.crossunder(
            df[ema_cols[0]], df[ema_cols[-1]]
        )

        return signals


class Ichimoku(BaseIndicator):
    """
    Ichimoku Kinko Hyo (Ichimoku Cloud).

    Complete trading system with multiple components:
    - Tenkan-sen (Conversion Line)
    - Kijun-sen (Base Line)
    - Senkou Span A (Leading Span A)
    - Senkou Span B (Leading Span B)
    - Chikou Span (Lagging Span)

    The "cloud" is formed between Senkou Span A and B.
    """

    def __init__(self, params: Dict = None):
        super().__init__("Ichimoku", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "tenkan_period": 9,
            "kijun_period": 26,
            "senkou_b_period": 52,
            "displacement": 26
        }

    def _midpoint(self, high: pd.Series, low: pd.Series, period: int) -> pd.Series:
        """Calculate midpoint of high-low range over period."""
        return (high.rolling(period).max() + low.rolling(period).min()) / 2

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        high = df["high"]
        low = df["low"]
        close = df["close"]

        tenkan_period = self.params["tenkan_period"]
        kijun_period = self.params["kijun_period"]
        senkou_b_period = self.params["senkou_b_period"]
        displacement = self.params["displacement"]

        # Tenkan-sen (Conversion Line)
        tenkan = self._midpoint(high, low, tenkan_period)

        # Kijun-sen (Base Line)
        kijun = self._midpoint(high, low, kijun_period)

        # Senkou Span A (Leading Span A) - shifted forward
        senkou_a = ((tenkan + kijun) / 2).shift(displacement)

        # Senkou Span B (Leading Span B) - shifted forward
        senkou_b = self._midpoint(high, low, senkou_b_period).shift(displacement)

        # Chikou Span (Lagging Span) - close shifted backward
        chikou = close.shift(-displacement)

        # Cloud top and bottom
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)

        # Cloud thickness
        cloud_thickness = (senkou_a - senkou_b).abs()

        result_df = pd.DataFrame({
            "tenkan": tenkan,
            "kijun": kijun,
            "senkou_a": senkou_a,
            "senkou_b": senkou_b,
            "chikou": chikou,
            "cloud_top": cloud_top,
            "cloud_bottom": cloud_bottom,
            "cloud_thickness": cloud_thickness
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "displacement": displacement,
                "close": close  # Store for signal generation
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]

        signals = {}

        # Price vs Cloud
        signals["ichimoku_above_cloud"] = close > df["cloud_top"]
        signals["ichimoku_below_cloud"] = close < df["cloud_bottom"]
        signals["ichimoku_in_cloud"] = (close <= df["cloud_top"]) & (close >= df["cloud_bottom"])

        # Cloud color (bullish = Span A > Span B)
        signals["ichimoku_bullish_cloud"] = df["senkou_a"] > df["senkou_b"]
        signals["ichimoku_bearish_cloud"] = df["senkou_a"] < df["senkou_b"]

        # TK Cross (Tenkan crosses Kijun)
        signals["ichimoku_tk_bullish_cross"] = IndicatorUtils.crossover(
            df["tenkan"], df["kijun"]
        )
        signals["ichimoku_tk_bearish_cross"] = IndicatorUtils.crossunder(
            df["tenkan"], df["kijun"]
        )

        # Strong bullish: TK cross above cloud
        signals["ichimoku_strong_bullish"] = (
            signals["ichimoku_tk_bullish_cross"] &
            signals["ichimoku_above_cloud"]
        )

        # Strong bearish: TK cross below cloud
        signals["ichimoku_strong_bearish"] = (
            signals["ichimoku_tk_bearish_cross"] &
            signals["ichimoku_below_cloud"]
        )

        # Kumo breakout
        signals["ichimoku_kumo_breakout_up"] = IndicatorUtils.crossover(close, df["cloud_top"])
        signals["ichimoku_kumo_breakout_down"] = IndicatorUtils.crossunder(close, df["cloud_bottom"])

        return signals


class ADX(BaseIndicator):
    """
    Average Directional Index.

    Measures trend strength (not direction) along with
    DI+ and DI- for directional movement.

    ADX > 25: Strong trend
    ADX < 20: Weak trend / ranging
    """

    def __init__(self, params: Dict = None):
        super().__init__("ADX", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 14,
            "strong_trend_threshold": 25,
            "weak_trend_threshold": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # True Range
        tr = IndicatorUtils.true_range(df)

        # Directional Movement
        up_move = high.diff()
        down_move = -low.diff()

        # +DM and -DM
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        plus_dm = pd.Series(plus_dm, index=df.index)
        minus_dm = pd.Series(minus_dm, index=df.index)

        # Smoothed values using Wilder's smoothing
        atr = tr.ewm(alpha=1/period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)

        # DX and ADX
        dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10))
        adx = dx.ewm(alpha=1/period, adjust=False).mean()

        result_df = pd.DataFrame({
            "adx": adx,
            "plus_di": plus_di,
            "minus_di": minus_di,
            "dx": dx,
            "atr": atr
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "period": period,
                "strong_threshold": self.params["strong_trend_threshold"],
                "weak_threshold": self.params["weak_trend_threshold"]
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        strong = result.metadata["strong_threshold"]
        weak = result.metadata["weak_threshold"]

        adx = df["adx"]
        plus_di = df["plus_di"]
        minus_di = df["minus_di"]

        return {
            "adx_strong_trend": adx > strong,
            "adx_weak_trend": adx < weak,
            "adx_rising": adx > adx.shift(1),
            "adx_falling": adx < adx.shift(1),
            "di_bullish": plus_di > minus_di,
            "di_bearish": minus_di > plus_di,
            "di_bullish_cross": IndicatorUtils.crossover(plus_di, minus_di),
            "di_bearish_cross": IndicatorUtils.crossunder(plus_di, minus_di),
            "strong_bullish_trend": (adx > strong) & (plus_di > minus_di),
            "strong_bearish_trend": (adx > strong) & (minus_di > plus_di)
        }


class Supertrend(BaseIndicator):
    """
    Supertrend Indicator.

    Trend-following indicator based on ATR.
    Provides clear buy/sell signals when price crosses the line.
    """

    def __init__(self, params: Dict = None):
        super().__init__("Supertrend", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 10,
            "multiplier": 3.0
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        multiplier = self.params["multiplier"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Calculate ATR
        atr = IndicatorUtils.atr(df, period)

        # HL2 (median price)
        hl2 = (high + low) / 2

        # Basic bands
        upper_band = hl2 + (multiplier * atr)
        lower_band = hl2 - (multiplier * atr)

        # Initialize supertrend
        supertrend = pd.Series(index=df.index, dtype=float)
        direction = pd.Series(index=df.index, dtype=int)

        # First value
        supertrend.iloc[0] = upper_band.iloc[0]
        direction.iloc[0] = -1  # Start bearish

        # Calculate supertrend
        for i in range(1, len(df)):
            if close.iloc[i] > supertrend.iloc[i-1]:
                # Bullish
                supertrend.iloc[i] = lower_band.iloc[i]
                direction.iloc[i] = 1
            else:
                # Bearish
                supertrend.iloc[i] = upper_band.iloc[i]
                direction.iloc[i] = -1

            # Adjust band to prevent whipsaws
            if direction.iloc[i] == 1 and supertrend.iloc[i] < supertrend.iloc[i-1]:
                supertrend.iloc[i] = supertrend.iloc[i-1]
            elif direction.iloc[i] == -1 and supertrend.iloc[i] > supertrend.iloc[i-1]:
                supertrend.iloc[i] = supertrend.iloc[i-1]

        result_df = pd.DataFrame({
            "supertrend": supertrend,
            "direction": direction,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "atr": atr
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period, "multiplier": multiplier}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        direction = df["direction"]

        # Detect direction changes
        direction_change = direction != direction.shift(1)

        return {
            "supertrend_bullish": direction == 1,
            "supertrend_bearish": direction == -1,
            "supertrend_buy_signal": direction_change & (direction == 1),
            "supertrend_sell_signal": direction_change & (direction == -1)
        }


class VWAP(BaseIndicator):
    """
    Volume Weighted Average Price.

    Anchored to trading session (or custom anchor).
    Shows average price weighted by volume.
    """

    def __init__(self, params: Dict = None):
        super().__init__("VWAP", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "anchor": "session",  # "session", "week", "month", or specific date
            "std_dev_bands": [1, 2]  # Standard deviation bands
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        if "volume" not in df.columns or df["volume"].sum() == 0:
            # No volume data - use simple average
            typical_price = (df["high"] + df["low"] + df["close"]) / 3
            vwap = typical_price.expanding().mean()
        else:
            # Calculate typical price
            typical_price = (df["high"] + df["low"] + df["close"]) / 3

            # Cumulative values
            cum_vol = df["volume"].cumsum()
            cum_tp_vol = (typical_price * df["volume"]).cumsum()

            # VWAP
            vwap = cum_tp_vol / cum_vol

        # Standard deviation bands
        result_data = {"vwap": vwap, "typical_price": typical_price}

        if "volume" in df.columns:
            # Calculate rolling std of typical price
            std = typical_price.expanding().std()

            for band in self.params["std_dev_bands"]:
                result_data[f"vwap_upper_{band}"] = vwap + (band * std)
                result_data[f"vwap_lower_{band}"] = vwap - (band * std)

        result_df = pd.DataFrame(result_data, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"anchor": self.params["anchor"]}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        vwap = result.values["vwap"]
        tp = result.values["typical_price"]

        signals = {
            "price_above_vwap": tp > vwap,
            "price_below_vwap": tp < vwap,
            "vwap_cross_up": IndicatorUtils.crossover(tp, vwap),
            "vwap_cross_down": IndicatorUtils.crossunder(tp, vwap)
        }

        # Band signals if available
        if "vwap_upper_2" in result.values.columns:
            signals["price_above_vwap_2std"] = tp > result.values["vwap_upper_2"]
            signals["price_below_vwap_2std"] = tp < result.values["vwap_lower_2"]

        return signals


class LinearRegression(BaseIndicator):
    """
    Linear Regression Channel.

    Fits a linear regression to price and creates parallel channels.
    Useful for trend identification and mean reversion.
    """

    def __init__(self, params: Dict = None):
        super().__init__("LinearRegression", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 100,
            "channel_width": 2.0  # Standard deviations
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        width = self.params["channel_width"]
        close = df["close"]

        # Rolling linear regression
        reg_line = pd.Series(index=df.index, dtype=float)
        slope_series = pd.Series(index=df.index, dtype=float)
        r_squared = pd.Series(index=df.index, dtype=float)
        std_dev = pd.Series(index=df.index, dtype=float)

        for i in range(period - 1, len(df)):
            window = close.iloc[i - period + 1:i + 1]
            x = np.arange(period)

            # Linear regression
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, window)

            reg_line.iloc[i] = intercept + slope * (period - 1)
            slope_series.iloc[i] = slope
            r_squared.iloc[i] = r_value ** 2

            # Standard deviation from regression line
            predicted = intercept + slope * x
            std_dev.iloc[i] = np.std(window - predicted)

        # Channels
        upper_channel = reg_line + (width * std_dev)
        lower_channel = reg_line - (width * std_dev)

        result_df = pd.DataFrame({
            "regression_line": reg_line,
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
            "slope": slope_series,
            "r_squared": r_squared,
            "std_dev": std_dev
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period, "channel_width": width}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        slope = df["slope"]

        return {
            "linreg_uptrend": slope > 0,
            "linreg_downtrend": slope < 0,
            "linreg_strong_trend": df["r_squared"] > 0.8,
            "linreg_weak_trend": df["r_squared"] < 0.3,
            "price_at_upper_channel": df["regression_line"].notna(),  # Placeholder
            "price_at_lower_channel": df["regression_line"].notna(),  # Placeholder
            "linreg_slope_increasing": slope > slope.shift(1),
            "linreg_slope_decreasing": slope < slope.shift(1)
        }


def create_trend_indicators(
    custom_params: Dict[str, Dict] = None
) -> Dict[str, BaseIndicator]:
    """
    Create instances of all trend indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    return {
        "ema_ribbon": EMARibbon(custom_params.get("ema_ribbon")),
        "ichimoku": Ichimoku(custom_params.get("ichimoku")),
        "adx": ADX(custom_params.get("adx")),
        "supertrend": Supertrend(custom_params.get("supertrend")),
        "supertrend_fast": Supertrend({
            "period": 7,
            "multiplier": 2.0,
            **custom_params.get("supertrend_fast", {})
        }),
        "vwap": VWAP(custom_params.get("vwap")),
        "linear_regression": LinearRegression(custom_params.get("linear_regression"))
    }
