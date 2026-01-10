"""
Market Structure Detection for ZEC Technical Analysis.

Includes:
- Higher Highs / Lower Lows detection
- Support/Resistance zone identification
- Fibonacci retracement levels
- Fair Value Gaps (FVG) detection
- Order block identification
- BTC/ETH correlation analysis
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema

from .base import BaseIndicator, IndicatorResult, IndicatorUtils


class SwingPoints(BaseIndicator):
    """
    Swing High/Low Detection.

    Identifies local maxima (swing highs) and minima (swing lows).
    Used for:
    - Trend determination (HH/HL = uptrend, LH/LL = downtrend)
    - Support/resistance identification
    - Fibonacci anchor points
    """

    def __init__(self, params: Dict = None):
        super().__init__("SwingPoints", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "order": 5,  # Number of bars on each side to confirm swing
            "min_swing_pct": 1.0  # Minimum swing size (percentage)
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        order = self.params["order"]
        min_swing = self.params["min_swing_pct"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Find swing highs and lows using scipy
        swing_highs_idx = argrelextrema(high.values, np.greater_equal, order=order)[0]
        swing_lows_idx = argrelextrema(low.values, np.less_equal, order=order)[0]

        # Create series for swing points
        swing_high = pd.Series(np.nan, index=df.index)
        swing_low = pd.Series(np.nan, index=df.index)

        for idx in swing_highs_idx:
            swing_high.iloc[idx] = high.iloc[idx]

        for idx in swing_lows_idx:
            swing_low.iloc[idx] = low.iloc[idx]

        # Filter by minimum swing size
        if min_swing > 0:
            # Forward fill to compare adjacent swings
            sh_filled = swing_high.ffill()
            sl_filled = swing_low.ffill()

            for idx in swing_highs_idx:
                if idx > 0:
                    prev_low = sl_filled.iloc[idx]
                    if pd.notna(prev_low):
                        swing_size = (high.iloc[idx] - prev_low) / prev_low * 100
                        if swing_size < min_swing:
                            swing_high.iloc[idx] = np.nan

            for idx in swing_lows_idx:
                if idx > 0:
                    prev_high = sh_filled.iloc[idx]
                    if pd.notna(prev_high):
                        swing_size = (prev_high - low.iloc[idx]) / low.iloc[idx] * 100
                        if swing_size < min_swing:
                            swing_low.iloc[idx] = np.nan

        # Determine trend based on swing points
        # HH + HL = uptrend, LH + LL = downtrend
        trend = self._determine_trend(swing_high, swing_low)

        result_df = pd.DataFrame({
            "swing_high": swing_high,
            "swing_low": swing_low,
            "trend": trend
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "order": order,
                "close": close
            }
        )

    def _determine_trend(
        self,
        swing_high: pd.Series,
        swing_low: pd.Series
    ) -> pd.Series:
        """Determine trend based on swing point sequence."""
        trend = pd.Series(0, index=swing_high.index)  # 0 = neutral

        last_swing_high = np.nan
        last_swing_low = np.nan
        prev_swing_high = np.nan
        prev_swing_low = np.nan

        for i in range(len(swing_high)):
            # Update swing points
            if pd.notna(swing_high.iloc[i]):
                prev_swing_high = last_swing_high
                last_swing_high = swing_high.iloc[i]

            if pd.notna(swing_low.iloc[i]):
                prev_swing_low = last_swing_low
                last_swing_low = swing_low.iloc[i]

            # Determine trend
            if pd.notna(prev_swing_high) and pd.notna(prev_swing_low):
                hh = last_swing_high > prev_swing_high if pd.notna(last_swing_high) else False
                hl = last_swing_low > prev_swing_low if pd.notna(last_swing_low) else False
                lh = last_swing_high < prev_swing_high if pd.notna(last_swing_high) else False
                ll = last_swing_low < prev_swing_low if pd.notna(last_swing_low) else False

                if hh and hl:
                    trend.iloc[i] = 1  # Uptrend
                elif lh and ll:
                    trend.iloc[i] = -1  # Downtrend
                else:
                    trend.iloc[i] = trend.iloc[i - 1] if i > 0 else 0

            elif i > 0:
                trend.iloc[i] = trend.iloc[i - 1]

        return trend

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]
        trend = df["trend"]
        swing_high = df["swing_high"]
        swing_low = df["swing_low"]

        # Current swing points
        is_swing_high = swing_high.notna()
        is_swing_low = swing_low.notna()

        # Trend signals
        uptrend = trend == 1
        downtrend = trend == -1

        return {
            "swing_is_high": is_swing_high,
            "swing_is_low": is_swing_low,
            "swing_uptrend": uptrend,
            "swing_downtrend": downtrend,
            "swing_trend_change_bull": (trend == 1) & (trend.shift(1) != 1),
            "swing_trend_change_bear": (trend == -1) & (trend.shift(1) != -1),
            "swing_at_recent_high": close >= swing_high.ffill(),
            "swing_at_recent_low": close <= swing_low.ffill()
        }


class SupportResistance(BaseIndicator):
    """
    Support/Resistance Zone Detection.

    Identifies price levels where:
    - Multiple swing points cluster
    - Price has reversed multiple times
    - Psychological round numbers

    Returns zones rather than exact levels.
    """

    def __init__(self, params: Dict = None):
        super().__init__("SupportResistance", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "lookback": 100,
            "zone_threshold": 0.02,  # 2% zone width
            "min_touches": 2,
            "include_round_numbers": True
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        lookback = self.params["lookback"]
        zone_thresh = self.params["zone_threshold"]
        min_touches = self.params["min_touches"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Get swing points first
        swing_calc = SwingPoints({"order": 3})
        swing_result = swing_calc.calculate(df)
        swing_high = swing_result.values["swing_high"]
        swing_low = swing_result.values["swing_low"]

        # Initialize zone tracking
        nearest_resistance = pd.Series(np.nan, index=df.index)
        nearest_support = pd.Series(np.nan, index=df.index)
        resistance_strength = pd.Series(0, index=df.index)
        support_strength = pd.Series(0, index=df.index)

        for i in range(lookback, len(df)):
            window_start = i - lookback
            current_price = close.iloc[i]

            # Collect all swing points in window
            sh_window = swing_high.iloc[window_start:i].dropna()
            sl_window = swing_low.iloc[window_start:i].dropna()

            # Find resistance zones (swing highs above current price)
            resistance_levels = sh_window[sh_window > current_price]
            if len(resistance_levels) > 0:
                # Cluster similar levels
                clusters = self._cluster_levels(resistance_levels.values, zone_thresh)
                for cluster in clusters:
                    if len(cluster) >= min_touches:
                        zone_level = np.mean(cluster)
                        if pd.isna(nearest_resistance.iloc[i]) or zone_level < nearest_resistance.iloc[i]:
                            nearest_resistance.iloc[i] = zone_level
                            resistance_strength.iloc[i] = len(cluster)

            # Find support zones (swing lows below current price)
            support_levels = sl_window[sl_window < current_price]
            if len(support_levels) > 0:
                clusters = self._cluster_levels(support_levels.values, zone_thresh)
                for cluster in clusters:
                    if len(cluster) >= min_touches:
                        zone_level = np.mean(cluster)
                        if pd.isna(nearest_support.iloc[i]) or zone_level > nearest_support.iloc[i]:
                            nearest_support.iloc[i] = zone_level
                            support_strength.iloc[i] = len(cluster)

            # Add round numbers if enabled
            if self.params["include_round_numbers"]:
                round_levels = self._get_round_numbers(current_price)
                for level in round_levels:
                    if level > current_price and (pd.isna(nearest_resistance.iloc[i]) or level < nearest_resistance.iloc[i]):
                        nearest_resistance.iloc[i] = level
                    elif level < current_price and (pd.isna(nearest_support.iloc[i]) or level > nearest_support.iloc[i]):
                        nearest_support.iloc[i] = level

        result_df = pd.DataFrame({
            "nearest_resistance": nearest_resistance,
            "nearest_support": nearest_support,
            "resistance_strength": resistance_strength,
            "support_strength": support_strength
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"close": close, "zone_threshold": zone_thresh}
        )

    def _cluster_levels(self, levels: np.ndarray, threshold: float) -> List[List[float]]:
        """Cluster similar price levels together."""
        if len(levels) == 0:
            return []

        sorted_levels = np.sort(levels)
        clusters = [[sorted_levels[0]]]

        for level in sorted_levels[1:]:
            if (level - clusters[-1][-1]) / clusters[-1][-1] <= threshold:
                clusters[-1].append(level)
            else:
                clusters.append([level])

        return clusters

    def _get_round_numbers(self, price: float) -> List[float]:
        """Get nearby psychological round numbers."""
        # Determine the scale
        if price < 1:
            step = 0.1
        elif price < 10:
            step = 1
        elif price < 100:
            step = 5
        elif price < 1000:
            step = 50
        else:
            step = 100

        lower = np.floor(price / step) * step
        upper = np.ceil(price / step) * step

        return [lower, upper]

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]
        zone_thresh = result.metadata["zone_threshold"]

        resistance = df["nearest_resistance"]
        support = df["nearest_support"]

        # Distance to levels
        dist_to_resistance = (resistance - close) / close
        dist_to_support = (close - support) / close

        return {
            "sr_near_resistance": dist_to_resistance < zone_thresh,
            "sr_near_support": dist_to_support < zone_thresh,
            "sr_at_resistance": dist_to_resistance < zone_thresh / 2,
            "sr_at_support": dist_to_support < zone_thresh / 2,
            "sr_break_resistance": IndicatorUtils.crossover(close, resistance.shift(1)),
            "sr_break_support": IndicatorUtils.crossunder(close, support.shift(1)),
            "sr_strong_resistance": df["resistance_strength"] >= 3,
            "sr_strong_support": df["support_strength"] >= 3
        }


class FibonacciLevels(BaseIndicator):
    """
    Automatic Fibonacci Retracement Levels.

    Calculates Fibonacci retracement levels between
    recent swing high and swing low.

    Standard levels: 0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0
    """

    FIB_LEVELS = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    EXTENSIONS = [1.272, 1.414, 1.618, 2.0, 2.618]

    def __init__(self, params: Dict = None):
        super().__init__("FibonacciLevels", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "lookback": 50,
            "include_extensions": True
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        lookback = self.params["lookback"]
        close = df["close"]
        high = df["high"]
        low = df["low"]

        # Find swing points
        swing_calc = SwingPoints({"order": 5})
        swing_result = swing_calc.calculate(df)

        # Calculate Fibonacci levels for each bar
        fib_data = {f"fib_{int(level*1000)}": pd.Series(index=df.index, dtype=float)
                    for level in self.FIB_LEVELS}

        if self.params["include_extensions"]:
            for ext in self.EXTENSIONS:
                fib_data[f"fib_ext_{int(ext*1000)}"] = pd.Series(index=df.index, dtype=float)

        fib_data["fib_trend"] = pd.Series(index=df.index, dtype=int)  # 1 = up, -1 = down

        for i in range(lookback, len(df)):
            window_high = high.iloc[i - lookback:i].max()
            window_low = low.iloc[i - lookback:i].min()

            # Determine trend direction
            window_high_idx = high.iloc[i - lookback:i].idxmax()
            window_low_idx = low.iloc[i - lookback:i].idxmin()

            if window_high_idx > window_low_idx:
                # Uptrend: low came first
                trend = 1
                swing_range = window_high - window_low

                for level in self.FIB_LEVELS:
                    # Retracement from high
                    fib_data[f"fib_{int(level*1000)}"].iloc[i] = window_high - (swing_range * level)

                if self.params["include_extensions"]:
                    for ext in self.EXTENSIONS:
                        fib_data[f"fib_ext_{int(ext*1000)}"].iloc[i] = window_high + (swing_range * (ext - 1))

            else:
                # Downtrend: high came first
                trend = -1
                swing_range = window_high - window_low

                for level in self.FIB_LEVELS:
                    # Retracement from low
                    fib_data[f"fib_{int(level*1000)}"].iloc[i] = window_low + (swing_range * level)

                if self.params["include_extensions"]:
                    for ext in self.EXTENSIONS:
                        fib_data[f"fib_ext_{int(ext*1000)}"].iloc[i] = window_low - (swing_range * (ext - 1))

            fib_data["fib_trend"].iloc[i] = trend

        result_df = pd.DataFrame(fib_data, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"close": close, "lookback": lookback}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]

        # Check if price is near key Fibonacci levels
        tolerance = 0.005  # 0.5% tolerance

        signals = {}

        for level in [382, 500, 618]:
            fib_col = f"fib_{level}"
            if fib_col in df.columns:
                fib_level = df[fib_col]
                near_level = ((close - fib_level).abs() / close) < tolerance
                signals[f"fib_near_{level}"] = near_level
                signals[f"fib_cross_up_{level}"] = IndicatorUtils.crossover(close, fib_level)
                signals[f"fib_cross_down_{level}"] = IndicatorUtils.crossunder(close, fib_level)

        # Golden pocket (0.618 - 0.65)
        if "fib_618" in df.columns:
            signals["fib_golden_pocket"] = signals.get("fib_near_618", pd.Series(False, index=df.index))

        return signals


class FairValueGap(BaseIndicator):
    """
    Fair Value Gap (FVG) Detection.

    Identifies price imbalances where price moved quickly,
    leaving gaps that often get filled later.

    Bullish FVG: Gap between candle 1 high and candle 3 low
    Bearish FVG: Gap between candle 1 low and candle 3 high
    """

    def __init__(self, params: Dict = None):
        super().__init__("FairValueGap", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "min_gap_pct": 0.5,  # Minimum gap size (percentage)
            "lookback": 50  # How many bars to track unfilled FVGs
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        min_gap = self.params["min_gap_pct"]
        lookback = self.params["lookback"]

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # Detect FVGs
        bullish_fvg_top = pd.Series(np.nan, index=df.index)
        bullish_fvg_bottom = pd.Series(np.nan, index=df.index)
        bearish_fvg_top = pd.Series(np.nan, index=df.index)
        bearish_fvg_bottom = pd.Series(np.nan, index=df.index)

        for i in range(2, len(df)):
            # Bullish FVG: low[i] > high[i-2]
            gap = low.iloc[i] - high.iloc[i - 2]
            if gap > 0 and (gap / close.iloc[i] * 100) >= min_gap:
                bullish_fvg_top.iloc[i] = low.iloc[i]
                bullish_fvg_bottom.iloc[i] = high.iloc[i - 2]

            # Bearish FVG: high[i] < low[i-2]
            gap = low.iloc[i - 2] - high.iloc[i]
            if gap > 0 and (gap / close.iloc[i] * 100) >= min_gap:
                bearish_fvg_top.iloc[i] = low.iloc[i - 2]
                bearish_fvg_bottom.iloc[i] = high.iloc[i]

        # Track unfilled FVGs
        nearest_bullish_fvg = pd.Series(np.nan, index=df.index)
        nearest_bearish_fvg = pd.Series(np.nan, index=df.index)

        active_bullish_fvgs = []
        active_bearish_fvgs = []

        for i in range(len(df)):
            # Add new FVGs
            if pd.notna(bullish_fvg_bottom.iloc[i]):
                active_bullish_fvgs.append({
                    "top": bullish_fvg_top.iloc[i],
                    "bottom": bullish_fvg_bottom.iloc[i],
                    "created": i
                })

            if pd.notna(bearish_fvg_bottom.iloc[i]):
                active_bearish_fvgs.append({
                    "top": bearish_fvg_top.iloc[i],
                    "bottom": bearish_fvg_bottom.iloc[i],
                    "created": i
                })

            # Remove filled FVGs and expired ones
            current_low = low.iloc[i]
            current_high = high.iloc[i]

            active_bullish_fvgs = [
                fvg for fvg in active_bullish_fvgs
                if current_low > fvg["bottom"] and i - fvg["created"] < lookback
            ]

            active_bearish_fvgs = [
                fvg for fvg in active_bearish_fvgs
                if current_high < fvg["top"] and i - fvg["created"] < lookback
            ]

            # Find nearest FVG to current price
            if active_bullish_fvgs:
                # Nearest bullish FVG below price
                below = [f for f in active_bullish_fvgs if f["top"] < close.iloc[i]]
                if below:
                    nearest_bullish_fvg.iloc[i] = max(f["top"] for f in below)

            if active_bearish_fvgs:
                # Nearest bearish FVG above price
                above = [f for f in active_bearish_fvgs if f["bottom"] > close.iloc[i]]
                if above:
                    nearest_bearish_fvg.iloc[i] = min(f["bottom"] for f in above)

        result_df = pd.DataFrame({
            "bullish_fvg_top": bullish_fvg_top,
            "bullish_fvg_bottom": bullish_fvg_bottom,
            "bearish_fvg_top": bearish_fvg_top,
            "bearish_fvg_bottom": bearish_fvg_bottom,
            "nearest_bullish_fvg": nearest_bullish_fvg,
            "nearest_bearish_fvg": nearest_bearish_fvg
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"close": close}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]

        return {
            "fvg_bullish_formed": df["bullish_fvg_top"].notna(),
            "fvg_bearish_formed": df["bearish_fvg_top"].notna(),
            "fvg_near_bullish": (
                df["nearest_bullish_fvg"].notna() &
                ((close - df["nearest_bullish_fvg"]).abs() / close < 0.02)
            ),
            "fvg_near_bearish": (
                df["nearest_bearish_fvg"].notna() &
                ((df["nearest_bearish_fvg"] - close).abs() / close < 0.02)
            ),
            "fvg_bullish_available": df["nearest_bullish_fvg"].notna(),
            "fvg_bearish_available": df["nearest_bearish_fvg"].notna()
        }


class CorrelationAnalysis(BaseIndicator):
    """
    Correlation Analysis with BTC/ETH and Privacy Coins.

    Calculates rolling correlation between ZEC and:
    - BTC (market leader)
    - ETH (altcoin leader)
    - XMR, DASH (privacy coin peers)

    Also calculates relative strength (ZEC/BTC ratio).
    """

    def __init__(self, params: Dict = None):
        super().__init__("CorrelationAnalysis", params)
        self._correlation_data = {}

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "correlation_period": 30,
            "short_correlation_period": 7
        }

    def set_correlation_data(self, data: Dict[str, pd.DataFrame]) -> None:
        """
        Set correlation asset data.

        Args:
            data: Dict mapping asset names to DataFrames with 'close' column
        """
        self._correlation_data = data

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["correlation_period"]
        short_period = self.params["short_correlation_period"]

        zec_close = df["close"]
        zec_returns = zec_close.pct_change()

        result_data = {"zec_returns": zec_returns}

        # Calculate correlations for each asset
        for asset, asset_df in self._correlation_data.items():
            if "close" in asset_df.columns:
                # Align indices
                asset_close = asset_df["close"].reindex(zec_close.index, method="ffill")
                asset_returns = asset_close.pct_change()

                # Rolling correlation
                corr = zec_returns.rolling(period).corr(asset_returns)
                short_corr = zec_returns.rolling(short_period).corr(asset_returns)

                result_data[f"corr_{asset.lower()}"] = corr
                result_data[f"corr_{asset.lower()}_short"] = short_corr

                # Relative strength (ZEC/asset ratio)
                if asset in ["BTC", "ETH"]:
                    ratio = zec_close / asset_close
                    ratio_sma = ratio.rolling(20).mean()
                    result_data[f"rs_{asset.lower()}"] = ratio
                    result_data[f"rs_{asset.lower()}_sma"] = ratio_sma

        result_df = pd.DataFrame(result_data, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        signals = {}

        # BTC correlation signals
        if "corr_btc" in df.columns:
            btc_corr = df["corr_btc"]
            signals["corr_btc_high"] = btc_corr > 0.8
            signals["corr_btc_low"] = btc_corr < 0.3
            signals["corr_btc_negative"] = btc_corr < 0
            signals["corr_btc_decoupling"] = btc_corr < 0.5

        # Relative strength signals
        if "rs_btc" in df.columns:
            rs = df["rs_btc"]
            rs_sma = df["rs_btc_sma"]
            signals["rs_btc_outperforming"] = rs > rs_sma
            signals["rs_btc_underperforming"] = rs < rs_sma
            signals["rs_btc_breakout_up"] = IndicatorUtils.crossover(rs, rs_sma)
            signals["rs_btc_breakout_down"] = IndicatorUtils.crossunder(rs, rs_sma)

        # Privacy coin correlation
        for coin in ["xmr", "dash"]:
            if f"corr_{coin}" in df.columns:
                corr = df[f"corr_{coin}"]
                signals[f"corr_{coin}_high"] = corr > 0.7
                signals[f"corr_{coin}_diverging"] = corr < 0.3

        return signals


def create_market_structure_indicators(
    custom_params: Dict[str, Dict] = None
) -> Dict[str, BaseIndicator]:
    """
    Create instances of all market structure indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    return {
        "swing_points": SwingPoints(custom_params.get("swing_points")),
        "swing_points_major": SwingPoints({
            "order": 10,
            "min_swing_pct": 3.0,
            **custom_params.get("swing_points_major", {})
        }),
        "support_resistance": SupportResistance(custom_params.get("support_resistance")),
        "fibonacci": FibonacciLevels(custom_params.get("fibonacci")),
        "fvg": FairValueGap(custom_params.get("fvg")),
        "correlation": CorrelationAnalysis(custom_params.get("correlation"))
    }
