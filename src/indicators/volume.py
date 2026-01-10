"""
Volume Indicators for ZEC Technical Analysis.

Includes:
- OBV (On-Balance Volume)
- CMF (Chaikin Money Flow)
- MFI (Money Flow Index)
- Volume Profile approximation
- Volume-weighted momentum
- Volume Oscillator
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from .base import BaseIndicator, IndicatorResult, IndicatorUtils


class OBV(BaseIndicator):
    """
    On-Balance Volume.

    Cumulative indicator that adds volume on up days and
    subtracts on down days. Used to confirm price trends.

    Divergences between OBV and price can signal reversals.
    """

    def __init__(self, params: Dict = None):
        super().__init__("OBV", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "signal_period": 21  # EMA for signal line
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        close = df["close"]
        volume = df.get("volume", pd.Series(0, index=df.index))

        # Calculate OBV
        obv = pd.Series(index=df.index, dtype=float)
        obv.iloc[0] = 0

        for i in range(1, len(df)):
            if close.iloc[i] > close.iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i - 1]

        # Signal line (EMA of OBV)
        signal = IndicatorUtils.ema(obv, self.params["signal_period"])

        # OBV momentum (rate of change)
        obv_roc = obv.pct_change(periods=10) * 100

        result_df = pd.DataFrame({
            "obv": obv,
            "obv_signal": signal,
            "obv_roc": obv_roc
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "signal_period": self.params["signal_period"],
                "close": close
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]
        obv = df["obv"]
        signal = df["obv_signal"]

        # OBV trend
        obv_rising = obv > obv.shift(5)
        obv_falling = obv < obv.shift(5)

        # Price trend
        price_rising = close > close.shift(5)
        price_falling = close < close.shift(5)

        return {
            "obv_rising": obv_rising,
            "obv_falling": obv_falling,
            "obv_above_signal": obv > signal,
            "obv_below_signal": obv < signal,
            "obv_bullish_cross": IndicatorUtils.crossover(obv, signal),
            "obv_bearish_cross": IndicatorUtils.crossunder(obv, signal),
            # Divergences
            "obv_bullish_divergence": price_falling & obv_rising,
            "obv_bearish_divergence": price_rising & obv_falling,
            # Confirmation
            "obv_confirms_uptrend": price_rising & obv_rising,
            "obv_confirms_downtrend": price_falling & obv_falling
        }


class CMF(BaseIndicator):
    """
    Chaikin Money Flow.

    Measures buying/selling pressure over a period.
    Ranges from -1 to +1.

    Positive = buying pressure (accumulation)
    Negative = selling pressure (distribution)
    """

    def __init__(self, params: Dict = None):
        super().__init__("CMF", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        high = df["high"]
        low = df["low"]
        close = df["close"]
        volume = df.get("volume", pd.Series(1, index=df.index))

        # Money Flow Multiplier
        mf_multiplier = ((close - low) - (high - close)) / (high - low + 1e-10)

        # Money Flow Volume
        mf_volume = mf_multiplier * volume

        # Chaikin Money Flow
        cmf = mf_volume.rolling(period).sum() / volume.rolling(period).sum()

        result_df = pd.DataFrame({
            "cmf": cmf,
            "mf_multiplier": mf_multiplier,
            "mf_volume": mf_volume
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={"period": period}
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        cmf = result.values["cmf"]

        return {
            "cmf_positive": cmf > 0,
            "cmf_negative": cmf < 0,
            "cmf_strong_buying": cmf > 0.25,
            "cmf_strong_selling": cmf < -0.25,
            "cmf_zero_cross_up": IndicatorUtils.crossover(cmf, 0),
            "cmf_zero_cross_down": IndicatorUtils.crossunder(cmf, 0),
            "cmf_rising": cmf > cmf.shift(1),
            "cmf_falling": cmf < cmf.shift(1)
        }


class MFI(BaseIndicator):
    """
    Money Flow Index.

    Volume-weighted RSI. Measures buying and selling pressure
    using both price and volume.

    Ranges from 0 to 100.
    > 80 = overbought
    < 20 = oversold
    """

    def __init__(self, params: Dict = None):
        super().__init__("MFI", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "period": 14,
            "overbought": 80,
            "oversold": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        period = self.params["period"]
        high = df["high"]
        low = df["low"]
        close = df["close"]
        volume = df.get("volume", pd.Series(1, index=df.index))

        # Typical Price
        typical_price = (high + low + close) / 3

        # Raw Money Flow
        raw_money_flow = typical_price * volume

        # Money Flow direction
        tp_change = typical_price.diff()

        positive_flow = pd.Series(0.0, index=df.index)
        negative_flow = pd.Series(0.0, index=df.index)

        positive_flow[tp_change > 0] = raw_money_flow[tp_change > 0]
        negative_flow[tp_change < 0] = raw_money_flow[tp_change < 0]

        # Sum over period
        positive_sum = positive_flow.rolling(period).sum()
        negative_sum = negative_flow.rolling(period).sum()

        # Money Flow Ratio and MFI
        money_ratio = positive_sum / (negative_sum + 1e-10)
        mfi = 100 - (100 / (1 + money_ratio))

        result_df = pd.DataFrame({
            "mfi": mfi,
            "positive_flow": positive_sum,
            "negative_flow": negative_sum,
            "money_ratio": money_ratio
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
        mfi = result.values["mfi"]
        ob = result.metadata["overbought"]
        os = result.metadata["oversold"]

        return {
            "mfi_overbought": mfi > ob,
            "mfi_oversold": mfi < os,
            "mfi_extreme_overbought": mfi > 90,
            "mfi_extreme_oversold": mfi < 10,
            "mfi_overbought_exit": IndicatorUtils.crossunder(mfi, ob),
            "mfi_oversold_exit": IndicatorUtils.crossover(mfi, os),
            "mfi_bullish_momentum": (mfi > 50) & (mfi.shift(1) <= 50),
            "mfi_bearish_momentum": (mfi < 50) & (mfi.shift(1) >= 50)
        }


class VolumeProfile(BaseIndicator):
    """
    Volume Profile (simplified).

    Approximates volume at price levels to identify
    high volume nodes (HVN) and low volume nodes (LVN).

    HVN = areas of high trading activity (support/resistance)
    LVN = areas of low activity (price moves quickly through)
    """

    def __init__(self, params: Dict = None):
        super().__init__("VolumeProfile", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "lookback": 100,
            "num_bins": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        lookback = self.params["lookback"]
        num_bins = self.params["num_bins"]

        close = df["close"]
        volume = df.get("volume", pd.Series(1, index=df.index))

        # For each row, calculate volume profile over lookback
        poc = pd.Series(index=df.index, dtype=float)  # Point of Control
        vah = pd.Series(index=df.index, dtype=float)  # Value Area High
        val = pd.Series(index=df.index, dtype=float)  # Value Area Low

        for i in range(lookback, len(df)):
            window_close = close.iloc[i - lookback:i]
            window_volume = volume.iloc[i - lookback:i]

            # Create price bins
            price_min = window_close.min()
            price_max = window_close.max()
            bins = np.linspace(price_min, price_max, num_bins + 1)

            # Assign volume to bins
            bin_indices = np.digitize(window_close, bins) - 1
            bin_indices = np.clip(bin_indices, 0, num_bins - 1)

            volume_per_bin = np.zeros(num_bins)
            for j, bi in enumerate(bin_indices):
                volume_per_bin[bi] += window_volume.iloc[j]

            # POC = price level with highest volume
            poc_bin = np.argmax(volume_per_bin)
            poc.iloc[i] = (bins[poc_bin] + bins[poc_bin + 1]) / 2

            # Value Area (70% of volume)
            total_vol = volume_per_bin.sum()
            sorted_indices = np.argsort(volume_per_bin)[::-1]
            cumsum = 0
            value_area_bins = []

            for idx in sorted_indices:
                cumsum += volume_per_bin[idx]
                value_area_bins.append(idx)
                if cumsum >= total_vol * 0.7:
                    break

            if value_area_bins:
                val.iloc[i] = bins[min(value_area_bins)]
                vah.iloc[i] = bins[max(value_area_bins) + 1]

        result_df = pd.DataFrame({
            "poc": poc,
            "vah": vah,
            "val": val
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "lookback": lookback,
                "num_bins": num_bins,
                "close": close
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        close = result.metadata["close"]
        poc = df["poc"]
        vah = df["vah"]
        val = df["val"]

        return {
            "vp_at_poc": (close >= poc * 0.99) & (close <= poc * 1.01),
            "vp_above_poc": close > poc,
            "vp_below_poc": close < poc,
            "vp_above_vah": close > vah,
            "vp_below_val": close < val,
            "vp_in_value_area": (close >= val) & (close <= vah),
            "vp_poc_cross_up": IndicatorUtils.crossover(close, poc),
            "vp_poc_cross_down": IndicatorUtils.crossunder(close, poc)
        }


class VolumeOscillator(BaseIndicator):
    """
    Volume Oscillator.

    Difference between two volume EMAs, expressed as percentage.
    Shows volume momentum and potential breakouts.
    """

    def __init__(self, params: Dict = None):
        super().__init__("VolumeOscillator", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "fast_period": 5,
            "slow_period": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        volume = df.get("volume", pd.Series(1, index=df.index))

        fast = self.params["fast_period"]
        slow = self.params["slow_period"]

        # EMAs of volume
        fast_ema = IndicatorUtils.ema(volume, fast)
        slow_ema = IndicatorUtils.ema(volume, slow)

        # Oscillator
        vo = ((fast_ema - slow_ema) / slow_ema) * 100

        # Volume relative to average
        vol_avg = volume.rolling(20).mean()
        vol_ratio = volume / vol_avg

        result_df = pd.DataFrame({
            "vo": vo,
            "fast_ema": fast_ema,
            "slow_ema": slow_ema,
            "vol_ratio": vol_ratio
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "fast_period": fast,
                "slow_period": slow
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        vo = df["vo"]
        vol_ratio = df["vol_ratio"]

        return {
            "vo_positive": vo > 0,
            "vo_negative": vo < 0,
            "vo_zero_cross_up": IndicatorUtils.crossover(vo, 0),
            "vo_zero_cross_down": IndicatorUtils.crossunder(vo, 0),
            "vo_strong_positive": vo > 20,
            "vo_strong_negative": vo < -20,
            "volume_surge": vol_ratio > 2.0,
            "volume_drought": vol_ratio < 0.5,
            "volume_increasing": vol_ratio > vol_ratio.shift(1),
            "volume_decreasing": vol_ratio < vol_ratio.shift(1)
        }


class VolumeWeightedMomentum(BaseIndicator):
    """
    Volume-Weighted Momentum.

    Combines price momentum with volume to confirm moves.
    High volume + high momentum = strong move
    Low volume + high momentum = weak/false move
    """

    def __init__(self, params: Dict = None):
        super().__init__("VolumeWeightedMomentum", params)

    @staticmethod
    def get_default_params() -> Dict:
        return {
            "momentum_period": 14,
            "volume_period": 20
        }

    def calculate(self, df: pd.DataFrame) -> IndicatorResult:
        IndicatorUtils.validate_ohlcv(df)

        mom_period = self.params["momentum_period"]
        vol_period = self.params["volume_period"]

        close = df["close"]
        volume = df.get("volume", pd.Series(1, index=df.index))

        # Price momentum (ROC)
        price_momentum = (close / close.shift(mom_period) - 1) * 100

        # Volume ratio
        vol_avg = volume.rolling(vol_period).mean()
        vol_ratio = volume / vol_avg

        # Volume-weighted momentum
        vw_momentum = price_momentum * vol_ratio

        # Smoothed version
        vw_momentum_smooth = IndicatorUtils.ema(vw_momentum, 3)

        result_df = pd.DataFrame({
            "vw_momentum": vw_momentum,
            "vw_momentum_smooth": vw_momentum_smooth,
            "price_momentum": price_momentum,
            "vol_ratio": vol_ratio
        }, index=df.index)

        return IndicatorResult(
            values=result_df,
            metadata={
                "momentum_period": mom_period,
                "volume_period": vol_period
            }
        )

    def generate_signals(self, result: IndicatorResult) -> Dict[str, pd.Series]:
        df = result.values
        vw_mom = df["vw_momentum"]
        price_mom = df["price_momentum"]
        vol_ratio = df["vol_ratio"]

        return {
            "vwm_bullish": vw_mom > 0,
            "vwm_bearish": vw_mom < 0,
            "vwm_strong_bullish": (vw_mom > 0) & (vol_ratio > 1.5),
            "vwm_strong_bearish": (vw_mom < 0) & (vol_ratio > 1.5),
            "vwm_weak_bullish": (price_mom > 0) & (vol_ratio < 0.5),
            "vwm_weak_bearish": (price_mom < 0) & (vol_ratio < 0.5),
            "vwm_zero_cross_up": IndicatorUtils.crossover(vw_mom, 0),
            "vwm_zero_cross_down": IndicatorUtils.crossunder(vw_mom, 0),
            "vwm_climax_up": (price_mom > 10) & (vol_ratio > 3),
            "vwm_climax_down": (price_mom < -10) & (vol_ratio > 3)
        }


def create_volume_indicators(
    custom_params: Dict[str, Dict] = None
) -> Dict[str, BaseIndicator]:
    """
    Create instances of all volume indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    return {
        "obv": OBV(custom_params.get("obv")),
        "cmf": CMF(custom_params.get("cmf")),
        "mfi": MFI(custom_params.get("mfi")),
        "volume_profile": VolumeProfile(custom_params.get("volume_profile")),
        "volume_oscillator": VolumeOscillator(custom_params.get("volume_oscillator")),
        "vw_momentum": VolumeWeightedMomentum(custom_params.get("vw_momentum"))
    }
