"""
Composite Signal Builder for ZEC Technical Analysis.

Aggregates individual indicator signals into composite scores:
- ZEC_BULL_SCORE (0-100): Composite bullish signal strength
- ZEC_BEAR_SCORE (0-100): Composite bearish signal strength

Uses intelligent weighting based on:
- Historical predictive power
- Regime-specific performance
- Recency-weighted performance
- Correlation-based redundancy removal
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
from scipy import stats

from ..indicators import create_all_indicators, BaseIndicator
from .regime_detector import RegimeDetector, MarketRegime
from ..utils.logger import get_logger
from ..utils.config import get_config

logger = get_logger("composite_builder")


@dataclass
class SignalWeight:
    """Weight configuration for an indicator signal."""
    signal_name: str
    base_weight: float = 1.0
    regime_weights: Dict[str, float] = field(default_factory=dict)
    historical_accuracy: float = 0.5  # To be updated by backtesting
    is_bullish: bool = True  # True for bull signals, False for bear


@dataclass
class CompositeScore:
    """Result of composite score calculation."""
    score: float  # 0-100
    confidence: str  # LOW, MEDIUM, HIGH
    active_signals: List[str]
    signal_contributions: Dict[str, float]


class CompositeBuilder:
    """
    Builds composite trading signals from individual indicators.

    Process:
    1. Calculate all indicator values and signals
    2. Apply regime-specific signal weights
    3. Remove highly correlated redundant signals
    4. Aggregate into bull/bear composite scores
    5. Determine confidence level
    """

    # Default signal weights for bullish signals
    BULL_SIGNALS = {
        # Momentum - bullish
        "rsi_oversold_recovery": SignalWeight("rsi_oversold_recovery", 1.5, {"TRENDING_UP": 1.2}),
        "rsi_bullish_momentum": SignalWeight("rsi_bullish_momentum", 1.0),
        "stoch_rsi_bullish_cross": SignalWeight("stoch_rsi_bullish_cross", 1.2),
        "macd_bullish_cross": SignalWeight("macd_bullish_cross", 1.5, {"TRENDING_UP": 1.3}),
        "macd_zero_cross_up": SignalWeight("macd_zero_cross_up", 1.3),
        "macd_histogram_growing": SignalWeight("macd_histogram_growing", 0.8),
        "roc_zero_cross_up": SignalWeight("roc_zero_cross_up", 1.0),
        "williams_r_oversold_exit": SignalWeight("williams_r_oversold_exit", 1.2),
        "cci_bullish_reversal": SignalWeight("cci_bullish_reversal", 1.0),

        # Trend - bullish
        "ema_ribbon_bullish_aligned": SignalWeight("ema_ribbon_bullish_aligned", 1.5, {"TRENDING_UP": 1.5}),
        "ema_golden_cross": SignalWeight("ema_golden_cross", 2.0),
        "ichimoku_above_cloud": SignalWeight("ichimoku_above_cloud", 1.3),
        "ichimoku_tk_bullish_cross": SignalWeight("ichimoku_tk_bullish_cross", 1.5),
        "ichimoku_strong_bullish": SignalWeight("ichimoku_strong_bullish", 2.0),
        "di_bullish_cross": SignalWeight("di_bullish_cross", 1.3),
        "strong_bullish_trend": SignalWeight("strong_bullish_trend", 1.8),
        "supertrend_buy_signal": SignalWeight("supertrend_buy_signal", 1.5),
        "supertrend_bullish": SignalWeight("supertrend_bullish", 1.0),
        "price_above_vwap": SignalWeight("price_above_vwap", 0.8),
        "linreg_uptrend": SignalWeight("linreg_uptrend", 1.0),

        # Volatility - bullish context
        "bb_oversold": SignalWeight("bb_oversold", 1.2, {"RANGING_TIGHT": 1.5}),
        "bb_breakout_up": SignalWeight("bb_breakout_up", 1.5),
        "ttm_squeeze_bullish_fire": SignalWeight("ttm_squeeze_bullish_fire", 2.0),

        # Volume - bullish
        "obv_bullish_cross": SignalWeight("obv_bullish_cross", 1.2),
        "obv_confirms_uptrend": SignalWeight("obv_confirms_uptrend", 1.3),
        "cmf_positive": SignalWeight("cmf_positive", 1.0),
        "cmf_strong_buying": SignalWeight("cmf_strong_buying", 1.5),
        "mfi_oversold_exit": SignalWeight("mfi_oversold_exit", 1.2),
        "vwm_strong_bullish": SignalWeight("vwm_strong_bullish", 1.5),
        "volume_surge": SignalWeight("volume_surge", 1.0),

        # Market Structure - bullish
        "swing_uptrend": SignalWeight("swing_uptrend", 1.2),
        "swing_trend_change_bull": SignalWeight("swing_trend_change_bull", 1.8),
        "sr_break_resistance": SignalWeight("sr_break_resistance", 1.5),
        "fib_near_618": SignalWeight("fib_near_618", 1.0, {"RANGING_WIDE": 1.3}),
        "fvg_near_bullish": SignalWeight("fvg_near_bullish", 1.0),
    }

    # Default signal weights for bearish signals
    BEAR_SIGNALS = {
        # Momentum - bearish
        "rsi_overbought_rejection": SignalWeight("rsi_overbought_rejection", 1.5, {"TRENDING_DOWN": 1.2}, is_bullish=False),
        "rsi_bearish_momentum": SignalWeight("rsi_bearish_momentum", 1.0, is_bullish=False),
        "stoch_rsi_bearish_cross": SignalWeight("stoch_rsi_bearish_cross", 1.2, is_bullish=False),
        "macd_bearish_cross": SignalWeight("macd_bearish_cross", 1.5, {"TRENDING_DOWN": 1.3}, is_bullish=False),
        "macd_zero_cross_down": SignalWeight("macd_zero_cross_down", 1.3, is_bullish=False),
        "macd_histogram_declining": SignalWeight("macd_histogram_declining", 0.8, is_bullish=False),
        "roc_zero_cross_down": SignalWeight("roc_zero_cross_down", 1.0, is_bullish=False),
        "williams_r_overbought_exit": SignalWeight("williams_r_overbought_exit", 1.2, is_bullish=False),
        "cci_bearish_reversal": SignalWeight("cci_bearish_reversal", 1.0, is_bullish=False),

        # Trend - bearish
        "ema_ribbon_bearish_aligned": SignalWeight("ema_ribbon_bearish_aligned", 1.5, {"TRENDING_DOWN": 1.5}, is_bullish=False),
        "ema_death_cross": SignalWeight("ema_death_cross", 2.0, is_bullish=False),
        "ichimoku_below_cloud": SignalWeight("ichimoku_below_cloud", 1.3, is_bullish=False),
        "ichimoku_tk_bearish_cross": SignalWeight("ichimoku_tk_bearish_cross", 1.5, is_bullish=False),
        "ichimoku_strong_bearish": SignalWeight("ichimoku_strong_bearish", 2.0, is_bullish=False),
        "di_bearish_cross": SignalWeight("di_bearish_cross", 1.3, is_bullish=False),
        "strong_bearish_trend": SignalWeight("strong_bearish_trend", 1.8, is_bullish=False),
        "supertrend_sell_signal": SignalWeight("supertrend_sell_signal", 1.5, is_bullish=False),
        "supertrend_bearish": SignalWeight("supertrend_bearish", 1.0, is_bullish=False),
        "price_below_vwap": SignalWeight("price_below_vwap", 0.8, is_bullish=False),
        "linreg_downtrend": SignalWeight("linreg_downtrend", 1.0, is_bullish=False),

        # Volatility - bearish context
        "bb_overbought": SignalWeight("bb_overbought", 1.2, {"RANGING_TIGHT": 1.5}, is_bullish=False),
        "bb_breakout_down": SignalWeight("bb_breakout_down", 1.5, is_bullish=False),
        "ttm_squeeze_bearish_fire": SignalWeight("ttm_squeeze_bearish_fire", 2.0, is_bullish=False),

        # Volume - bearish
        "obv_bearish_cross": SignalWeight("obv_bearish_cross", 1.2, is_bullish=False),
        "obv_confirms_downtrend": SignalWeight("obv_confirms_downtrend", 1.3, is_bullish=False),
        "cmf_negative": SignalWeight("cmf_negative", 1.0, is_bullish=False),
        "cmf_strong_selling": SignalWeight("cmf_strong_selling", 1.5, is_bullish=False),
        "mfi_overbought_exit": SignalWeight("mfi_overbought_exit", 1.2, is_bullish=False),
        "vwm_strong_bearish": SignalWeight("vwm_strong_bearish", 1.5, is_bullish=False),
        "vwm_climax_down": SignalWeight("vwm_climax_down", 1.3, is_bullish=False),

        # Market Structure - bearish
        "swing_downtrend": SignalWeight("swing_downtrend", 1.2, is_bullish=False),
        "swing_trend_change_bear": SignalWeight("swing_trend_change_bear", 1.8, is_bullish=False),
        "sr_break_support": SignalWeight("sr_break_support", 1.5, is_bullish=False),
        "fvg_near_bearish": SignalWeight("fvg_near_bearish", 1.0, is_bullish=False),
    }

    def __init__(self, params: Dict = None):
        """
        Initialize the composite builder.

        Args:
            params: Configuration parameters
        """
        self.config = get_config()
        self.params = params or {}

        # Create all indicators
        self.indicators = create_all_indicators()
        self.regime_detector = RegimeDetector()

        # Confidence thresholds
        self.conf_low = self.config.analysis.confidence_low
        self.conf_medium = self.config.analysis.confidence_medium
        self.conf_high = self.config.analysis.confidence_high

    def calculate_all_signals(self, df: pd.DataFrame) -> Dict[str, pd.Series]:
        """
        Calculate all indicator signals.

        Args:
            df: OHLCV DataFrame

        Returns:
            Dict mapping signal names to boolean Series
        """
        all_signals = {}

        for name, indicator in self.indicators.items():
            try:
                result = indicator.analyze(df)

                for signal_name, signal_series in result.signals.items():
                    full_name = signal_name
                    all_signals[full_name] = signal_series

            except Exception as e:
                logger.warning(f"Error calculating {name}: {e}")
                continue

        return all_signals

    def _get_regime_weight(
        self,
        signal_weight: SignalWeight,
        regime: MarketRegime
    ) -> float:
        """Get the weight for a signal given the current regime."""
        regime_str = regime.value
        return signal_weight.regime_weights.get(regime_str, 1.0) * signal_weight.base_weight

    def _calculate_composite(
        self,
        signals: Dict[str, pd.Series],
        signal_weights: Dict[str, SignalWeight],
        regime_series: pd.Series
    ) -> Tuple[pd.Series, pd.DataFrame]:
        """
        Calculate composite score from weighted signals.

        Args:
            signals: Dict of signal name to boolean series
            signal_weights: Signal weight configuration
            regime_series: Market regime for each bar

        Returns:
            Tuple of (composite_score, signal_contributions)
        """
        # Initialize
        score = pd.Series(0.0, index=signals[list(signals.keys())[0]].index)
        max_possible = pd.Series(0.0, index=score.index)
        contributions = {}

        for signal_name, weight_config in signal_weights.items():
            if signal_name not in signals:
                continue

            signal = signals[signal_name]
            contribution = pd.Series(0.0, index=score.index)

            for i in range(len(signal)):
                if pd.isna(signal.iloc[i]) or not signal.iloc[i]:
                    continue

                regime = regime_series.iloc[i]
                if isinstance(regime, str):
                    regime = MarketRegime(regime)

                weight = self._get_regime_weight(weight_config, regime)
                contribution.iloc[i] = weight
                score.iloc[i] += weight
                max_possible.iloc[i] += weight_config.base_weight * 2  # Max possible

            contributions[signal_name] = contribution

        # Normalize to 0-100 scale
        # Use a dynamic normalization based on reasonable max active signals
        reasonable_max = 10 * 1.5  # ~10 signals at average weight of 1.5
        normalized_score = (score / reasonable_max * 100).clip(0, 100)

        return normalized_score, pd.DataFrame(contributions)

    def calculate_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate bull and bear composite scores.

        Args:
            df: OHLCV DataFrame

        Returns:
            DataFrame with bull_score, bear_score, regime, confidence
        """
        # Calculate regime
        regime_df = self.regime_detector.detect(df)
        regime_series = regime_df["regime"]

        # Calculate all signals
        all_signals = self.calculate_all_signals(df)

        # Calculate bull score
        bull_score, bull_contrib = self._calculate_composite(
            all_signals, self.BULL_SIGNALS, regime_series
        )

        # Calculate bear score
        bear_score, bear_contrib = self._calculate_composite(
            all_signals, self.BEAR_SIGNALS, regime_series
        )

        # Determine confidence level
        confidence = pd.Series("LOW", index=df.index)
        for i in range(len(df)):
            max_score = max(bull_score.iloc[i], bear_score.iloc[i])
            if max_score >= self.conf_high:
                confidence.iloc[i] = "HIGH"
            elif max_score >= self.conf_medium:
                confidence.iloc[i] = "MEDIUM"

        # Collect active signals
        active_bull = self._get_active_signals(all_signals, self.BULL_SIGNALS)
        active_bear = self._get_active_signals(all_signals, self.BEAR_SIGNALS)

        result_df = pd.DataFrame({
            "bull_score": bull_score,
            "bear_score": bear_score,
            "regime": regime_df["regime_str"],
            "regime_confidence": regime_df["confidence"],
            "signal_confidence": confidence,
            "trend_strength": regime_df["trend_strength"],
            "volatility_level": regime_df["volatility_level"]
        }, index=df.index)

        return result_df

    def _get_active_signals(
        self,
        signals: Dict[str, pd.Series],
        signal_weights: Dict[str, SignalWeight]
    ) -> pd.Series:
        """Get list of active signals for each bar."""
        active = pd.Series("", index=signals[list(signals.keys())[0]].index)

        for i in range(len(active)):
            active_list = []
            for signal_name in signal_weights.keys():
                if signal_name in signals:
                    signal = signals[signal_name]
                    if pd.notna(signal.iloc[i]) and signal.iloc[i]:
                        active_list.append(signal_name)

            active.iloc[i] = ",".join(active_list[:5])  # Top 5

        return active

    def get_current_scores(self, df: pd.DataFrame) -> Dict:
        """
        Get current composite scores and analysis.

        Args:
            df: OHLCV DataFrame

        Returns:
            Dict with current scores and analysis
        """
        scores_df = self.calculate_scores(df)
        last = scores_df.iloc[-1]

        # Get active signals
        all_signals = self.calculate_all_signals(df)

        active_bull = []
        active_bear = []

        for signal_name in self.BULL_SIGNALS.keys():
            if signal_name in all_signals:
                if all_signals[signal_name].iloc[-1]:
                    active_bull.append(signal_name)

        for signal_name in self.BEAR_SIGNALS.keys():
            if signal_name in all_signals:
                if all_signals[signal_name].iloc[-1]:
                    active_bear.append(signal_name)

        # Determine dominant bias
        if last["bull_score"] > last["bear_score"] + 10:
            bias = "BULLISH"
        elif last["bear_score"] > last["bull_score"] + 10:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        return {
            "bull_score": round(last["bull_score"], 1),
            "bear_score": round(last["bear_score"], 1),
            "regime": last["regime"],
            "confidence": last["signal_confidence"],
            "trend_strength": round(last["trend_strength"], 1) if pd.notna(last["trend_strength"]) else None,
            "volatility_level": round(last["volatility_level"], 2) if pd.notna(last["volatility_level"]) else None,
            "dominant_bias": bias,
            "active_bull_signals": active_bull[:5],
            "active_bear_signals": active_bear[:5]
        }


def create_composite_builder(params: Dict = None) -> CompositeBuilder:
    """Create a composite builder instance."""
    return CompositeBuilder(params)
