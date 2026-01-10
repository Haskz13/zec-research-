"""
Market Regime Detection for ZEC Technical Analysis.

Classifies market conditions into regimes:
- TRENDING_UP: Strong upward trend
- TRENDING_DOWN: Strong downward trend
- RANGING_TIGHT: Low volatility consolidation
- RANGING_WIDE: Higher volatility range-bound
- HIGH_VOLATILITY_EXPANSION: Breakout/breakdown conditions

Regime detection is critical for proper signal interpretation.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from ..indicators import ADX, ATRIndicator, BollingerBands, SwingPoints
from ..utils.logger import get_logger

logger = get_logger("regime_detector")


class MarketRegime(Enum):
    """Market regime classifications."""
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING_TIGHT = "RANGING_TIGHT"
    RANGING_WIDE = "RANGING_WIDE"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    UNKNOWN = "UNKNOWN"


@dataclass
class RegimeResult:
    """Result of regime detection."""
    regime: MarketRegime
    confidence: float  # 0-100
    trend_strength: float  # ADX value
    volatility_level: float  # Normalized volatility
    regime_duration: int  # Bars in current regime
    supporting_signals: List[str]


class RegimeDetector:
    """
    Detects market regime using multiple indicators.

    Combines:
    - ADX for trend strength
    - ATR for volatility level
    - Bollinger Band width for consolidation detection
    - Swing points for trend direction
    """

    def __init__(self, params: Dict = None):
        """
        Initialize the regime detector.

        Args:
            params: Configuration parameters
        """
        self.params = params or self._default_params()

        # Initialize indicators
        self.adx = ADX({"period": self.params["adx_period"]})
        self.atr = ATRIndicator({"period": self.params["atr_period"]})
        self.bb = BollingerBands({"period": self.params["bb_period"]})
        self.swing = SwingPoints({"order": self.params["swing_order"]})

    @staticmethod
    def _default_params() -> Dict:
        """Default parameters for regime detection."""
        return {
            "adx_period": 14,
            "atr_period": 14,
            "bb_period": 20,
            "swing_order": 5,
            # Thresholds
            "adx_strong_trend": 25,
            "adx_weak_trend": 20,
            "volatility_expansion_mult": 1.5,
            "volatility_contraction_mult": 0.7,
            "bb_squeeze_percentile": 20
        }

    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect market regime for each bar.

        Args:
            df: OHLCV DataFrame

        Returns:
            DataFrame with regime classifications
        """
        # Calculate all required indicators
        adx_result = self.adx.calculate(df)
        atr_result = self.atr.calculate(df)
        bb_result = self.bb.calculate(df)
        swing_result = self.swing.calculate(df)

        adx_val = adx_result.values["adx"]
        plus_di = adx_result.values["plus_di"]
        minus_di = adx_result.values["minus_di"]
        atr_norm = atr_result.values["atr_normalized"]
        bb_width = bb_result.values["bandwidth"]
        swing_trend = swing_result.values["trend"]

        # Calculate regime for each bar
        regime = pd.Series(MarketRegime.UNKNOWN, index=df.index)
        confidence = pd.Series(50.0, index=df.index)
        supporting = pd.Series("", index=df.index)

        for i in range(len(df)):
            if pd.isna(adx_val.iloc[i]) or pd.isna(atr_norm.iloc[i]):
                continue

            curr_adx = adx_val.iloc[i]
            curr_di_plus = plus_di.iloc[i] if pd.notna(plus_di.iloc[i]) else 0
            curr_di_minus = minus_di.iloc[i] if pd.notna(minus_di.iloc[i]) else 0
            curr_atr_norm = atr_norm.iloc[i]
            curr_bb_width = bb_width.iloc[i] if pd.notna(bb_width.iloc[i]) else 0
            curr_swing_trend = swing_trend.iloc[i] if pd.notna(swing_trend.iloc[i]) else 0

            signals = []

            # Determine regime
            if curr_atr_norm > self.params["volatility_expansion_mult"]:
                # High volatility expansion
                regime.iloc[i] = MarketRegime.HIGH_VOLATILITY
                confidence.iloc[i] = min(100, 50 + curr_atr_norm * 20)
                signals.append("vol_expansion")

            elif curr_adx > self.params["adx_strong_trend"]:
                # Strong trend
                if curr_di_plus > curr_di_minus:
                    regime.iloc[i] = MarketRegime.TRENDING_UP
                    signals.append("adx_strong")
                    signals.append("di_bullish")
                else:
                    regime.iloc[i] = MarketRegime.TRENDING_DOWN
                    signals.append("adx_strong")
                    signals.append("di_bearish")

                # Confidence based on ADX strength and DI separation
                di_diff = abs(curr_di_plus - curr_di_minus)
                confidence.iloc[i] = min(100, 50 + curr_adx + di_diff * 0.5)

            elif curr_adx < self.params["adx_weak_trend"]:
                # Ranging market - check volatility
                if curr_atr_norm < self.params["volatility_contraction_mult"]:
                    regime.iloc[i] = MarketRegime.RANGING_TIGHT
                    signals.append("adx_weak")
                    signals.append("vol_low")
                else:
                    regime.iloc[i] = MarketRegime.RANGING_WIDE
                    signals.append("adx_weak")

                confidence.iloc[i] = max(30, 70 - curr_adx * 2)

            else:
                # Moderate trend - use swing point trend
                if curr_swing_trend > 0:
                    regime.iloc[i] = MarketRegime.TRENDING_UP
                    signals.append("swing_uptrend")
                elif curr_swing_trend < 0:
                    regime.iloc[i] = MarketRegime.TRENDING_DOWN
                    signals.append("swing_downtrend")
                else:
                    regime.iloc[i] = MarketRegime.RANGING_WIDE

                confidence.iloc[i] = 50 + curr_adx

            supporting.iloc[i] = ",".join(signals)

        # Calculate regime duration
        duration = self._calculate_duration(regime)

        result_df = pd.DataFrame({
            "regime": regime,
            "regime_str": regime.apply(lambda x: x.value),
            "confidence": confidence,
            "trend_strength": adx_val,
            "volatility_level": atr_norm,
            "regime_duration": duration,
            "supporting_signals": supporting
        }, index=df.index)

        return result_df

    def _calculate_duration(self, regime: pd.Series) -> pd.Series:
        """Calculate how many bars in current regime."""
        duration = pd.Series(1, index=regime.index)

        for i in range(1, len(regime)):
            if regime.iloc[i] == regime.iloc[i - 1]:
                duration.iloc[i] = duration.iloc[i - 1] + 1
            else:
                duration.iloc[i] = 1

        return duration

    def get_current_regime(self, df: pd.DataFrame) -> RegimeResult:
        """
        Get the current market regime.

        Args:
            df: OHLCV DataFrame

        Returns:
            RegimeResult for the most recent bar
        """
        regime_df = self.detect(df)
        last = regime_df.iloc[-1]

        return RegimeResult(
            regime=last["regime"],
            confidence=last["confidence"],
            trend_strength=last["trend_strength"],
            volatility_level=last["volatility_level"],
            regime_duration=last["regime_duration"],
            supporting_signals=last["supporting_signals"].split(",") if last["supporting_signals"] else []
        )

    def get_regime_summary(self, df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for regime detection.

        Args:
            df: OHLCV DataFrame

        Returns:
            Dict with regime distribution and statistics
        """
        regime_df = self.detect(df)

        # Count regime distribution
        regime_counts = regime_df["regime_str"].value_counts()
        total = len(regime_df)

        distribution = {
            regime: count / total * 100
            for regime, count in regime_counts.items()
        }

        # Calculate average duration per regime
        avg_duration = regime_df.groupby("regime_str")["regime_duration"].mean().to_dict()

        # Current regime info
        current = self.get_current_regime(df)

        return {
            "current_regime": current.regime.value,
            "current_confidence": current.confidence,
            "regime_distribution_pct": distribution,
            "avg_regime_duration": avg_duration,
            "total_bars": total
        }


def create_regime_detector(params: Dict = None) -> RegimeDetector:
    """Create a regime detector instance."""
    return RegimeDetector(params)
