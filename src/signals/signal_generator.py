"""
Signal Generator for ZEC Technical Analysis.

Main orchestrator that combines all analysis components:
- Data fetching
- Indicator calculation
- Composite signal building
- Multi-timeframe analysis
- Final signal generation with confidence scores
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

from ..data import DataManager
from ..indicators import SupportResistance
from .composite_builder import CompositeBuilder
from .regime_detector import RegimeDetector, MarketRegime
from ..utils.logger import get_logger, signal_logger
from ..utils.config import get_config

logger = get_logger("signal_generator")


@dataclass
class TimeframeSignal:
    """Signal analysis for a single timeframe."""
    timeframe: str
    bull_score: float
    bear_score: float
    regime: str
    confidence: str
    key_levels: Dict[str, float]
    active_signals: List[str]
    trend_strength: Optional[float] = None
    volatility: Optional[float] = None


@dataclass
class MultiTimeframeAnalysis:
    """Multi-timeframe analysis result."""
    alignment_score: float  # How aligned are timeframes (0-100)
    dominant_bias: str  # BULLISH, BEARISH, NEUTRAL
    conflicts: List[str]  # Timeframe conflicts


@dataclass
class SignalResult:
    """Complete signal analysis result."""
    timestamp: datetime
    current_price: Optional[float]
    timeframes: Dict[str, TimeframeSignal]
    multi_timeframe: MultiTimeframeAnalysis
    recommended_action: Dict[str, Any]


class SignalGenerator:
    """
    Main signal generation engine.

    Combines all analysis components to produce actionable trading signals.
    """

    # Timeframe weights for multi-TF analysis
    TIMEFRAME_WEIGHTS = {
        "15m": 0.5,
        "1h": 1.0,
        "4h": 1.5,
        "1d": 2.0,
        "1w": 1.5
    }

    def __init__(self):
        """Initialize the signal generator."""
        self.config = get_config()
        self.data_manager = DataManager()
        self.composite_builder = CompositeBuilder()

    def analyze_timeframe(
        self,
        df: pd.DataFrame,
        timeframe: str
    ) -> TimeframeSignal:
        """
        Analyze a single timeframe.

        Args:
            df: OHLCV DataFrame
            timeframe: Timeframe identifier

        Returns:
            TimeframeSignal with analysis results
        """
        # Get composite scores
        scores = self.composite_builder.get_current_scores(df)

        # Get key support/resistance levels
        sr = SupportResistance()
        sr_result = sr.calculate(df)
        sr_values = sr_result.values

        key_levels = {
            "support": sr_values["nearest_support"].iloc[-1] if pd.notna(sr_values["nearest_support"].iloc[-1]) else None,
            "resistance": sr_values["nearest_resistance"].iloc[-1] if pd.notna(sr_values["nearest_resistance"].iloc[-1]) else None
        }

        # Combine active signals
        active_signals = scores["active_bull_signals"] + scores["active_bear_signals"]

        return TimeframeSignal(
            timeframe=timeframe,
            bull_score=scores["bull_score"],
            bear_score=scores["bear_score"],
            regime=scores["regime"],
            confidence=scores["confidence"],
            key_levels=key_levels,
            active_signals=active_signals[:10],
            trend_strength=scores["trend_strength"],
            volatility=scores["volatility_level"]
        )

    def analyze_multi_timeframe(
        self,
        timeframe_signals: Dict[str, TimeframeSignal]
    ) -> MultiTimeframeAnalysis:
        """
        Analyze alignment across multiple timeframes.

        Args:
            timeframe_signals: Dict of timeframe to TimeframeSignal

        Returns:
            MultiTimeframeAnalysis with confluence analysis
        """
        if not timeframe_signals:
            return MultiTimeframeAnalysis(
                alignment_score=50,
                dominant_bias="NEUTRAL",
                conflicts=["No timeframe data available"]
            )

        # Calculate weighted bias
        weighted_bull = 0
        weighted_bear = 0
        total_weight = 0
        conflicts = []

        for tf, signal in timeframe_signals.items():
            weight = self.TIMEFRAME_WEIGHTS.get(tf, 1.0)
            weighted_bull += signal.bull_score * weight
            weighted_bear += signal.bear_score * weight
            total_weight += weight

        if total_weight > 0:
            avg_bull = weighted_bull / total_weight
            avg_bear = weighted_bear / total_weight
        else:
            avg_bull = avg_bear = 50

        # Determine dominant bias
        if avg_bull > avg_bear + 15:
            dominant_bias = "BULLISH"
        elif avg_bear > avg_bull + 15:
            dominant_bias = "BEARISH"
        else:
            dominant_bias = "NEUTRAL"

        # Check for conflicts
        bullish_tfs = []
        bearish_tfs = []

        for tf, signal in timeframe_signals.items():
            if signal.bull_score > signal.bear_score + 10:
                bullish_tfs.append(tf)
            elif signal.bear_score > signal.bull_score + 10:
                bearish_tfs.append(tf)

        if bullish_tfs and bearish_tfs:
            conflicts.append(
                f"{','.join(bearish_tfs)} bearish vs {','.join(bullish_tfs)} bullish"
            )

        # Calculate alignment score (how well aligned are the timeframes)
        scores = [s.bull_score - s.bear_score for s in timeframe_signals.values()]
        if len(scores) > 1:
            # Higher alignment = lower standard deviation in bias direction
            std_dev = np.std(scores)
            alignment_score = max(0, min(100, 100 - std_dev))
        else:
            alignment_score = 50

        return MultiTimeframeAnalysis(
            alignment_score=round(alignment_score, 1),
            dominant_bias=dominant_bias,
            conflicts=conflicts
        )

    def generate_recommendation(
        self,
        timeframe_signals: Dict[str, TimeframeSignal],
        mtf_analysis: MultiTimeframeAnalysis
    ) -> Dict[str, Any]:
        """
        Generate trading recommendation.

        Args:
            timeframe_signals: Individual timeframe analyses
            mtf_analysis: Multi-timeframe confluence

        Returns:
            Dict with recommendation details
        """
        # Count timeframes by bias
        bullish_count = sum(
            1 for s in timeframe_signals.values()
            if s.bull_score > s.bear_score + 5
        )
        bearish_count = sum(
            1 for s in timeframe_signals.values()
            if s.bear_score > s.bull_score + 5
        )
        total_tfs = len(timeframe_signals)

        # Determine bias and confidence
        if mtf_analysis.dominant_bias == "BULLISH" and bullish_count >= total_tfs * 0.6:
            bias = "LONG"
            if mtf_analysis.alignment_score > 70 and bullish_count == total_tfs:
                confidence = "HIGH"
            elif mtf_analysis.alignment_score > 50:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
        elif mtf_analysis.dominant_bias == "BEARISH" and bearish_count >= total_tfs * 0.6:
            bias = "SHORT"
            if mtf_analysis.alignment_score > 70 and bearish_count == total_tfs:
                confidence = "HIGH"
            elif mtf_analysis.alignment_score > 50:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
        else:
            bias = "NEUTRAL"
            confidence = "LOW"

        # Build reasoning
        reasoning_parts = []
        reasoning_parts.append(f"{bullish_count}/{total_tfs} timeframes bullish")

        # Check for strong signals in key timeframes
        for tf in ["4h", "1d"]:
            if tf in timeframe_signals:
                sig = timeframe_signals[tf]
                if sig.bull_score > 70:
                    reasoning_parts.append(f"{tf} strong bullish")
                elif sig.bear_score > 70:
                    reasoning_parts.append(f"{tf} strong bearish")

        # Add conflict warnings
        if mtf_analysis.conflicts:
            reasoning_parts.append(f"Conflicts: {mtf_analysis.conflicts[0]}")

        return {
            "bias": bias,
            "confidence": confidence,
            "reasoning": ", ".join(reasoning_parts)
        }

    def get_signals(
        self,
        timeframes: List[str] = None,
        force_refresh: bool = False
    ) -> SignalResult:
        """
        Get complete signal analysis for all timeframes.

        Args:
            timeframes: List of timeframes to analyze (default: all)
            force_refresh: Force data refresh

        Returns:
            SignalResult with complete analysis
        """
        timeframes = timeframes or list(self.config.timeframes.timeframes.keys())

        # Fetch data and analyze each timeframe
        timeframe_signals = {}

        for tf in timeframes:
            try:
                df = self.data_manager.fetch_timeframe_data(tf, force_refresh=force_refresh)

                if df is None or len(df) < 50:
                    logger.warning(f"Insufficient data for {tf}")
                    continue

                signal = self.analyze_timeframe(df, tf)
                timeframe_signals[tf] = signal

                # Log the signal
                if df is not None and len(df) > 0:
                    signal_logger.log_signal(
                        timestamp=datetime.now(),
                        timeframe=tf,
                        bull_score=signal.bull_score,
                        bear_score=signal.bear_score,
                        regime=signal.regime,
                        confidence=signal.confidence,
                        active_signals=signal.active_signals[:5],
                        price_at_signal=df["close"].iloc[-1]
                    )

            except Exception as e:
                logger.error(f"Error analyzing {tf}: {e}")
                continue

        # Multi-timeframe analysis
        mtf_analysis = self.analyze_multi_timeframe(timeframe_signals)

        # Generate recommendation
        recommendation = self.generate_recommendation(timeframe_signals, mtf_analysis)

        # Get current price
        price_info = self.data_manager.get_latest_price()
        current_price = None
        if price_info:
            current_price = price_info.get("last_price") or price_info.get("price")

        return SignalResult(
            timestamp=datetime.now(),
            current_price=current_price,
            timeframes=timeframe_signals,
            multi_timeframe=mtf_analysis,
            recommended_action=recommendation
        )

    def get_signals_dict(
        self,
        timeframes: List[str] = None,
        force_refresh: bool = False
    ) -> Dict:
        """
        Get signals as a dictionary (for JSON serialization).

        Args:
            timeframes: List of timeframes to analyze
            force_refresh: Force data refresh

        Returns:
            Dict representation of signals
        """
        result = self.get_signals(timeframes, force_refresh)

        return {
            "timestamp": result.timestamp.isoformat(),
            "current_price": result.current_price,
            "timeframes": {
                tf: {
                    "bull_score": sig.bull_score,
                    "bear_score": sig.bear_score,
                    "regime": sig.regime,
                    "confidence": sig.confidence,
                    "key_levels": sig.key_levels,
                    "active_signals": sig.active_signals,
                    "trend_strength": sig.trend_strength,
                    "volatility": sig.volatility
                }
                for tf, sig in result.timeframes.items()
            },
            "multi_timeframe_confluence": {
                "alignment_score": result.multi_timeframe.alignment_score,
                "dominant_bias": result.multi_timeframe.dominant_bias,
                "conflicts": result.multi_timeframe.conflicts
            },
            "recommended_action": result.recommended_action
        }

    def update_data(self) -> Dict[str, int]:
        """Update all data sources."""
        return self.data_manager.update_data()


def create_signal_generator() -> SignalGenerator:
    """Create a signal generator instance."""
    return SignalGenerator()
