# Signal modules for ZEC Technical Analysis

from .regime_detector import (
    RegimeDetector,
    MarketRegime,
    RegimeResult,
    create_regime_detector
)

from .composite_builder import (
    CompositeBuilder,
    CompositeScore,
    SignalWeight,
    create_composite_builder
)

from .signal_generator import (
    SignalGenerator,
    SignalResult,
    TimeframeSignal,
    MultiTimeframeAnalysis,
    create_signal_generator
)
