# Indicator modules for ZEC Technical Analysis

from .base import BaseIndicator, IndicatorResult, IndicatorUtils, SignalStats

from .momentum import (
    RSI,
    StochasticRSI,
    MACD,
    ROC,
    WilliamsR,
    CCI,
    create_momentum_indicators
)

from .trend import (
    EMARibbon,
    Ichimoku,
    ADX,
    Supertrend,
    VWAP,
    LinearRegression,
    create_trend_indicators
)

from .volatility import (
    BollingerBands,
    ATRIndicator,
    KeltnerChannels,
    HistoricalVolatility,
    VolatilityRatio,
    TTMSqueeze,
    create_volatility_indicators
)

from .volume import (
    OBV,
    CMF,
    MFI,
    VolumeProfile,
    VolumeOscillator,
    VolumeWeightedMomentum,
    create_volume_indicators
)

from .market_structure import (
    SwingPoints,
    SupportResistance,
    FibonacciLevels,
    FairValueGap,
    CorrelationAnalysis,
    create_market_structure_indicators
)


def create_all_indicators(custom_params=None):
    """
    Create instances of all available indicators.

    Args:
        custom_params: Optional dict of {indicator_name: params}

    Returns:
        Dict mapping indicator names to instances
    """
    custom_params = custom_params or {}

    all_indicators = {}
    all_indicators.update(create_momentum_indicators(custom_params))
    all_indicators.update(create_trend_indicators(custom_params))
    all_indicators.update(create_volatility_indicators(custom_params))
    all_indicators.update(create_volume_indicators(custom_params))
    all_indicators.update(create_market_structure_indicators(custom_params))

    return all_indicators
