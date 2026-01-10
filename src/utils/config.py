"""
Configuration management for ZEC Technical Analysis System.

Centralizes all configuration parameters including:
- API endpoints and rate limits
- Data storage paths
- Analysis parameters
- Timeframe definitions
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class APIConfig:
    """API configuration for data sources."""

    # CoinGecko configuration
    coingecko_base_url: str = "https://api.coingecko.com/api/v3"
    coingecko_rate_limit: int = 10  # calls per minute (free tier)
    coingecko_retry_attempts: int = 3
    coingecko_retry_delay: float = 2.0  # seconds

    # Binance configuration
    binance_base_url: str = "https://api.binance.com/api/v3"
    binance_rate_limit: int = 1200  # weight per minute
    binance_retry_attempts: int = 3
    binance_retry_delay: float = 1.0

    # CCXT fallback exchanges (prioritized)
    ccxt_exchanges: List[str] = field(default_factory=lambda: [
        "kraken",
        "coinbase",
        "kucoin",
        "gate"
    ])

    # Request timeout in seconds
    request_timeout: int = 30


@dataclass
class DataConfig:
    """Data storage and processing configuration."""

    # Base data directory
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "data")

    # Subdirectories
    @property
    def raw_dir(self) -> Path:
        return self.base_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.base_dir / "processed"

    @property
    def features_dir(self) -> Path:
        return self.base_dir / "features"

    # ZEC trading pairs to collect
    zec_pairs: List[str] = field(default_factory=lambda: [
        "ZEC/USDT",
        "ZEC/USD",
        "ZEC/BTC"
    ])

    # Primary pair for analysis
    primary_pair: str = "ZEC/USDT"

    # Correlation assets
    correlation_assets: List[str] = field(default_factory=lambda: [
        "BTC/USDT",
        "ETH/USDT",
        "XMR/USDT",  # Privacy coin peer
        "DASH/USDT"  # Privacy coin peer
    ])


@dataclass
class TimeframeConfig:
    """Timeframe definitions and parameters."""

    # Supported timeframes with their properties
    # Format: {timeframe: (minutes, binance_interval, coingecko_days)}
    timeframes: Dict[str, tuple] = field(default_factory=lambda: {
        "15m": (15, "15m", 1),       # 15 minutes, requires ~96 candles/day
        "1h": (60, "1h", 7),          # 1 hour, ~168 candles/week
        "4h": (240, "4h", 30),        # 4 hours, ~180 candles/month
        "1d": (1440, "1d", 365),      # 1 day, ~365 candles/year
        "1w": (10080, "1w", 1825)     # 1 week, ~5 years of data
    })

    # Minimum data points required for analysis
    min_candles: Dict[str, int] = field(default_factory=lambda: {
        "15m": 500,   # ~5 days
        "1h": 500,    # ~21 days
        "4h": 500,    # ~83 days
        "1d": 365,    # 1 year
        "1w": 104     # 2 years
    })


@dataclass
class AnalysisConfig:
    """Parameters for technical analysis."""

    # Slippage and fees for backtesting
    slippage_pct: float = 0.001  # 0.1%
    trading_fee_pct: float = 0.001  # 0.1% maker/taker

    # Walk-forward optimization parameters
    training_window_days: int = 180  # 6 months
    testing_window_days: int = 60    # 2 months

    # Statistical significance threshold
    p_value_threshold: float = 0.05

    # Indicator correlation threshold for removal
    correlation_threshold: float = 0.7

    # Confidence score thresholds
    confidence_low: int = 50
    confidence_medium: int = 65
    confidence_high: int = 80

    # Market regime detection
    adx_trending_threshold: float = 25.0
    volatility_expansion_threshold: float = 2.0  # Multiple of average ATR


@dataclass
class Config:
    """Master configuration class combining all config sections."""

    api: APIConfig = field(default_factory=APIConfig)
    data: DataConfig = field(default_factory=DataConfig)
    timeframes: TimeframeConfig = field(default_factory=TimeframeConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    # Environment-based overrides
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    def __post_init__(self):
        """Ensure all data directories exist."""
        self.data.base_dir.mkdir(parents=True, exist_ok=True)
        self.data.raw_dir.mkdir(parents=True, exist_ok=True)
        self.data.processed_dir.mkdir(parents=True, exist_ok=True)
        self.data.features_dir.mkdir(parents=True, exist_ok=True)

        # Create timeframe subdirectories
        for tf in self.timeframes.timeframes.keys():
            (self.data.processed_dir / tf).mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls) -> "Config":
        """Load configuration with environment overrides."""
        return cls()


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config
