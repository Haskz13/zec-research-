"""
Logging configuration for ZEC Technical Analysis System.

Provides structured logging with:
- Console output with color coding
- File logging with rotation
- Separate audit logs for data fetches and signals
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
from loguru import logger

# Remove default handler
logger.remove()

# Log directory
LOG_DIR = Path(__file__).parent.parent.parent / "output" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def setup_logger(
    level: str = "INFO",
    log_to_file: bool = True,
    log_to_console: bool = True
) -> None:
    """
    Configure the logging system.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: Whether to write logs to file
        log_to_console: Whether to output logs to console
    """
    # Clear any existing handlers
    logger.remove()

    # Console handler with color
    if log_to_console:
        logger.add(
            sys.stderr,
            level=level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            colorize=True
        )

    # Main log file with rotation
    if log_to_file:
        logger.add(
            LOG_DIR / "zec_analysis_{time:YYYY-MM-DD}.log",
            level=level,
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
            rotation="00:00",  # New file at midnight
            retention="30 days",
            compression="gz"
        )

        # Separate error log
        logger.add(
            LOG_DIR / "errors_{time:YYYY-MM-DD}.log",
            level="ERROR",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
            rotation="00:00",
            retention="90 days",
            compression="gz"
        )


def get_logger(name: str = "zec_analysis"):
    """
    Get a logger instance with the given name.

    Args:
        name: Logger name for context

    Returns:
        Configured logger instance
    """
    return logger.bind(name=name)


class DataFetchLogger:
    """
    Specialized logger for tracking data fetches.
    Creates an audit trail of all data retrieval operations.
    """

    def __init__(self):
        self.log_file = LOG_DIR / "data_fetches.log"

        # Add specific handler for data fetches
        logger.add(
            self.log_file,
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {message}",
            filter=lambda record: record["extra"].get("data_fetch", False),
            rotation="1 week",
            retention="1 year"
        )

    def log_fetch(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        records_fetched: int = 0,
        success: bool = True,
        error_message: Optional[str] = None
    ) -> None:
        """
        Log a data fetch operation.

        Args:
            source: Data source (coingecko, binance, ccxt)
            symbol: Trading pair symbol
            timeframe: Timeframe of data
            start_date: Start of data range
            end_date: End of data range
            records_fetched: Number of records retrieved
            success: Whether fetch was successful
            error_message: Error details if failed
        """
        log_entry = (
            f"FETCH | source={source} | symbol={symbol} | timeframe={timeframe} | "
            f"start={start_date} | end={end_date} | records={records_fetched} | "
            f"success={success}"
        )

        if error_message:
            log_entry += f" | error={error_message}"

        logger.bind(data_fetch=True).info(log_entry)


class SignalLogger:
    """
    Specialized logger for tracking generated signals.
    Maintains history for prediction accuracy analysis.
    """

    def __init__(self):
        self.log_file = LOG_DIR / "signals.log"

        # Add specific handler for signals
        logger.add(
            self.log_file,
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss} | {message}",
            filter=lambda record: record["extra"].get("signal_log", False),
            rotation="1 week",
            retention="1 year"
        )

    def log_signal(
        self,
        timestamp: datetime,
        timeframe: str,
        bull_score: float,
        bear_score: float,
        regime: str,
        confidence: str,
        active_signals: list,
        price_at_signal: float
    ) -> None:
        """
        Log a generated trading signal.

        Args:
            timestamp: Signal generation time
            timeframe: Analysis timeframe
            bull_score: Bullish composite score (0-100)
            bear_score: Bearish composite score (0-100)
            regime: Market regime classification
            confidence: Confidence level (LOW, MEDIUM, HIGH)
            active_signals: List of active indicator signals
            price_at_signal: ZEC price when signal was generated
        """
        log_entry = (
            f"SIGNAL | ts={timestamp.isoformat()} | tf={timeframe} | "
            f"bull={bull_score:.1f} | bear={bear_score:.1f} | "
            f"regime={regime} | confidence={confidence} | "
            f"price={price_at_signal:.4f} | signals={','.join(active_signals)}"
        )

        logger.bind(signal_log=True).info(log_entry)


# Initialize loggers
data_fetch_logger = DataFetchLogger()
signal_logger = SignalLogger()

# Setup default logger
setup_logger()
