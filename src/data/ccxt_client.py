"""
CCXT Client for fallback data collection.

Uses the CCXT library to access multiple exchanges when
primary sources (CoinGecko, Binance) are unavailable.
"""

import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
from pathlib import Path

try:
    import ccxt
    CCXT_AVAILABLE = True
except ImportError:
    CCXT_AVAILABLE = False

from ..utils.config import get_config
from ..utils.logger import get_logger, data_fetch_logger

logger = get_logger("ccxt")


class CCXTClient:
    """
    Client for fetching ZEC data using CCXT library.

    Features:
    - Multi-exchange support with priority order
    - Automatic fallback between exchanges
    - Unified data format
    - Exchange availability detection
    """

    # Trading pairs to look for (in priority order)
    ZEC_PAIRS = ["ZEC/USDT", "ZEC/USD", "ZEC/BUSD"]

    # Correlation pairs
    CORRELATION_PAIRS = {
        "BTC": ["BTC/USDT", "BTC/USD"],
        "ETH": ["ETH/USDT", "ETH/USD"],
        "XMR": ["XMR/USDT", "XMR/USD"],
        "DASH": ["DASH/USDT", "DASH/USD"]
    }

    # Timeframe mapping
    TIMEFRAMES = {
        "15m": "15m",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
        "1w": "1w"
    }

    def __init__(self, preferred_exchanges: List[str] = None):
        """
        Initialize the CCXT client.

        Args:
            preferred_exchanges: List of exchange IDs to try (in order)
        """
        if not CCXT_AVAILABLE:
            logger.error("CCXT library not installed. Install with: pip install ccxt")
            self.available = False
            return

        self.available = True
        self.config = get_config()

        # Set exchange priority
        self.exchange_priority = preferred_exchanges or self.config.api.ccxt_exchanges

        # Track working exchanges
        self._working_exchanges: Dict[str, ccxt.Exchange] = {}
        self._failed_exchanges: set = set()

        # Storage path
        self.raw_dir = self.config.data.raw_dir / "ccxt_fallback"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_exchange(self, exchange_id: str) -> Optional[ccxt.Exchange]:
        """
        Get or create an exchange instance.

        Args:
            exchange_id: CCXT exchange identifier

        Returns:
            Exchange instance or None if failed
        """
        if exchange_id in self._failed_exchanges:
            return None

        if exchange_id in self._working_exchanges:
            return self._working_exchanges[exchange_id]

        try:
            # Create exchange instance
            exchange_class = getattr(ccxt, exchange_id, None)
            if exchange_class is None:
                logger.error(f"Unknown exchange: {exchange_id}")
                self._failed_exchanges.add(exchange_id)
                return None

            exchange = exchange_class({
                "enableRateLimit": True,
                "timeout": self.config.api.request_timeout * 1000
            })

            # Load markets
            exchange.load_markets()

            self._working_exchanges[exchange_id] = exchange
            logger.info(f"Connected to {exchange_id}")
            return exchange

        except Exception as e:
            logger.warning(f"Failed to connect to {exchange_id}: {e}")
            self._failed_exchanges.add(exchange_id)
            return None

    def _find_symbol(
        self,
        exchange: ccxt.Exchange,
        symbol_options: List[str]
    ) -> Optional[str]:
        """
        Find an available symbol from options list.

        Args:
            exchange: CCXT exchange instance
            symbol_options: List of symbol variants to try

        Returns:
            First available symbol or None
        """
        for symbol in symbol_options:
            if symbol in exchange.symbols:
                return symbol
        return None

    def _fetch_ohlcv(
        self,
        exchange: ccxt.Exchange,
        symbol: str,
        timeframe: str,
        since: Optional[int] = None,
        limit: int = 1000
    ) -> Optional[List]:
        """
        Fetch OHLCV data from exchange.

        Args:
            exchange: CCXT exchange instance
            symbol: Trading pair symbol
            timeframe: CCXT timeframe string
            since: Start timestamp in milliseconds
            limit: Max candles to fetch

        Returns:
            List of OHLCV data or None
        """
        try:
            if not exchange.has["fetchOHLCV"]:
                logger.warning(f"{exchange.id} does not support fetchOHLCV")
                return None

            if timeframe not in exchange.timeframes:
                logger.warning(f"{exchange.id} does not support {timeframe} timeframe")
                return None

            ohlcv = exchange.fetch_ohlcv(
                symbol,
                timeframe=timeframe,
                since=since,
                limit=limit
            )

            return ohlcv

        except ccxt.NetworkError as e:
            logger.warning(f"Network error on {exchange.id}: {e}")
            return None

        except ccxt.ExchangeError as e:
            logger.warning(f"Exchange error on {exchange.id}: {e}")
            return None

        except Exception as e:
            logger.error(f"Unexpected error fetching from {exchange.id}: {e}")
            return None

    def get_ohlcv(
        self,
        symbol_options: List[str] = None,
        timeframe: str = "1h",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> Optional[pd.DataFrame]:
        """
        Get OHLCV data, trying multiple exchanges until success.

        Args:
            symbol_options: List of symbol variants to try
            timeframe: Timeframe for candles
            start_time: Start of period
            end_time: End of period

        Returns:
            DataFrame with OHLCV data or None
        """
        if not self.available:
            return None

        symbol_options = symbol_options or self.ZEC_PAIRS

        # Convert times to milliseconds
        since = int(start_time.timestamp() * 1000) if start_time else None
        until = int(end_time.timestamp() * 1000) if end_time else int(datetime.now().timestamp() * 1000)

        for exchange_id in self.exchange_priority:
            exchange = self._get_exchange(exchange_id)
            if exchange is None:
                continue

            symbol = self._find_symbol(exchange, symbol_options)
            if symbol is None:
                logger.debug(f"{exchange_id} doesn't have {symbol_options}")
                continue

            logger.info(f"Fetching {symbol} from {exchange_id}")

            all_data = []
            current_since = since

            # Paginate through data
            while True:
                data = self._fetch_ohlcv(
                    exchange,
                    symbol,
                    timeframe,
                    since=current_since,
                    limit=1000
                )

                if data is None or len(data) == 0:
                    break

                all_data.extend(data)

                # Check if we've reached the end
                last_timestamp = data[-1][0]
                if until and last_timestamp >= until:
                    break

                if len(data) < 1000:
                    break

                # Move forward
                current_since = last_timestamp + 1
                time.sleep(exchange.rateLimit / 1000)

            if all_data:
                df = pd.DataFrame(
                    all_data,
                    columns=["timestamp", "open", "high", "low", "close", "volume"]
                )
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)

                # Filter by end time
                if end_time:
                    df = df[df.index <= end_time]

                data_fetch_logger.log_fetch(
                    source=f"ccxt:{exchange_id}",
                    symbol=symbol,
                    timeframe=timeframe,
                    start_date=df.index.min(),
                    end_date=df.index.max(),
                    records_fetched=len(df),
                    success=True
                )

                logger.info(f"Fetched {len(df)} candles from {exchange_id}")
                return df

        # All exchanges failed
        data_fetch_logger.log_fetch(
            source="ccxt",
            symbol=str(symbol_options),
            timeframe=timeframe,
            success=False,
            error_message="All exchanges failed"
        )

        return None

    def get_historical_ohlcv(
        self,
        timeframe: str = "1h",
        days: int = 365
    ) -> Optional[pd.DataFrame]:
        """
        Get historical OHLCV data for ZEC.

        Args:
            timeframe: Candle timeframe
            days: Number of days to fetch

        Returns:
            DataFrame with OHLCV data
        """
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)

        return self.get_ohlcv(
            symbol_options=self.ZEC_PAIRS,
            timeframe=timeframe,
            start_time=start_time,
            end_time=end_time
        )

    def get_ticker(self, symbol_options: List[str] = None) -> Optional[Dict]:
        """
        Get current ticker information.

        Args:
            symbol_options: List of symbol variants to try

        Returns:
            Ticker dict or None
        """
        if not self.available:
            return None

        symbol_options = symbol_options or self.ZEC_PAIRS

        for exchange_id in self.exchange_priority:
            exchange = self._get_exchange(exchange_id)
            if exchange is None:
                continue

            symbol = self._find_symbol(exchange, symbol_options)
            if symbol is None:
                continue

            try:
                ticker = exchange.fetch_ticker(symbol)
                return {
                    "exchange": exchange_id,
                    "symbol": ticker.get("symbol"),
                    "last": ticker.get("last"),
                    "bid": ticker.get("bid"),
                    "ask": ticker.get("ask"),
                    "high": ticker.get("high"),
                    "low": ticker.get("low"),
                    "volume": ticker.get("baseVolume"),
                    "quote_volume": ticker.get("quoteVolume"),
                    "change": ticker.get("change"),
                    "percentage": ticker.get("percentage"),
                    "timestamp": datetime.fromtimestamp(ticker.get("timestamp", 0) / 1000)
                }
            except Exception as e:
                logger.warning(f"Failed to get ticker from {exchange_id}: {e}")
                continue

        return None

    def fetch_all_timeframes(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured timeframes.

        Returns:
            Dict mapping timeframe to DataFrame
        """
        results = {}

        if not self.available:
            logger.warning("CCXT not available")
            return results

        logger.info("Fetching ZEC data via CCXT for all timeframes...")

        # Determine how many days for each timeframe
        days_map = {
            "15m": 30,
            "1h": 90,
            "4h": 365,
            "1d": 365 * 2,
            "1w": 365 * 5
        }

        for timeframe, ccxt_tf in self.TIMEFRAMES.items():
            days = days_map.get(timeframe, 365)
            logger.info(f"Fetching {timeframe} data ({days} days)...")

            df = self.get_historical_ohlcv(timeframe=ccxt_tf, days=days)

            if df is not None and len(df) > 0:
                results[timeframe] = df
                logger.info(f"Fetched {len(df)} {timeframe} candles via CCXT")
            else:
                logger.warning(f"No data received for {timeframe} via CCXT")

        return results

    def fetch_correlation_assets(
        self,
        timeframe: str = "1d",
        days: int = 365
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for correlation analysis assets.

        Args:
            timeframe: Timeframe for data
            days: Number of days to fetch

        Returns:
            Dict mapping asset symbol to DataFrame
        """
        results = {}

        if not self.available:
            return results

        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)

        for asset, pairs in self.CORRELATION_PAIRS.items():
            logger.info(f"Fetching {asset} via CCXT...")
            df = self.get_ohlcv(
                symbol_options=pairs,
                timeframe=timeframe,
                start_time=start_time,
                end_time=end_time
            )

            if df is not None:
                results[asset] = df
                logger.info(f"Fetched {len(df)} records for {asset}")

        return results

    def get_available_exchanges(self) -> List[str]:
        """
        Get list of exchanges that are currently working.

        Returns:
            List of exchange IDs
        """
        working = list(self._working_exchanges.keys())
        not_tested = [
            e for e in self.exchange_priority
            if e not in self._working_exchanges and e not in self._failed_exchanges
        ]
        return working + not_tested

    def save_raw_data(
        self,
        df: pd.DataFrame,
        filename: str
    ) -> Path:
        """
        Save raw data to parquet file.

        Args:
            df: DataFrame to save
            filename: Output filename (without extension)

        Returns:
            Path to saved file
        """
        filepath = self.raw_dir / f"{filename}.parquet"
        df.to_parquet(filepath, engine="pyarrow")
        logger.info(f"Saved raw data to {filepath}")
        return filepath


def create_ccxt_client(
    preferred_exchanges: List[str] = None
) -> CCXTClient:
    """Create and return a CCXT client instance."""
    return CCXTClient(preferred_exchanges)
