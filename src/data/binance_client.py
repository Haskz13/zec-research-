"""
Binance API Client for ZEC data collection.

Secondary data source providing better granularity for lower timeframes.
Handles potential regional restrictions gracefully.
"""

import time
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import pandas as pd
from pathlib import Path

from ..utils.config import get_config
from ..utils.logger import get_logger, data_fetch_logger

logger = get_logger("binance")


class BinanceClient:
    """
    Client for fetching ZEC data from Binance public API.

    Features:
    - Public market data endpoints (no API key required)
    - Rate limit handling
    - Automatic pagination for large requests
    - Fallback-friendly error handling
    """

    # Binance trading pair for ZEC
    ZEC_SYMBOL = "ZECUSDT"

    # All symbols we need for correlation
    SYMBOLS = {
        "ZEC": "ZECUSDT",
        "BTC": "BTCUSDT",
        "ETH": "ETHUSDT",
        "XMR": "XMRUSDT",
        "DASH": "DASHUSDT"
    }

    # Kline intervals
    INTERVALS = {
        "15m": "15m",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
        "1w": "1w"
    }

    # Max candles per request
    MAX_CANDLES_PER_REQUEST = 1000

    def __init__(self):
        """Initialize the Binance client."""
        self.config = get_config()
        self.base_url = self.config.api.binance_base_url
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ZEC-Technical-Analysis/1.0"
        })

        # Track if Binance is accessible
        self._accessible = None

        # Storage path
        self.raw_dir = self.config.data.raw_dir / "binance"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _make_request(
        self,
        endpoint: str,
        params: Optional[Dict] = None
    ) -> Optional[Dict | List]:
        """
        Make a request to Binance API.

        Args:
            endpoint: API endpoint path
            params: Query parameters

        Returns:
            JSON response data or None on failure
        """
        url = f"{self.base_url}/{endpoint}"

        for attempt in range(self.config.api.binance_retry_attempts):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.config.api.request_timeout
                )

                if response.status_code == 200:
                    self._accessible = True
                    return response.json()

                elif response.status_code == 429:
                    # Rate limited
                    retry_after = int(response.headers.get("Retry-After", 60))
                    logger.warning(f"Rate limited, waiting {retry_after}s")
                    time.sleep(retry_after)
                    continue

                elif response.status_code == 451:
                    # Unavailable for legal reasons (geo-restriction)
                    logger.warning("Binance unavailable in this region")
                    self._accessible = False
                    return None

                elif response.status_code == 403:
                    # Forbidden - likely IP blocked or restricted
                    logger.warning("Binance access forbidden - may be regionally restricted")
                    self._accessible = False
                    return None

                else:
                    logger.error(f"Binance API error {response.status_code}: {response.text}")
                    return None

            except requests.exceptions.ConnectionError as e:
                logger.warning(f"Connection error to Binance (attempt {attempt + 1}): {e}")
                if attempt < self.config.api.binance_retry_attempts - 1:
                    time.sleep(self.config.api.binance_retry_delay * (2 ** attempt))
                continue

            except requests.exceptions.Timeout as e:
                logger.warning(f"Timeout connecting to Binance (attempt {attempt + 1}): {e}")
                if attempt < self.config.api.binance_retry_attempts - 1:
                    time.sleep(self.config.api.binance_retry_delay * (2 ** attempt))
                continue

            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}): {e}")
                if attempt < self.config.api.binance_retry_attempts - 1:
                    time.sleep(self.config.api.binance_retry_delay * (2 ** attempt))
                continue

        self._accessible = False
        return None

    def is_accessible(self) -> bool:
        """
        Check if Binance API is accessible from current location.

        Returns:
            True if accessible, False otherwise
        """
        if self._accessible is not None:
            return self._accessible

        # Try a simple ping
        result = self._make_request("ping")
        return self._accessible if self._accessible is not None else False

    def get_server_time(self) -> Optional[datetime]:
        """
        Get Binance server time.

        Returns:
            Server time as datetime or None
        """
        data = self._make_request("time")
        if data and "serverTime" in data:
            return datetime.fromtimestamp(data["serverTime"] / 1000)
        return None

    def get_exchange_info(self, symbol: str = None) -> Optional[Dict]:
        """
        Get exchange trading rules and symbol info.

        Args:
            symbol: Specific symbol to query

        Returns:
            Exchange information dict
        """
        params = {}
        if symbol:
            params["symbol"] = symbol

        return self._make_request("exchangeInfo", params)

    def get_klines(
        self,
        symbol: str = None,
        interval: str = "1h",
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 1000
    ) -> Optional[pd.DataFrame]:
        """
        Get kline/candlestick data.

        Args:
            symbol: Trading pair symbol
            interval: Kline interval (1m, 5m, 15m, 1h, 4h, 1d, 1w, 1M)
            start_time: Start of period
            end_time: End of period
            limit: Max number of candles (max 1000)

        Returns:
            DataFrame with OHLCV data
        """
        symbol = symbol or self.ZEC_SYMBOL

        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": min(limit, self.MAX_CANDLES_PER_REQUEST)
        }

        if start_time:
            params["startTime"] = int(start_time.timestamp() * 1000)
        if end_time:
            params["endTime"] = int(end_time.timestamp() * 1000)

        data = self._make_request("klines", params)

        if not data:
            data_fetch_logger.log_fetch(
                source="binance",
                symbol=symbol,
                timeframe=interval,
                start_date=start_time,
                end_date=end_time,
                success=False,
                error_message="No data returned"
            )
            return None

        try:
            # Binance kline format:
            # [open_time, open, high, low, close, volume, close_time,
            #  quote_volume, trades, taker_buy_base, taker_buy_quote, ignore]
            df = pd.DataFrame(data, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_volume", "trades",
                "taker_buy_volume", "taker_buy_quote_volume", "ignore"
            ])

            # Convert types
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Keep only essential columns
            df = df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades"]]
            df.set_index("timestamp", inplace=True)

            data_fetch_logger.log_fetch(
                source="binance",
                symbol=symbol,
                timeframe=interval,
                start_date=df.index.min(),
                end_date=df.index.max(),
                records_fetched=len(df),
                success=True
            )

            return df

        except Exception as e:
            logger.error(f"Error processing kline data: {e}")
            data_fetch_logger.log_fetch(
                source="binance",
                symbol=symbol,
                timeframe=interval,
                success=False,
                error_message=str(e)
            )
            return None

    def get_historical_klines(
        self,
        symbol: str = None,
        interval: str = "1h",
        start_time: datetime = None,
        end_time: datetime = None
    ) -> Optional[pd.DataFrame]:
        """
        Get historical klines with automatic pagination.

        Fetches all available data between start and end times
        by making multiple requests if necessary.

        Args:
            symbol: Trading pair symbol
            interval: Kline interval
            start_time: Start of period (default: 2 years ago)
            end_time: End of period (default: now)

        Returns:
            DataFrame with complete OHLCV history
        """
        symbol = symbol or self.ZEC_SYMBOL

        if end_time is None:
            end_time = datetime.now()
        if start_time is None:
            start_time = end_time - timedelta(days=730)  # 2 years

        all_data = []
        current_start = start_time

        logger.info(f"Fetching {symbol} {interval} data from {start_time} to {end_time}")

        while current_start < end_time:
            df = self.get_klines(
                symbol=symbol,
                interval=interval,
                start_time=current_start,
                end_time=end_time,
                limit=self.MAX_CANDLES_PER_REQUEST
            )

            if df is None or len(df) == 0:
                break

            all_data.append(df)

            # Move start to after last candle
            last_timestamp = df.index.max()
            current_start = last_timestamp + timedelta(minutes=1)

            # Small delay to be respectful
            time.sleep(0.1)

        if not all_data:
            return None

        # Combine all data
        result = pd.concat(all_data)
        result = result[~result.index.duplicated(keep="first")]
        result.sort_index(inplace=True)

        logger.info(f"Fetched total of {len(result)} {interval} candles for {symbol}")
        return result

    def get_24h_ticker(self, symbol: str = None) -> Optional[Dict]:
        """
        Get 24-hour price change statistics.

        Args:
            symbol: Trading pair symbol

        Returns:
            Dict with 24h statistics
        """
        symbol = symbol or self.ZEC_SYMBOL
        data = self._make_request("ticker/24hr", {"symbol": symbol})

        if not data:
            return None

        return {
            "symbol": data.get("symbol"),
            "price_change": float(data.get("priceChange", 0)),
            "price_change_percent": float(data.get("priceChangePercent", 0)),
            "weighted_avg_price": float(data.get("weightedAvgPrice", 0)),
            "prev_close_price": float(data.get("prevClosePrice", 0)),
            "last_price": float(data.get("lastPrice", 0)),
            "bid_price": float(data.get("bidPrice", 0)),
            "ask_price": float(data.get("askPrice", 0)),
            "open_price": float(data.get("openPrice", 0)),
            "high_price": float(data.get("highPrice", 0)),
            "low_price": float(data.get("lowPrice", 0)),
            "volume": float(data.get("volume", 0)),
            "quote_volume": float(data.get("quoteVolume", 0)),
            "open_time": datetime.fromtimestamp(data.get("openTime", 0) / 1000),
            "close_time": datetime.fromtimestamp(data.get("closeTime", 0) / 1000),
            "trades": int(data.get("count", 0))
        }

    def fetch_all_timeframes(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured timeframes.

        Returns:
            Dict mapping timeframe to DataFrame
        """
        results = {}

        if not self.is_accessible():
            logger.warning("Binance not accessible, skipping")
            return results

        logger.info("Fetching ZEC data from Binance for all timeframes...")

        for timeframe, interval in self.INTERVALS.items():
            logger.info(f"Fetching {timeframe} data...")
            df = self.get_historical_klines(
                symbol=self.ZEC_SYMBOL,
                interval=interval
            )

            if df is not None and len(df) > 0:
                results[timeframe] = df
                logger.info(f"Fetched {len(df)} {timeframe} candles")
            else:
                logger.warning(f"No data received for {timeframe}")

        return results

    def fetch_correlation_assets(
        self,
        interval: str = "1d",
        start_time: Optional[datetime] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for correlation analysis assets.

        Args:
            interval: Timeframe for data
            start_time: Start date for data

        Returns:
            Dict mapping asset symbol to DataFrame
        """
        results = {}

        if not self.is_accessible():
            logger.warning("Binance not accessible, skipping correlation assets")
            return results

        for symbol, pair in self.SYMBOLS.items():
            logger.info(f"Fetching {symbol} ({pair}) for correlation...")
            df = self.get_historical_klines(
                symbol=pair,
                interval=interval,
                start_time=start_time
            )

            if df is not None:
                results[symbol] = df
                logger.info(f"Fetched {len(df)} records for {symbol}")

        return results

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


def create_binance_client() -> BinanceClient:
    """Create and return a Binance client instance."""
    return BinanceClient()
