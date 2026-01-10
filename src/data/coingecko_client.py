"""
CoinGecko API Client for ZEC data collection.

Primary data source with rate limiting and retry logic.
Provides market data, OHLCV, and supplementary metrics.
"""

import time
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
from pathlib import Path

from ..utils.config import get_config
from ..utils.logger import get_logger, data_fetch_logger

logger = get_logger("coingecko")


@dataclass
class RateLimiter:
    """Simple rate limiter for API calls."""

    calls_per_minute: int
    calls_made: List[float] = None

    def __post_init__(self):
        self.calls_made = []

    def wait_if_needed(self) -> None:
        """Block if we've exceeded rate limit."""
        now = time.time()
        minute_ago = now - 60

        # Remove calls older than 1 minute
        self.calls_made = [t for t in self.calls_made if t > minute_ago]

        if len(self.calls_made) >= self.calls_per_minute:
            # Wait until oldest call is more than 1 minute old
            sleep_time = 60 - (now - self.calls_made[0]) + 0.1
            if sleep_time > 0:
                logger.debug(f"Rate limit reached, sleeping {sleep_time:.1f}s")
                time.sleep(sleep_time)

        self.calls_made.append(time.time())


class CoinGeckoClient:
    """
    Client for fetching ZEC data from CoinGecko API.

    Features:
    - Automatic rate limiting
    - Retry with exponential backoff
    - Error handling and logging
    - Data normalization to standard format
    """

    # CoinGecko coin ID for ZEC
    ZEC_ID = "zcash"

    # Correlation assets for analysis
    ASSET_IDS = {
        "ZEC": "zcash",
        "BTC": "bitcoin",
        "ETH": "ethereum",
        "XMR": "monero",
        "DASH": "dash"
    }

    def __init__(self):
        """Initialize the CoinGecko client."""
        self.config = get_config()
        self.base_url = self.config.api.coingecko_base_url
        self.rate_limiter = RateLimiter(self.config.api.coingecko_rate_limit)
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "ZEC-Technical-Analysis/1.0"
        })

        # Storage path
        self.raw_dir = self.config.data.raw_dir / "coingecko"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _make_request(
        self,
        endpoint: str,
        params: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Make a rate-limited request to CoinGecko API.

        Args:
            endpoint: API endpoint path
            params: Query parameters

        Returns:
            JSON response data or None on failure
        """
        url = f"{self.base_url}/{endpoint}"

        for attempt in range(self.config.api.coingecko_retry_attempts):
            try:
                self.rate_limiter.wait_if_needed()

                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.config.api.request_timeout
                )

                if response.status_code == 200:
                    return response.json()

                elif response.status_code == 429:
                    # Rate limited - wait and retry
                    wait_time = self.config.api.coingecko_retry_delay * (2 ** attempt)
                    logger.warning(f"Rate limited, waiting {wait_time}s before retry")
                    time.sleep(wait_time)
                    continue

                else:
                    logger.error(f"API error {response.status_code}: {response.text}")
                    return None

            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}): {e}")
                if attempt < self.config.api.coingecko_retry_attempts - 1:
                    time.sleep(self.config.api.coingecko_retry_delay * (2 ** attempt))
                continue

        return None

    def get_current_price(self, coin_id: str = None) -> Optional[Dict]:
        """
        Get current price and market data for a coin.

        Args:
            coin_id: CoinGecko coin ID (default: zcash)

        Returns:
            Dict with price, market cap, volume, and 24h change
        """
        coin_id = coin_id or self.ZEC_ID

        data = self._make_request(
            "simple/price",
            params={
                "ids": coin_id,
                "vs_currencies": "usd",
                "include_market_cap": "true",
                "include_24hr_vol": "true",
                "include_24hr_change": "true",
                "include_last_updated_at": "true"
            }
        )

        if data and coin_id in data:
            return {
                "price": data[coin_id].get("usd"),
                "market_cap": data[coin_id].get("usd_market_cap"),
                "volume_24h": data[coin_id].get("usd_24h_vol"),
                "change_24h": data[coin_id].get("usd_24h_change"),
                "last_updated": datetime.fromtimestamp(
                    data[coin_id].get("last_updated_at", 0)
                )
            }

        return None

    def get_market_chart(
        self,
        coin_id: str = None,
        days: int = 365,
        vs_currency: str = "usd"
    ) -> Optional[pd.DataFrame]:
        """
        Get historical OHLCV data from CoinGecko.

        Note: CoinGecko provides different granularity based on days:
        - 1 day: 5-minute data
        - 2-90 days: hourly data
        - >90 days: daily data

        Args:
            coin_id: CoinGecko coin ID (default: zcash)
            days: Number of days of data (max: varies by granularity)
            vs_currency: Quote currency

        Returns:
            DataFrame with timestamp, price, market_cap, volume columns
        """
        coin_id = coin_id or self.ZEC_ID

        data = self._make_request(
            f"coins/{coin_id}/market_chart",
            params={
                "vs_currency": vs_currency,
                "days": days,
                "interval": "daily" if days > 90 else None
            }
        )

        if not data:
            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"{days}d",
                success=False,
                error_message="No data returned"
            )
            return None

        try:
            # Convert to DataFrame
            prices = pd.DataFrame(data["prices"], columns=["timestamp", "price"])
            market_caps = pd.DataFrame(data["market_caps"], columns=["timestamp", "market_cap"])
            volumes = pd.DataFrame(data["total_volumes"], columns=["timestamp", "volume"])

            # Merge dataframes
            df = prices.merge(market_caps, on="timestamp").merge(volumes, on="timestamp")

            # Convert timestamp from milliseconds to datetime
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)

            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"{days}d",
                start_date=df.index.min(),
                end_date=df.index.max(),
                records_fetched=len(df),
                success=True
            )

            return df

        except Exception as e:
            logger.error(f"Error processing market chart data: {e}")
            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"{days}d",
                success=False,
                error_message=str(e)
            )
            return None

    def get_ohlc(
        self,
        coin_id: str = None,
        days: int = 30,
        vs_currency: str = "usd"
    ) -> Optional[pd.DataFrame]:
        """
        Get OHLC (candlestick) data from CoinGecko.

        Granularity is automatic based on days:
        - 1-2 days: 30 minutes
        - 3-30 days: 4 hours
        - 31-90 days: 4 hours
        - >90 days: 4 days

        Args:
            coin_id: CoinGecko coin ID
            days: Number of days (1, 7, 14, 30, 90, 180, 365, or "max")
            vs_currency: Quote currency

        Returns:
            DataFrame with OHLC data
        """
        coin_id = coin_id or self.ZEC_ID

        data = self._make_request(
            f"coins/{coin_id}/ohlc",
            params={
                "vs_currency": vs_currency,
                "days": days
            }
        )

        if not data:
            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"ohlc_{days}d",
                success=False,
                error_message="No OHLC data returned"
            )
            return None

        try:
            df = pd.DataFrame(
                data,
                columns=["timestamp", "open", "high", "low", "close"]
            )

            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)

            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"ohlc_{days}d",
                start_date=df.index.min(),
                end_date=df.index.max(),
                records_fetched=len(df),
                success=True
            )

            return df

        except Exception as e:
            logger.error(f"Error processing OHLC data: {e}")
            data_fetch_logger.log_fetch(
                source="coingecko",
                symbol=coin_id,
                timeframe=f"ohlc_{days}d",
                success=False,
                error_message=str(e)
            )
            return None

    def get_coin_info(self, coin_id: str = None) -> Optional[Dict]:
        """
        Get comprehensive coin information including:
        - Description
        - Market data
        - Developer/community stats
        - Historical price changes

        Args:
            coin_id: CoinGecko coin ID

        Returns:
            Dict with coin information
        """
        coin_id = coin_id or self.ZEC_ID

        data = self._make_request(
            f"coins/{coin_id}",
            params={
                "localization": "false",
                "tickers": "false",
                "market_data": "true",
                "community_data": "true",
                "developer_data": "true",
                "sparkline": "false"
            }
        )

        if not data:
            return None

        try:
            market_data = data.get("market_data", {})

            return {
                "id": data.get("id"),
                "symbol": data.get("symbol"),
                "name": data.get("name"),
                "market_cap_rank": data.get("market_cap_rank"),
                "current_price": market_data.get("current_price", {}).get("usd"),
                "market_cap": market_data.get("market_cap", {}).get("usd"),
                "total_volume": market_data.get("total_volume", {}).get("usd"),
                "high_24h": market_data.get("high_24h", {}).get("usd"),
                "low_24h": market_data.get("low_24h", {}).get("usd"),
                "price_change_24h": market_data.get("price_change_24h"),
                "price_change_percentage_24h": market_data.get("price_change_percentage_24h"),
                "price_change_percentage_7d": market_data.get("price_change_percentage_7d"),
                "price_change_percentage_30d": market_data.get("price_change_percentage_30d"),
                "ath": market_data.get("ath", {}).get("usd"),
                "ath_date": market_data.get("ath_date", {}).get("usd"),
                "atl": market_data.get("atl", {}).get("usd"),
                "atl_date": market_data.get("atl_date", {}).get("usd"),
                "circulating_supply": market_data.get("circulating_supply"),
                "total_supply": market_data.get("total_supply"),
                "max_supply": market_data.get("max_supply"),
                "last_updated": data.get("last_updated")
            }

        except Exception as e:
            logger.error(f"Error processing coin info: {e}")
            return None

    def fetch_all_timeframes(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured timeframes.

        Due to CoinGecko's granularity limitations, this maps
        our desired timeframes to available data:
        - 15m: Not available (use 30m from 1-day request)
        - 1h: Available from 2-90 day requests
        - 4h: Available from OHLC endpoint
        - 1d: Available from >90 day requests
        - 1w: Derived from daily data

        Returns:
            Dict mapping timeframe to DataFrame
        """
        results = {}

        logger.info("Fetching ZEC data from CoinGecko for all timeframes...")

        # Get different granularity data
        # Daily data for long-term analysis
        daily_data = self.get_market_chart(days=365 * 3)  # 3 years
        if daily_data is not None:
            results["1d"] = daily_data
            logger.info(f"Fetched {len(daily_data)} daily records")

            # Derive weekly from daily
            weekly = daily_data.resample("W").agg({
                "price": "last",
                "market_cap": "last",
                "volume": "sum"
            }).dropna()
            results["1w"] = weekly
            logger.info(f"Derived {len(weekly)} weekly records")

        # Hourly data from shorter period
        hourly_data = self.get_market_chart(days=89)  # Max for hourly
        if hourly_data is not None:
            results["1h"] = hourly_data
            logger.info(f"Fetched {len(hourly_data)} hourly records")

        # Get OHLC data for 4h timeframe
        ohlc_data = self.get_ohlc(days=90)
        if ohlc_data is not None:
            results["4h"] = ohlc_data
            logger.info(f"Fetched {len(ohlc_data)} 4h OHLC records")

        # Note: 15m not available from CoinGecko free tier
        # Will need to use Binance or CCXT for this

        return results

    def fetch_correlation_assets(self, days: int = 365) -> Dict[str, pd.DataFrame]:
        """
        Fetch price data for correlation analysis assets.

        Args:
            days: Number of days to fetch

        Returns:
            Dict mapping asset symbol to DataFrame
        """
        results = {}

        for symbol, coin_id in self.ASSET_IDS.items():
            logger.info(f"Fetching {symbol} data for correlation analysis...")
            data = self.get_market_chart(coin_id=coin_id, days=days)
            if data is not None:
                results[symbol] = data
                logger.info(f"Fetched {len(data)} records for {symbol}")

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


# Factory function for easy instantiation
def create_coingecko_client() -> CoinGeckoClient:
    """Create and return a CoinGecko client instance."""
    return CoinGeckoClient()
