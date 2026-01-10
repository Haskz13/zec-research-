"""
Data Manager for ZEC Technical Analysis System.

Orchestrates data collection from multiple sources, handles storage,
and provides unified access to processed data.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from ..utils.config import get_config
from ..utils.logger import get_logger, data_fetch_logger

from .coingecko_client import CoinGeckoClient
from .binance_client import BinanceClient
from .ccxt_client import CCXTClient
from .quality_checks import DataQualityChecker

logger = get_logger("data_manager")


class DataManager:
    """
    Central data management for ZEC analysis.

    Features:
    - Multi-source data collection with fallback
    - Intelligent source selection based on timeframe
    - Data caching and incremental updates
    - Unified data format across all sources
    - Data quality validation
    """

    def __init__(self):
        """Initialize the data manager."""
        self.config = get_config()

        # Initialize clients
        self.coingecko = CoinGeckoClient()
        self.binance = BinanceClient()
        self.ccxt = CCXTClient()

        # Quality checker
        self.quality_checker = DataQualityChecker()

        # Storage paths
        self.processed_dir = self.config.data.processed_dir

        # Data cache (in-memory for current session)
        self._cache: Dict[str, pd.DataFrame] = {}
        self._cache_timestamps: Dict[str, datetime] = {}
        self._cache_ttl = timedelta(minutes=5)

    def _get_best_source_for_timeframe(
        self,
        timeframe: str
    ) -> List[str]:
        """
        Determine best data sources for a timeframe.

        Different sources have different granularity support:
        - 15m: Binance (primary), CCXT (fallback)
        - 1h: Binance (primary), CoinGecko (fallback), CCXT
        - 4h: Binance (primary), CoinGecko OHLC, CCXT
        - 1d: All sources work well
        - 1w: Derived from daily, CoinGecko for longer history

        Args:
            timeframe: Target timeframe

        Returns:
            List of source names in priority order
        """
        priority_map = {
            "15m": ["binance", "ccxt"],  # CoinGecko doesn't have 15m
            "1h": ["binance", "coingecko", "ccxt"],
            "4h": ["binance", "coingecko", "ccxt"],
            "1d": ["binance", "coingecko", "ccxt"],
            "1w": ["coingecko", "binance", "ccxt"]  # CoinGecko has longer history
        }

        return priority_map.get(timeframe, ["coingecko", "binance", "ccxt"])

    def _fetch_from_source(
        self,
        source: str,
        timeframe: str
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data from a specific source.

        Args:
            source: Source name (coingecko, binance, ccxt)
            timeframe: Target timeframe

        Returns:
            DataFrame or None if failed
        """
        try:
            if source == "coingecko":
                all_data = self.coingecko.fetch_all_timeframes()
                return all_data.get(timeframe)

            elif source == "binance":
                if not self.binance.is_accessible():
                    logger.warning("Binance not accessible")
                    return None

                all_data = self.binance.fetch_all_timeframes()
                return all_data.get(timeframe)

            elif source == "ccxt":
                all_data = self.ccxt.fetch_all_timeframes()
                return all_data.get(timeframe)

            else:
                logger.error(f"Unknown source: {source}")
                return None

        except Exception as e:
            logger.error(f"Error fetching from {source}: {e}")
            return None

    def _normalize_dataframe(
        self,
        df: pd.DataFrame,
        source: str
    ) -> pd.DataFrame:
        """
        Normalize DataFrame to standard format.

        Standard columns: timestamp (index), open, high, low, close, volume
        For sources that only provide price (like CoinGecko market chart),
        we derive OHLC from price data.

        Args:
            df: Input DataFrame
            source: Data source name

        Returns:
            Normalized DataFrame
        """
        # Ensure timestamp is index
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")

        # Rename common column variations
        column_map = {
            "price": "close",
            "Price": "close",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "quote_volume": "quote_volume"
        }

        df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})

        # If we only have 'close' price (CoinGecko market chart), derive OHLC
        if "close" in df.columns and "open" not in df.columns:
            df["open"] = df["close"].shift(1).fillna(df["close"])
            df["high"] = df[["open", "close"]].max(axis=1)
            df["low"] = df[["open", "close"]].min(axis=1)

        # Ensure required columns exist
        required = ["open", "high", "low", "close"]
        for col in required:
            if col not in df.columns:
                logger.warning(f"Missing column {col}, deriving from close")
                if "close" in df.columns:
                    df[col] = df["close"]
                else:
                    raise ValueError(f"Cannot derive {col} - no price data")

        # Handle volume
        if "volume" not in df.columns:
            df["volume"] = 0.0

        # Ensure proper types
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Sort by time
        df = df.sort_index()

        # Remove duplicates
        df = df[~df.index.duplicated(keep="last")]

        return df

    def fetch_timeframe_data(
        self,
        timeframe: str,
        force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        """
        Fetch data for a specific timeframe.

        Tries multiple sources in priority order until success.

        Args:
            timeframe: Target timeframe (15m, 1h, 4h, 1d, 1w)
            force_refresh: Bypass cache if True

        Returns:
            DataFrame with OHLCV data or None
        """
        cache_key = f"zec_{timeframe}"

        # Check cache
        if not force_refresh and cache_key in self._cache:
            cache_time = self._cache_timestamps.get(cache_key)
            if cache_time and datetime.now() - cache_time < self._cache_ttl:
                logger.debug(f"Using cached data for {timeframe}")
                return self._cache[cache_key]

        # Check for existing processed data
        processed_file = self.processed_dir / timeframe / "zec_ohlcv.parquet"
        if processed_file.exists() and not force_refresh:
            try:
                df = pd.read_parquet(processed_file)
                df.index = pd.to_datetime(df.index)

                # Check if data is recent enough
                last_update = df.index.max()
                min_freshness = self._get_min_freshness(timeframe)

                if datetime.now() - last_update.to_pydatetime() < min_freshness:
                    logger.info(f"Using existing processed data for {timeframe}")
                    self._cache[cache_key] = df
                    self._cache_timestamps[cache_key] = datetime.now()
                    return df

            except Exception as e:
                logger.warning(f"Error reading processed file: {e}")

        # Fetch fresh data
        sources = self._get_best_source_for_timeframe(timeframe)

        for source in sources:
            logger.info(f"Attempting to fetch {timeframe} from {source}...")

            df = self._fetch_from_source(source, timeframe)

            if df is not None and len(df) > 0:
                # Normalize the data
                df = self._normalize_dataframe(df, source)

                # Validate quality
                quality_result = self.quality_checker.validate(df, timeframe)

                if quality_result.is_valid:
                    # Apply any fixes
                    if quality_result.fixed_df is not None:
                        df = quality_result.fixed_df

                    # Save to processed
                    self._save_processed_data(df, timeframe)

                    # Update cache
                    self._cache[cache_key] = df
                    self._cache_timestamps[cache_key] = datetime.now()

                    logger.info(f"Successfully fetched {len(df)} records for {timeframe} from {source}")
                    return df

                else:
                    logger.warning(f"Data quality issues from {source}: {quality_result.issues}")
                    # Try next source

        logger.error(f"Failed to fetch data for {timeframe} from any source")
        return None

    def _get_min_freshness(self, timeframe: str) -> timedelta:
        """
        Get minimum freshness requirement for a timeframe.

        Args:
            timeframe: Timeframe string

        Returns:
            Timedelta for acceptable data age
        """
        freshness_map = {
            "15m": timedelta(minutes=15),
            "1h": timedelta(hours=1),
            "4h": timedelta(hours=4),
            "1d": timedelta(hours=12),
            "1w": timedelta(days=3)
        }
        return freshness_map.get(timeframe, timedelta(hours=1))

    def _save_processed_data(
        self,
        df: pd.DataFrame,
        timeframe: str
    ) -> Path:
        """
        Save processed data to parquet.

        Args:
            df: DataFrame to save
            timeframe: Timeframe for storage path

        Returns:
            Path to saved file
        """
        save_dir = self.processed_dir / timeframe
        save_dir.mkdir(parents=True, exist_ok=True)

        filepath = save_dir / "zec_ohlcv.parquet"
        df.to_parquet(filepath, engine="pyarrow")

        logger.info(f"Saved processed {timeframe} data to {filepath}")
        return filepath

    def fetch_all_timeframes(
        self,
        force_refresh: bool = False
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured timeframes.

        Args:
            force_refresh: Bypass cache if True

        Returns:
            Dict mapping timeframe to DataFrame
        """
        results = {}

        for timeframe in self.config.timeframes.timeframes.keys():
            logger.info(f"Fetching {timeframe} data...")

            df = self.fetch_timeframe_data(timeframe, force_refresh)

            if df is not None:
                results[timeframe] = df
                logger.info(f"Got {len(df)} records for {timeframe}")
            else:
                logger.warning(f"No data for {timeframe}")

        return results

    def fetch_correlation_data(
        self,
        timeframe: str = "1d"
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for correlation analysis assets.

        Tries multiple sources to get BTC, ETH, XMR, DASH data.

        Args:
            timeframe: Timeframe for data

        Returns:
            Dict mapping asset to DataFrame
        """
        results = {}

        # Try Binance first (best data quality)
        if self.binance.is_accessible():
            logger.info("Fetching correlation assets from Binance...")
            binance_data = self.binance.fetch_correlation_assets(interval=timeframe)
            results.update(binance_data)

        # Fill gaps with CoinGecko
        missing = [
            asset for asset in ["BTC", "ETH", "XMR", "DASH", "ZEC"]
            if asset not in results
        ]

        if missing:
            logger.info(f"Fetching missing assets from CoinGecko: {missing}")
            coingecko_data = self.coingecko.fetch_correlation_assets()

            for asset in missing:
                if asset in coingecko_data:
                    df = coingecko_data[asset]
                    df = self._normalize_dataframe(df, "coingecko")
                    results[asset] = df

        # Final fallback to CCXT
        still_missing = [
            asset for asset in ["BTC", "ETH", "XMR", "DASH", "ZEC"]
            if asset not in results
        ]

        if still_missing:
            logger.info(f"Fetching remaining assets via CCXT: {still_missing}")
            ccxt_data = self.ccxt.fetch_correlation_assets(timeframe=timeframe)

            for asset in still_missing:
                if asset in ccxt_data:
                    results[asset] = ccxt_data[asset]

        return results

    def get_latest_price(self) -> Optional[Dict]:
        """
        Get the most recent ZEC price information.

        Returns:
            Dict with price, volume, change info
        """
        # Try sources in order
        sources = [
            ("binance", lambda: self.binance.get_24h_ticker()),
            ("ccxt", lambda: self.ccxt.get_ticker()),
            ("coingecko", lambda: self.coingecko.get_current_price()),
        ]

        for source_name, fetch_fn in sources:
            try:
                result = fetch_fn()
                if result:
                    result["source"] = source_name
                    result["fetched_at"] = datetime.now()
                    return result
            except Exception as e:
                logger.warning(f"Failed to get price from {source_name}: {e}")
                continue

        return None

    def update_data(self) -> Dict[str, int]:
        """
        Update all data (incremental where possible).

        Returns:
            Dict with counts of updated records per timeframe
        """
        updates = {}

        for timeframe in self.config.timeframes.timeframes.keys():
            existing_file = self.processed_dir / timeframe / "zec_ohlcv.parquet"

            if existing_file.exists():
                try:
                    existing = pd.read_parquet(existing_file)
                    existing.index = pd.to_datetime(existing.index)
                    last_time = existing.index.max()

                    # Fetch only new data
                    new_df = self.fetch_timeframe_data(timeframe, force_refresh=True)

                    if new_df is not None:
                        # Combine and deduplicate
                        combined = pd.concat([existing, new_df])
                        combined = combined[~combined.index.duplicated(keep="last")]
                        combined = combined.sort_index()

                        new_count = len(combined) - len(existing)
                        updates[timeframe] = new_count

                        self._save_processed_data(combined, timeframe)
                        logger.info(f"Updated {timeframe}: {new_count} new records")

                except Exception as e:
                    logger.error(f"Error updating {timeframe}: {e}")
                    updates[timeframe] = 0
            else:
                # No existing data, fetch all
                df = self.fetch_timeframe_data(timeframe, force_refresh=True)
                updates[timeframe] = len(df) if df is not None else 0

        return updates

    def get_data(
        self,
        timeframe: str
    ) -> Optional[pd.DataFrame]:
        """
        Get data for a timeframe (from cache or storage).

        Args:
            timeframe: Target timeframe

        Returns:
            DataFrame or None
        """
        return self.fetch_timeframe_data(timeframe, force_refresh=False)

    def get_data_info(self) -> Dict[str, Dict]:
        """
        Get information about available data.

        Returns:
            Dict with info per timeframe
        """
        info = {}

        for timeframe in self.config.timeframes.timeframes.keys():
            filepath = self.processed_dir / timeframe / "zec_ohlcv.parquet"

            if filepath.exists():
                try:
                    df = pd.read_parquet(filepath)
                    df.index = pd.to_datetime(df.index)

                    info[timeframe] = {
                        "records": len(df),
                        "start_date": df.index.min().isoformat(),
                        "end_date": df.index.max().isoformat(),
                        "file_size_mb": filepath.stat().st_size / (1024 * 1024),
                        "columns": list(df.columns)
                    }
                except Exception as e:
                    info[timeframe] = {"error": str(e)}
            else:
                info[timeframe] = {"status": "no data"}

        return info

    def clear_cache(self) -> None:
        """Clear the in-memory cache."""
        self._cache.clear()
        self._cache_timestamps.clear()
        logger.info("Cache cleared")


def create_data_manager() -> DataManager:
    """Create and return a DataManager instance."""
    return DataManager()
