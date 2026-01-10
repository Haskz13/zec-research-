"""
Tests for the data pipeline components.

Run with: pytest tests/test_data_pipeline.py -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config, get_config
from src.data.quality_checks import DataQualityChecker, QualityResult


class TestConfig:
    """Test configuration loading."""

    def test_config_loads(self):
        """Config should load without errors."""
        config = Config.load()
        assert config is not None
        assert config.api is not None
        assert config.data is not None

    def test_timeframes_defined(self):
        """All required timeframes should be defined."""
        config = get_config()
        required = ["15m", "1h", "4h", "1d", "1w"]

        for tf in required:
            assert tf in config.timeframes.timeframes


class TestDataQualityChecker:
    """Test data quality validation."""

    @pytest.fixture
    def good_data(self):
        """Create valid OHLCV data."""
        dates = pd.date_range(start="2024-01-01", periods=100, freq="1D")
        np.random.seed(42)

        # Start at price 50, random walk
        prices = 50 + np.cumsum(np.random.randn(100) * 2)

        df = pd.DataFrame({
            "open": prices + np.random.randn(100) * 0.5,
            "high": prices + abs(np.random.randn(100)) * 1,
            "low": prices - abs(np.random.randn(100)) * 1,
            "close": prices,
            "volume": np.random.randint(100000, 1000000, 100)
        }, index=dates)

        # Ensure high >= all, low <= all
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

        return df

    @pytest.fixture
    def checker(self):
        """Create quality checker instance."""
        return DataQualityChecker()

    def test_good_data_passes(self, checker, good_data):
        """Valid data should pass quality checks."""
        result = checker.validate(good_data, "1d")

        assert result.is_valid
        assert len(result.issues) == 0

    def test_detects_missing_columns(self, checker):
        """Should detect missing required columns."""
        df = pd.DataFrame({
            "open": [1, 2, 3],
            "close": [1, 2, 3]
        }, index=pd.date_range("2024-01-01", periods=3))

        result = checker.validate(df, "1d")

        assert not result.is_valid
        assert any("Missing" in issue for issue in result.issues)

    def test_detects_ohlc_inconsistency(self, checker, good_data):
        """Should detect when high < low."""
        bad_data = good_data.copy()
        # Make high lower than low for some rows
        bad_data.iloc[5, bad_data.columns.get_loc("high")] = 10
        bad_data.iloc[5, bad_data.columns.get_loc("low")] = 100

        result = checker.validate(bad_data, "1d")

        assert "ohlc_consistency" in result.stats
        assert result.stats["ohlc_consistency"]["inconsistent_count"] > 0

    def test_detects_gaps(self, checker):
        """Should detect gaps in time series."""
        # Create data with a gap
        dates = list(pd.date_range("2024-01-01", periods=10, freq="1D"))
        # Add a gap by skipping 5 days
        dates.extend(pd.date_range("2024-01-20", periods=10, freq="1D"))

        prices = np.random.randn(20) + 50

        df = pd.DataFrame({
            "open": prices,
            "high": prices + 1,
            "low": prices - 1,
            "close": prices,
            "volume": [100000] * 20
        }, index=pd.DatetimeIndex(dates))

        result = checker.validate(df, "1d")

        assert "gaps" in result.stats
        assert result.stats["gaps"]["has_gaps"]

    def test_detects_outliers(self, checker, good_data):
        """Should detect price outliers."""
        bad_data = good_data.copy()
        # Add extreme outlier
        bad_data.iloc[50, bad_data.columns.get_loc("close")] = 10000

        result = checker.validate(bad_data, "1d")

        assert "outliers" in result.stats
        assert result.stats["outliers"]["has_outliers"]

    def test_report_generation(self, checker, good_data):
        """Should generate readable report."""
        report = checker.generate_report(good_data, "1d")

        assert "Data Quality Report" in report
        assert "VALID" in report or "INVALID" in report


class TestDataFrameNormalization:
    """Test DataFrame normalization in DataManager."""

    def test_price_only_to_ohlc(self):
        """Should convert price-only data to OHLC."""
        from src.data.data_manager import DataManager

        dm = DataManager()

        # Simulate CoinGecko-style data (price only)
        df = pd.DataFrame({
            "price": [50, 51, 52, 51.5, 53],
            "volume": [1000, 1100, 900, 1200, 1050]
        }, index=pd.date_range("2024-01-01", periods=5, freq="1D"))

        normalized = dm._normalize_dataframe(df, "coingecko")

        assert "open" in normalized.columns
        assert "high" in normalized.columns
        assert "low" in normalized.columns
        assert "close" in normalized.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
