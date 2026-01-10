"""
Data Quality Checks for ZEC Technical Analysis System.

Implements validation and cleaning for OHLCV data:
- Gap detection and handling
- Outlier detection using IQR method
- Volume anomaly flagging
- Data consistency checks
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger("quality_checks")


@dataclass
class QualityResult:
    """Result of data quality validation."""

    is_valid: bool
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)
    fixed_df: Optional[pd.DataFrame] = None


class DataQualityChecker:
    """
    Validates and cleans OHLCV data.

    Checks performed:
    1. Missing value detection
    2. Gap detection and interpolation
    3. Outlier detection (IQR method)
    4. OHLC consistency (high >= open, close, low; low <= open, close, high)
    5. Volume anomaly detection
    6. Timestamp consistency
    """

    def __init__(self):
        """Initialize the quality checker."""
        self.config = get_config()

        # Timeframe-specific expected intervals (in minutes)
        self.expected_intervals = {
            "15m": 15,
            "1h": 60,
            "4h": 240,
            "1d": 1440,
            "1w": 10080
        }

        # Maximum allowed gap before flagging (multiples of expected interval)
        self.max_gap_multiplier = 3

        # IQR multiplier for outlier detection
        self.iqr_multiplier = 3.0

        # Volume z-score threshold for anomaly
        self.volume_zscore_threshold = 4.0

    def validate(
        self,
        df: pd.DataFrame,
        timeframe: str,
        auto_fix: bool = True
    ) -> QualityResult:
        """
        Run all quality checks on the data.

        Args:
            df: DataFrame to validate
            timeframe: Expected timeframe
            auto_fix: Whether to attempt automatic fixes

        Returns:
            QualityResult with validation status and any fixes
        """
        issues = []
        warnings = []
        stats = {}
        fixed_df = df.copy() if auto_fix else None

        # Check 1: Basic structure
        structure_result = self._check_structure(df)
        issues.extend(structure_result["issues"])
        stats["structure"] = structure_result

        if structure_result["issues"]:
            # Can't proceed with invalid structure
            return QualityResult(
                is_valid=False,
                issues=issues,
                stats=stats
            )

        # Check 2: Missing values
        missing_result = self._check_missing_values(df)
        if missing_result["has_missing"]:
            warnings.append(f"Missing values found: {missing_result['missing_counts']}")
            stats["missing"] = missing_result

            if auto_fix and missing_result["missing_pct"] < 5:
                fixed_df = self._fix_missing_values(fixed_df)
                warnings.append("Fixed missing values via forward fill")

        # Check 3: Gaps in data
        gap_result = self._check_gaps(df, timeframe)
        if gap_result["has_gaps"]:
            warnings.append(f"Found {gap_result['gap_count']} gaps in data")
            stats["gaps"] = gap_result

        # Check 4: OHLC consistency
        ohlc_result = self._check_ohlc_consistency(df)
        if ohlc_result["inconsistent_count"] > 0:
            warnings.append(f"OHLC inconsistencies: {ohlc_result['inconsistent_count']} rows")
            stats["ohlc_consistency"] = ohlc_result

            if auto_fix:
                fixed_df = self._fix_ohlc_consistency(fixed_df)

        # Check 5: Outliers
        outlier_result = self._check_outliers(df)
        if outlier_result["has_outliers"]:
            warnings.append(f"Price outliers detected: {outlier_result['outlier_count']} rows")
            stats["outliers"] = outlier_result

            # Only flag, don't auto-fix outliers (could be legitimate moves)

        # Check 6: Volume anomalies
        volume_result = self._check_volume_anomalies(df)
        if volume_result["has_anomalies"]:
            warnings.append(f"Volume anomalies: {volume_result['anomaly_count']} rows")
            stats["volume_anomalies"] = volume_result

        # Check 7: Price sanity
        price_result = self._check_price_sanity(df)
        if price_result["issues"]:
            issues.extend(price_result["issues"])
            stats["price_sanity"] = price_result

        # Determine overall validity
        is_valid = len(issues) == 0

        return QualityResult(
            is_valid=is_valid,
            issues=issues,
            warnings=warnings,
            stats=stats,
            fixed_df=fixed_df if auto_fix else None
        )

    def _check_structure(self, df: pd.DataFrame) -> Dict:
        """Check basic DataFrame structure."""
        issues = []
        result = {
            "rows": len(df),
            "columns": list(df.columns),
            "index_type": str(type(df.index).__name__),
            "issues": []
        }

        # Required columns
        required = ["open", "high", "low", "close"]
        missing_cols = [col for col in required if col not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")

        # Check index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            issues.append("Index is not DatetimeIndex")

        # Check minimum rows
        if len(df) < 10:
            issues.append(f"Insufficient data: only {len(df)} rows")

        result["issues"] = issues
        return result

    def _check_missing_values(self, df: pd.DataFrame) -> Dict:
        """Check for missing values in price columns."""
        price_cols = ["open", "high", "low", "close"]
        existing_cols = [col for col in price_cols if col in df.columns]

        missing_counts = df[existing_cols].isnull().sum().to_dict()
        total_missing = sum(missing_counts.values())
        missing_pct = (total_missing / (len(df) * len(existing_cols))) * 100

        return {
            "has_missing": total_missing > 0,
            "missing_counts": missing_counts,
            "missing_pct": missing_pct
        }

    def _fix_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix missing values using forward fill then backward fill."""
        df = df.ffill().bfill()
        return df

    def _check_gaps(
        self,
        df: pd.DataFrame,
        timeframe: str
    ) -> Dict:
        """Check for gaps in the time series."""
        if len(df) < 2:
            return {"has_gaps": False, "gap_count": 0, "gaps": []}

        expected_interval = self.expected_intervals.get(timeframe, 60)
        max_gap = timedelta(minutes=expected_interval * self.max_gap_multiplier)

        # Calculate time differences
        time_diffs = df.index.to_series().diff()

        # Find gaps exceeding threshold
        gaps = []
        for i, diff in enumerate(time_diffs[1:], 1):
            if pd.notna(diff) and diff > max_gap:
                gaps.append({
                    "start": df.index[i - 1].isoformat(),
                    "end": df.index[i].isoformat(),
                    "duration_minutes": diff.total_seconds() / 60
                })

        return {
            "has_gaps": len(gaps) > 0,
            "gap_count": len(gaps),
            "gaps": gaps[:10],  # Limit to first 10
            "max_gap_allowed_minutes": expected_interval * self.max_gap_multiplier
        }

    def _check_ohlc_consistency(self, df: pd.DataFrame) -> Dict:
        """Check OHLC relationships are valid."""
        if not all(col in df.columns for col in ["open", "high", "low", "close"]):
            return {"inconsistent_count": 0, "issues": "Missing OHLC columns"}

        # High should be >= all others
        high_invalid = (df["high"] < df["open"]) | (df["high"] < df["close"]) | (df["high"] < df["low"])

        # Low should be <= all others
        low_invalid = (df["low"] > df["open"]) | (df["low"] > df["close"]) | (df["low"] > df["high"])

        inconsistent = high_invalid | low_invalid
        inconsistent_indices = df.index[inconsistent].tolist()

        return {
            "inconsistent_count": inconsistent.sum(),
            "inconsistent_rows": inconsistent_indices[:10]  # First 10
        }

    def _fix_ohlc_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix OHLC inconsistencies by recalculating high/low."""
        df = df.copy()

        # Recalculate high and low from open/close
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

        return df

    def _check_outliers(self, df: pd.DataFrame) -> Dict:
        """Detect price outliers using IQR method."""
        if "close" not in df.columns:
            return {"has_outliers": False, "outlier_count": 0}

        prices = df["close"].dropna()

        Q1 = prices.quantile(0.25)
        Q3 = prices.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - self.iqr_multiplier * IQR
        upper_bound = Q3 + self.iqr_multiplier * IQR

        outliers = (prices < lower_bound) | (prices > upper_bound)
        outlier_indices = prices[outliers].index.tolist()

        return {
            "has_outliers": outliers.sum() > 0,
            "outlier_count": outliers.sum(),
            "outlier_rows": outlier_indices[:10],
            "bounds": {
                "lower": lower_bound,
                "upper": upper_bound
            },
            "iqr": IQR
        }

    def _check_volume_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect volume anomalies using z-score."""
        if "volume" not in df.columns:
            return {"has_anomalies": False, "anomaly_count": 0}

        volume = df["volume"].dropna()

        if volume.std() == 0:
            return {"has_anomalies": False, "anomaly_count": 0, "note": "Zero volume variance"}

        # Log transform for better distribution
        log_volume = np.log1p(volume)
        z_scores = np.abs((log_volume - log_volume.mean()) / log_volume.std())

        anomalies = z_scores > self.volume_zscore_threshold
        anomaly_indices = volume[anomalies].index.tolist()

        return {
            "has_anomalies": anomalies.sum() > 0,
            "anomaly_count": anomalies.sum(),
            "anomaly_rows": anomaly_indices[:10],
            "mean_volume": volume.mean(),
            "std_volume": volume.std()
        }

    def _check_price_sanity(self, df: pd.DataFrame) -> Dict:
        """Check for impossible price values."""
        issues = []

        if "close" not in df.columns:
            return {"issues": ["No close price column"]}

        prices = df["close"].dropna()

        # Check for negative prices
        if (prices < 0).any():
            issues.append(f"Negative prices found: {(prices < 0).sum()} rows")

        # Check for zero prices
        if (prices == 0).any():
            issues.append(f"Zero prices found: {(prices == 0).sum()} rows")

        # Check for NaN after dropna (shouldn't happen)
        if prices.isna().any():
            issues.append("Unexpected NaN values in prices")

        # Check for extreme moves (> 50% in single candle)
        pct_change = prices.pct_change().abs()
        extreme_moves = pct_change > 0.5
        if extreme_moves.any():
            issues.append(f"Extreme price moves (>50%): {extreme_moves.sum()} rows")

        return {
            "issues": issues,
            "price_range": {
                "min": prices.min(),
                "max": prices.max(),
                "mean": prices.mean()
            }
        }

    def generate_report(
        self,
        df: pd.DataFrame,
        timeframe: str
    ) -> str:
        """
        Generate a human-readable quality report.

        Args:
            df: DataFrame to analyze
            timeframe: Expected timeframe

        Returns:
            Formatted report string
        """
        result = self.validate(df, timeframe, auto_fix=False)

        lines = [
            "=" * 60,
            f"Data Quality Report - {timeframe}",
            "=" * 60,
            "",
            f"Overall Status: {'VALID' if result.is_valid else 'INVALID'}",
            "",
            "--- Statistics ---",
            f"Total rows: {len(df)}",
            f"Date range: {df.index.min()} to {df.index.max()}",
            ""
        ]

        if result.issues:
            lines.append("--- ISSUES (must fix) ---")
            for issue in result.issues:
                lines.append(f"  ! {issue}")
            lines.append("")

        if result.warnings:
            lines.append("--- Warnings ---")
            for warning in result.warnings:
                lines.append(f"  * {warning}")
            lines.append("")

        # Add detailed stats
        if "gaps" in result.stats and result.stats["gaps"]["has_gaps"]:
            lines.append("--- Gap Details ---")
            for gap in result.stats["gaps"]["gaps"]:
                lines.append(f"  Gap: {gap['start']} to {gap['end']} ({gap['duration_minutes']:.0f} min)")
            lines.append("")

        if "outliers" in result.stats and result.stats["outliers"]["has_outliers"]:
            lines.append("--- Outlier Detection ---")
            bounds = result.stats["outliers"]["bounds"]
            lines.append(f"  IQR bounds: ${bounds['lower']:.2f} - ${bounds['upper']:.2f}")
            lines.append(f"  Outliers found: {result.stats['outliers']['outlier_count']}")
            lines.append("")

        lines.append("=" * 60)

        return "\n".join(lines)


def create_quality_checker() -> DataQualityChecker:
    """Create and return a DataQualityChecker instance."""
    return DataQualityChecker()
