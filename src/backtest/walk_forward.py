"""
Walk-Forward Optimization for ZEC Technical Analysis.

Implements walk-forward analysis to prevent overfitting:
1. Split data into rolling train/test windows
2. Optimize parameters on training set
3. Validate on out-of-sample test set
4. Roll forward and repeat
5. Report only out-of-sample performance

This is critical for realistic performance estimation.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Callable, Any
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from .engine import BacktestEngine, BacktestConfig, BacktestResult, SignalStrategy
from .metrics import MetricsCalculator, BacktestMetrics
from ..signals import CompositeBuilder
from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger("walk_forward")


@dataclass
class WalkForwardWindow:
    """A single train/test window."""
    window_id: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    best_params: Dict
    train_metrics: BacktestMetrics
    test_metrics: BacktestMetrics


@dataclass
class WalkForwardResult:
    """Complete walk-forward optimization result."""
    windows: List[WalkForwardWindow]
    combined_test_metrics: BacktestMetrics
    combined_equity: pd.Series
    combined_trades: pd.DataFrame
    parameter_stability: Dict[str, float]  # How stable were optimal params
    is_robust: bool  # True if strategy is robust across windows


class ParameterGrid:
    """
    Defines the parameter search space.

    Parameters to optimize:
    - bull_entry_threshold: 50-90
    - bull_exit_threshold: 30-60
    - bear_entry_threshold: 50-90
    - bear_exit_threshold: 30-60
    """

    def __init__(self, param_ranges: Dict[str, List] = None):
        """
        Initialize parameter grid.

        Args:
            param_ranges: Dict mapping param names to value lists
        """
        self.param_ranges = param_ranges or {
            "bull_entry_threshold": [60, 70, 80],
            "bull_exit_threshold": [35, 45, 55],
            "bear_entry_threshold": [60, 70, 80],
            "bear_exit_threshold": [35, 45, 55],
            "use_regime_filter": [True, False]
        }

    def generate_combinations(self) -> List[Dict]:
        """Generate all parameter combinations."""
        keys = list(self.param_ranges.keys())
        values = list(self.param_ranges.values())

        combinations = []
        self._recursive_combine(keys, values, 0, {}, combinations)

        return combinations

    def _recursive_combine(
        self,
        keys: List,
        values: List,
        idx: int,
        current: Dict,
        combinations: List
    ):
        """Recursively generate combinations."""
        if idx == len(keys):
            combinations.append(current.copy())
            return

        for val in values[idx]:
            current[keys[idx]] = val
            self._recursive_combine(keys, values, idx + 1, current, combinations)


class WalkForwardOptimizer:
    """
    Performs walk-forward optimization.

    Process:
    1. Divide data into overlapping train/test windows
    2. For each window:
       a. Grid search parameters on training data
       b. Select best parameters based on Sharpe ratio
       c. Validate on out-of-sample test data
    3. Combine all out-of-sample results
    4. Calculate robustness metrics
    """

    def __init__(
        self,
        train_days: int = 180,
        test_days: int = 60,
        step_days: int = 30,
        param_grid: ParameterGrid = None
    ):
        """
        Initialize the optimizer.

        Args:
            train_days: Training window size in days
            test_days: Test window size in days
            step_days: How far to step forward each window
            param_grid: Parameter search space
        """
        self.train_days = train_days
        self.test_days = test_days
        self.step_days = step_days
        self.param_grid = param_grid or ParameterGrid()

        self.config = get_config()
        self.metrics_calc = MetricsCalculator()

    def _create_windows(self, df: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Create train/test window pairs.

        Args:
            df: Full dataset

        Returns:
            List of (train_df, test_df) tuples
        """
        windows = []
        start_idx = 0

        while True:
            train_end_idx = start_idx + self.train_days
            test_end_idx = train_end_idx + self.test_days

            if test_end_idx > len(df):
                break

            train_df = df.iloc[start_idx:train_end_idx]
            test_df = df.iloc[train_end_idx:test_end_idx]

            windows.append((train_df, test_df))
            start_idx += self.step_days

        return windows

    def _optimize_on_train(
        self,
        train_df: pd.DataFrame,
        backtest_config: BacktestConfig
    ) -> Tuple[Dict, float]:
        """
        Find best parameters on training data.

        Args:
            train_df: Training data
            backtest_config: Backtest configuration

        Returns:
            Tuple of (best_params, best_sharpe)
        """
        combinations = self.param_grid.generate_combinations()
        best_params = combinations[0]
        best_sharpe = -np.inf

        engine = BacktestEngine(backtest_config)
        composite = CompositeBuilder()

        # Calculate scores once (they don't change with strategy params)
        scores = composite.calculate_scores(train_df)

        for params in combinations:
            try:
                strategy = SignalStrategy(**params)
                signals = strategy.generate_signals(scores)
                result = engine.run(train_df, signals)

                sharpe = result.metrics.risk_adjusted.sharpe_ratio

                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = params

            except Exception as e:
                logger.debug(f"Error with params {params}: {e}")
                continue

        return best_params, best_sharpe

    def _validate_on_test(
        self,
        test_df: pd.DataFrame,
        params: Dict,
        backtest_config: BacktestConfig
    ) -> BacktestResult:
        """
        Validate parameters on test data.

        Args:
            test_df: Test data
            params: Optimized parameters
            backtest_config: Backtest configuration

        Returns:
            BacktestResult for test period
        """
        engine = BacktestEngine(backtest_config)
        composite = CompositeBuilder()

        scores = composite.calculate_scores(test_df)
        strategy = SignalStrategy(**params)
        signals = strategy.generate_signals(scores)

        return engine.run(test_df, signals)

    def run(
        self,
        df: pd.DataFrame,
        backtest_config: BacktestConfig = None
    ) -> WalkForwardResult:
        """
        Run walk-forward optimization.

        Args:
            df: OHLCV DataFrame
            backtest_config: Backtest configuration

        Returns:
            WalkForwardResult with complete analysis
        """
        backtest_config = backtest_config or BacktestConfig()

        # Create windows
        windows = self._create_windows(df)
        logger.info(f"Created {len(windows)} walk-forward windows")

        if len(windows) == 0:
            raise ValueError("Not enough data for walk-forward analysis")

        # Process each window
        window_results = []
        all_test_equity = []
        all_test_trades = []
        all_params = []

        for i, (train_df, test_df) in enumerate(windows):
            logger.info(f"Processing window {i + 1}/{len(windows)}")

            # Optimize on training data
            best_params, train_sharpe = self._optimize_on_train(train_df, backtest_config)
            all_params.append(best_params)

            # Get training metrics
            train_result = self._validate_on_test(train_df, best_params, backtest_config)

            # Validate on test data
            test_result = self._validate_on_test(test_df, best_params, backtest_config)

            # Store results
            window_result = WalkForwardWindow(
                window_id=i,
                train_start=train_df.index[0],
                train_end=train_df.index[-1],
                test_start=test_df.index[0],
                test_end=test_df.index[-1],
                best_params=best_params,
                train_metrics=train_result.metrics,
                test_metrics=test_result.metrics
            )
            window_results.append(window_result)

            # Accumulate test results
            all_test_equity.append(test_result.equity_curve)
            if len(test_result.trades) > 0:
                all_test_trades.append(test_result.trades)

        # Combine test results
        combined_equity = pd.concat(all_test_equity)
        combined_trades = pd.concat(all_test_trades) if all_test_trades else pd.DataFrame()

        combined_returns = combined_equity.pct_change().fillna(0)
        combined_metrics = self.metrics_calc.calculate_all(
            combined_equity, combined_returns, combined_trades
        )

        # Calculate parameter stability
        param_stability = self._calculate_param_stability(all_params)

        # Determine robustness
        is_robust = self._assess_robustness(window_results, param_stability)

        return WalkForwardResult(
            windows=window_results,
            combined_test_metrics=combined_metrics,
            combined_equity=combined_equity,
            combined_trades=combined_trades,
            parameter_stability=param_stability,
            is_robust=is_robust
        )

    def _calculate_param_stability(self, all_params: List[Dict]) -> Dict[str, float]:
        """
        Calculate how stable each parameter was across windows.

        Returns coefficient of variation (lower = more stable).
        """
        if not all_params:
            return {}

        stability = {}
        param_names = all_params[0].keys()

        for param in param_names:
            values = [p[param] for p in all_params]

            # Handle boolean parameters
            if isinstance(values[0], bool):
                # Percentage of True values
                stability[param] = sum(values) / len(values)
            else:
                # Coefficient of variation
                values = np.array(values, dtype=float)
                if values.std() == 0:
                    stability[param] = 0.0
                else:
                    stability[param] = values.std() / values.mean()

        return stability

    def _assess_robustness(
        self,
        windows: List[WalkForwardWindow],
        param_stability: Dict[str, float]
    ) -> bool:
        """
        Assess if strategy is robust.

        Criteria:
        - Most windows profitable
        - Low parameter variation
        - Reasonable test/train performance ratio
        """
        if len(windows) == 0:
            return False

        # Count profitable test windows
        profitable_windows = sum(
            1 for w in windows
            if w.test_metrics.return_metrics.total_return_pct > 0
        )
        profitable_ratio = profitable_windows / len(windows)

        # Check parameter stability
        numeric_params = [v for k, v in param_stability.items() if not isinstance(v, bool)]
        avg_cv = np.mean(numeric_params) if numeric_params else 0

        # Check train/test consistency
        train_sharpes = [w.train_metrics.risk_adjusted.sharpe_ratio for w in windows]
        test_sharpes = [w.test_metrics.risk_adjusted.sharpe_ratio for w in windows]

        avg_train = np.mean(train_sharpes)
        avg_test = np.mean(test_sharpes)

        # Robustness criteria
        is_robust = (
            profitable_ratio >= 0.5 and  # At least 50% profitable
            avg_cv < 0.5 and  # Parameters reasonably stable
            avg_test > 0 and  # Positive test Sharpe
            (avg_train == 0 or avg_test / avg_train > 0.3)  # Test not too much worse than train
        )

        return is_robust

    def generate_report(self, result: WalkForwardResult) -> str:
        """
        Generate a human-readable report.

        Args:
            result: Walk-forward optimization result

        Returns:
            Formatted report string
        """
        lines = [
            "=" * 70,
            "WALK-FORWARD OPTIMIZATION REPORT",
            "=" * 70,
            "",
            f"Number of Windows: {len(result.windows)}",
            f"Strategy Robust: {'YES' if result.is_robust else 'NO'}",
            "",
            "--- Combined Out-of-Sample Performance ---",
            f"Total Return: {result.combined_test_metrics.return_metrics.total_return_pct:.2f}%",
            f"Annualized Return: {result.combined_test_metrics.return_metrics.annualized_return_pct:.2f}%",
            f"Sharpe Ratio: {result.combined_test_metrics.risk_adjusted.sharpe_ratio:.3f}",
            f"Sortino Ratio: {result.combined_test_metrics.risk_adjusted.sortino_ratio:.3f}",
            f"Max Drawdown: {result.combined_test_metrics.risk_metrics.max_drawdown_pct:.2f}%",
            f"Win Rate: {result.combined_test_metrics.trade_metrics.win_rate:.1f}%",
            f"Profit Factor: {result.combined_test_metrics.trade_metrics.profit_factor:.2f}",
            f"Total Trades: {result.combined_test_metrics.trade_metrics.total_trades}",
            "",
            "--- Parameter Stability ---"
        ]

        for param, stability in result.parameter_stability.items():
            if isinstance(stability, bool):
                lines.append(f"  {param}: {stability}")
            else:
                lines.append(f"  {param}: CV={stability:.3f}")

        lines.extend([
            "",
            "--- Window-by-Window Performance ---"
        ])

        for w in result.windows:
            lines.append(
                f"  Window {w.window_id + 1}: "
                f"Train Sharpe={w.train_metrics.risk_adjusted.sharpe_ratio:.2f}, "
                f"Test Sharpe={w.test_metrics.risk_adjusted.sharpe_ratio:.2f}, "
                f"Test Return={w.test_metrics.return_metrics.total_return_pct:.1f}%"
            )

        lines.extend([
            "",
            "=" * 70
        ])

        return "\n".join(lines)


def create_walk_forward_optimizer(
    train_days: int = 180,
    test_days: int = 60,
    step_days: int = 30
) -> WalkForwardOptimizer:
    """Create a walk-forward optimizer instance."""
    return WalkForwardOptimizer(train_days, test_days, step_days)
