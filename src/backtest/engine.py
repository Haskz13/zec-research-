"""
Backtesting Engine for ZEC Technical Analysis.

Provides realistic strategy backtesting with:
- Configurable slippage and trading fees
- Position sizing
- Trade logging
- Equity curve generation
- Multiple signal interpretation modes
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Callable, Tuple
import pandas as pd
import numpy as np

from .metrics import MetricsCalculator, BacktestMetrics
from ..signals import CompositeBuilder
from ..utils.config import get_config
from ..utils.logger import get_logger

logger = get_logger("backtest_engine")


@dataclass
class Trade:
    """Represents a single trade."""
    entry_time: datetime
    entry_price: float
    direction: str  # "LONG" or "SHORT"
    size: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    exit_reason: str = ""


@dataclass
class BacktestConfig:
    """Configuration for backtest execution."""
    initial_capital: float = 10000.0
    position_size_pct: float = 1.0  # 100% of capital per trade
    slippage_pct: float = 0.001  # 0.1%
    trading_fee_pct: float = 0.001  # 0.1%
    allow_shorting: bool = False
    max_positions: int = 1
    stop_loss_pct: Optional[float] = None  # e.g., 0.05 for 5%
    take_profit_pct: Optional[float] = None


@dataclass
class BacktestResult:
    """Complete backtest result."""
    config: BacktestConfig
    equity_curve: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    metrics: BacktestMetrics
    benchmark_returns: pd.Series


class SignalStrategy:
    """
    Strategy that converts composite signals to trading decisions.

    Configurable entry/exit thresholds for bull/bear scores.
    """

    def __init__(
        self,
        bull_entry_threshold: float = 70,
        bull_exit_threshold: float = 40,
        bear_entry_threshold: float = 70,
        bear_exit_threshold: float = 40,
        use_regime_filter: bool = True
    ):
        """
        Initialize signal strategy.

        Args:
            bull_entry_threshold: Bull score threshold for long entry
            bull_exit_threshold: Bull score threshold for long exit
            bear_entry_threshold: Bear score for short entry
            bear_exit_threshold: Bear score for short exit
            use_regime_filter: Only trade in trending regimes
        """
        self.bull_entry = bull_entry_threshold
        self.bull_exit = bull_exit_threshold
        self.bear_entry = bear_entry_threshold
        self.bear_exit = bear_exit_threshold
        self.use_regime_filter = use_regime_filter

    def generate_signals(self, scores_df: pd.DataFrame) -> pd.Series:
        """
        Generate trading signals from composite scores.

        Args:
            scores_df: DataFrame with bull_score, bear_score, regime

        Returns:
            Series with signals: 1 (long), -1 (short), 0 (flat)
        """
        signal = pd.Series(0, index=scores_df.index)

        bull = scores_df["bull_score"]
        bear = scores_df["bear_score"]

        # Regime filter
        if self.use_regime_filter and "regime" in scores_df.columns:
            trending_up = scores_df["regime"] == "TRENDING_UP"
            trending_down = scores_df["regime"] == "TRENDING_DOWN"
        else:
            trending_up = pd.Series(True, index=scores_df.index)
            trending_down = pd.Series(True, index=scores_df.index)

        # Long signals
        long_entry = (bull >= self.bull_entry) & (bull > bear)
        if self.use_regime_filter:
            long_entry = long_entry & trending_up

        # Short signals
        short_entry = (bear >= self.bear_entry) & (bear > bull)
        if self.use_regime_filter:
            short_entry = short_entry & trending_down

        # Set signals
        signal[long_entry] = 1
        signal[short_entry] = -1

        return signal


class BacktestEngine:
    """
    Main backtesting engine.

    Simulates trading based on signals with realistic execution.
    """

    def __init__(self, config: BacktestConfig = None):
        """
        Initialize the backtest engine.

        Args:
            config: Backtest configuration
        """
        self.config = config or BacktestConfig()
        self.metrics_calc = MetricsCalculator()
        self._config = get_config()

    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        price_col: str = "close"
    ) -> BacktestResult:
        """
        Run backtest with given signals.

        Args:
            df: OHLCV DataFrame
            signals: Series of signals (1=long, -1=short, 0=flat)
            price_col: Column to use for price

        Returns:
            BacktestResult with complete backtest data
        """
        prices = df[price_col]

        # Initialize tracking
        equity = pd.Series(index=df.index, dtype=float)
        equity.iloc[0] = self.config.initial_capital

        position = 0  # Current position (-1, 0, 1)
        position_size = 0  # Size in units
        entry_price = 0
        entry_time = None
        cash = self.config.initial_capital

        trades = []

        # Run simulation
        for i in range(1, len(df)):
            current_price = prices.iloc[i]
            prev_price = prices.iloc[i - 1]
            current_signal = signals.iloc[i] if i < len(signals) else 0
            current_time = df.index[i]

            # Calculate current equity
            if position == 1:
                # Long position: equity = cash + position value
                current_equity = cash + position_size * current_price
            elif position == -1:
                # Short position: equity = cash + unrealized P&L
                # (cash remains unchanged when entering short, profit when price drops)
                current_equity = cash + position_size * (entry_price - current_price)
            else:
                current_equity = cash

            equity.iloc[i] = current_equity

            # Check for stop loss / take profit
            if position != 0:
                pnl_pct = (current_price - entry_price) / entry_price * position

                # Stop loss
                if self.config.stop_loss_pct and pnl_pct <= -self.config.stop_loss_pct:
                    self._close_position(
                        trades, current_time, current_price, entry_time, entry_price,
                        position, position_size, "STOP_LOSS"
                    )
                    cash = current_equity
                    position = 0
                    position_size = 0
                    continue

                # Take profit
                if self.config.take_profit_pct and pnl_pct >= self.config.take_profit_pct:
                    self._close_position(
                        trades, current_time, current_price, entry_time, entry_price,
                        position, position_size, "TAKE_PROFIT"
                    )
                    cash = current_equity
                    position = 0
                    position_size = 0
                    continue

            # Signal-based position changes
            if current_signal == 1 and position <= 0:
                # Enter long (close short if any)
                if position == -1:
                    self._close_position(
                        trades, current_time, current_price, entry_time, entry_price,
                        position, position_size, "SIGNAL_REVERSAL"
                    )
                    cash = current_equity

                # Open long
                exec_price = self._apply_slippage(current_price, "BUY")
                exec_price = self._apply_fee(exec_price, "BUY")
                position_size = (cash * self.config.position_size_pct) / exec_price
                entry_price = exec_price
                entry_time = current_time
                position = 1
                cash = cash - position_size * exec_price

            elif current_signal == -1 and position >= 0 and self.config.allow_shorting:
                # Enter short (close long if any)
                if position == 1:
                    self._close_position(
                        trades, current_time, current_price, entry_time, entry_price,
                        position, position_size, "SIGNAL_REVERSAL"
                    )
                    cash = current_equity

                # Open short
                exec_price = self._apply_slippage(current_price, "SELL")
                exec_price = self._apply_fee(exec_price, "SELL")
                position_size = (cash * self.config.position_size_pct) / exec_price
                entry_price = exec_price
                entry_time = current_time
                position = -1

            elif current_signal == 0 and position != 0:
                # Exit position
                self._close_position(
                    trades, current_time, current_price, entry_time, entry_price,
                    position, position_size, "SIGNAL_EXIT"
                )
                cash = current_equity
                position = 0
                position_size = 0

        # Close any remaining position at end
        if position != 0:
            self._close_position(
                trades, df.index[-1], prices.iloc[-1], entry_time, entry_price,
                position, position_size, "END_OF_DATA"
            )

        # Calculate returns
        returns = equity.pct_change().fillna(0)

        # Benchmark (buy and hold) - pass raw prices for comparison
        benchmark = prices.copy()
        benchmark_returns = prices.pct_change().fillna(0)

        # Create trades DataFrame
        trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

        # Calculate metrics
        metrics = self.metrics_calc.calculate_all(
            equity, returns, trades_df, benchmark
        )

        return BacktestResult(
            config=self.config,
            equity_curve=equity,
            returns=returns,
            trades=trades_df,
            metrics=metrics,
            benchmark_returns=benchmark_returns
        )

    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage to execution price."""
        if side == "BUY":
            return price * (1 + self.config.slippage_pct)
        else:
            return price * (1 - self.config.slippage_pct)

    def _apply_fee(self, price: float, side: str) -> float:
        """Apply trading fee to execution price."""
        if side == "BUY":
            return price * (1 + self.config.trading_fee_pct)
        else:
            return price * (1 - self.config.trading_fee_pct)

    def _close_position(
        self,
        trades: List,
        exit_time: datetime,
        exit_price: float,
        entry_time: datetime,
        entry_price: float,
        position: int,
        position_size: float,
        exit_reason: str
    ):
        """Record a closed trade."""
        exec_price = self._apply_slippage(exit_price, "SELL" if position == 1 else "BUY")
        exec_price = self._apply_fee(exec_price, "SELL" if position == 1 else "BUY")

        pnl = position_size * (exec_price - entry_price) * position
        pnl_pct = (exec_price - entry_price) / entry_price * position

        duration = (exit_time - entry_time).total_seconds() / 3600 if entry_time else 0

        trades.append({
            "entry_time": entry_time,
            "entry_price": entry_price,
            "exit_time": exit_time,
            "exit_price": exec_price,
            "direction": "LONG" if position == 1 else "SHORT",
            "size": position_size,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "duration": duration,
            "exit_reason": exit_reason
        })

    def run_with_composite_signals(
        self,
        df: pd.DataFrame,
        strategy: SignalStrategy = None
    ) -> BacktestResult:
        """
        Run backtest using composite signal generator.

        Args:
            df: OHLCV DataFrame
            strategy: Signal strategy configuration

        Returns:
            BacktestResult
        """
        strategy = strategy or SignalStrategy()

        # Calculate composite scores
        composite = CompositeBuilder()
        scores = composite.calculate_scores(df)

        # Generate signals
        signals = strategy.generate_signals(scores)

        # Run backtest
        return self.run(df, signals)


def create_backtest_engine(config: BacktestConfig = None) -> BacktestEngine:
    """Create a backtest engine instance."""
    return BacktestEngine(config)
