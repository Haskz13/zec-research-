"""
Performance Metrics for Backtesting.

Calculates comprehensive performance metrics for strategy evaluation:
- Return metrics (total, annualized, risk-adjusted)
- Risk metrics (max drawdown, volatility, VaR)
- Trade metrics (win rate, profit factor, avg trade)
- Statistical metrics (Sharpe, Sortino, Calmar)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from ..utils.config import get_config


@dataclass
class TradeMetrics:
    """Metrics for individual trades."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    avg_trade_duration: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0


@dataclass
class ReturnMetrics:
    """Return-based metrics."""
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    buy_hold_return_pct: float = 0.0
    excess_return_pct: float = 0.0
    best_month_pct: float = 0.0
    worst_month_pct: float = 0.0
    positive_months: int = 0
    negative_months: int = 0


@dataclass
class RiskMetrics:
    """Risk-based metrics."""
    max_drawdown_pct: float = 0.0
    avg_drawdown_pct: float = 0.0
    max_drawdown_duration: int = 0
    volatility_annualized: float = 0.0
    downside_volatility: float = 0.0
    var_95: float = 0.0  # Value at Risk 95%
    cvar_95: float = 0.0  # Conditional VaR 95%


@dataclass
class RiskAdjustedMetrics:
    """Risk-adjusted performance metrics."""
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    information_ratio: float = 0.0
    omega_ratio: float = 0.0


@dataclass
class BacktestMetrics:
    """Complete backtest performance metrics."""
    trade_metrics: TradeMetrics = field(default_factory=TradeMetrics)
    return_metrics: ReturnMetrics = field(default_factory=ReturnMetrics)
    risk_metrics: RiskMetrics = field(default_factory=RiskMetrics)
    risk_adjusted: RiskAdjustedMetrics = field(default_factory=RiskAdjustedMetrics)

    # Statistical validation
    p_value_vs_random: float = 1.0  # p-value vs random baseline
    is_statistically_significant: bool = False


class MetricsCalculator:
    """
    Calculate performance metrics from backtest results.

    Assumes input is a DataFrame with:
    - 'equity': Portfolio equity curve
    - 'returns': Period returns
    - 'trades': Trade log (optional)
    """

    def __init__(self, risk_free_rate: float = 0.0, periods_per_year: int = 365):
        """
        Initialize metrics calculator.

        Args:
            risk_free_rate: Annual risk-free rate (default 0 for crypto)
            periods_per_year: Trading periods per year (365 for crypto)
        """
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self.config = get_config()

    def calculate_all(
        self,
        equity_curve: pd.Series,
        returns: pd.Series,
        trades: pd.DataFrame = None,
        benchmark: pd.Series = None
    ) -> BacktestMetrics:
        """
        Calculate all performance metrics.

        Args:
            equity_curve: Portfolio equity over time
            returns: Period returns
            trades: DataFrame with trade details (optional)
            benchmark: Benchmark returns for comparison (optional)

        Returns:
            BacktestMetrics with all calculated metrics
        """
        metrics = BacktestMetrics()

        # Trade metrics
        if trades is not None and len(trades) > 0:
            metrics.trade_metrics = self._calculate_trade_metrics(trades)

        # Return metrics
        metrics.return_metrics = self._calculate_return_metrics(
            equity_curve, returns, benchmark
        )

        # Risk metrics
        metrics.risk_metrics = self._calculate_risk_metrics(equity_curve, returns)

        # Risk-adjusted metrics
        metrics.risk_adjusted = self._calculate_risk_adjusted_metrics(
            returns, metrics.risk_metrics, benchmark
        )

        return metrics

    def _calculate_trade_metrics(self, trades: pd.DataFrame) -> TradeMetrics:
        """Calculate trade-level metrics."""
        if "pnl_pct" not in trades.columns:
            return TradeMetrics()

        pnl = trades["pnl_pct"]
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]

        total_trades = len(trades)
        winning_trades = len(wins)
        losing_trades = len(losses)

        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = losses.mean() if len(losses) > 0 else 0

        # Profit factor
        gross_profit = wins.sum() if len(wins) > 0 else 0
        gross_loss = abs(losses.sum()) if len(losses) > 0 else 1
        profit_factor = gross_profit / gross_loss if gross_loss != 0 else 0

        # Expectancy
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        # Duration
        avg_duration = 0
        if "duration" in trades.columns:
            avg_duration = trades["duration"].mean()

        return TradeMetrics(
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate * 100,
            avg_win=avg_win * 100,
            avg_loss=avg_loss * 100,
            largest_win=wins.max() * 100 if len(wins) > 0 else 0,
            largest_loss=losses.min() * 100 if len(losses) > 0 else 0,
            avg_trade_duration=avg_duration,
            profit_factor=profit_factor,
            expectancy=expectancy * 100
        )

    def _calculate_return_metrics(
        self,
        equity: pd.Series,
        returns: pd.Series,
        benchmark: pd.Series = None
    ) -> ReturnMetrics:
        """Calculate return metrics."""
        if len(equity) < 2:
            return ReturnMetrics()

        # Total return
        total_return = (equity.iloc[-1] / equity.iloc[0]) - 1

        # Annualized return
        days = (equity.index[-1] - equity.index[0]).days if hasattr(equity.index[-1], 'days') else len(equity)
        years = max(days / 365, 1/365)
        annualized = (1 + total_return) ** (1 / years) - 1

        # Buy and hold comparison
        buy_hold_return = 0.0
        if benchmark is not None and len(benchmark) > 0:
            start_val = benchmark.iloc[0]
            end_val = benchmark.iloc[-1]
            if start_val > 0:
                buy_hold_return = (end_val / start_val) - 1
            else:
                buy_hold_return = 0.0

        # Monthly returns
        monthly_returns = returns.resample("ME").sum() if hasattr(returns.index, 'to_period') else returns

        return ReturnMetrics(
            total_return_pct=total_return * 100,
            annualized_return_pct=annualized * 100,
            buy_hold_return_pct=buy_hold_return * 100,
            excess_return_pct=(total_return - buy_hold_return) * 100,
            best_month_pct=monthly_returns.max() * 100 if len(monthly_returns) > 0 else 0,
            worst_month_pct=monthly_returns.min() * 100 if len(monthly_returns) > 0 else 0,
            positive_months=len(monthly_returns[monthly_returns > 0]),
            negative_months=len(monthly_returns[monthly_returns < 0])
        )

    def _calculate_risk_metrics(
        self,
        equity: pd.Series,
        returns: pd.Series
    ) -> RiskMetrics:
        """Calculate risk metrics."""
        if len(equity) < 2:
            return RiskMetrics()

        # Drawdown calculation
        running_max = equity.expanding().max()
        drawdown = (equity - running_max) / running_max

        max_dd = drawdown.min()
        avg_dd = drawdown[drawdown < 0].mean() if len(drawdown[drawdown < 0]) > 0 else 0

        # Max drawdown duration
        is_underwater = drawdown < 0
        underwater_periods = is_underwater.astype(int)
        dd_duration = 0
        current_duration = 0
        for val in underwater_periods:
            if val == 1:
                current_duration += 1
                dd_duration = max(dd_duration, current_duration)
            else:
                current_duration = 0

        # Volatility
        volatility = returns.std() * np.sqrt(self.periods_per_year)

        # Downside volatility (only negative returns)
        negative_returns = returns[returns < 0]
        downside_vol = negative_returns.std() * np.sqrt(self.periods_per_year) if len(negative_returns) > 0 else 0

        # VaR and CVaR
        var_95 = returns.quantile(0.05)
        cvar_95 = returns[returns <= var_95].mean() if len(returns[returns <= var_95]) > 0 else var_95

        return RiskMetrics(
            max_drawdown_pct=max_dd * 100,
            avg_drawdown_pct=avg_dd * 100,
            max_drawdown_duration=dd_duration,
            volatility_annualized=volatility * 100,
            downside_volatility=downside_vol * 100,
            var_95=var_95 * 100,
            cvar_95=cvar_95 * 100
        )

    def _calculate_risk_adjusted_metrics(
        self,
        returns: pd.Series,
        risk_metrics: RiskMetrics,
        benchmark: pd.Series = None
    ) -> RiskAdjustedMetrics:
        """Calculate risk-adjusted performance metrics."""
        if len(returns) < 10:
            return RiskAdjustedMetrics()

        # Annualized return
        total_return = (1 + returns).prod() - 1
        days = len(returns)
        years = max(days / self.periods_per_year, 1/365)
        annualized_return = (1 + total_return) ** (1 / years) - 1

        # Sharpe Ratio
        volatility = returns.std() * np.sqrt(self.periods_per_year)
        sharpe = (annualized_return - self.risk_free_rate) / volatility if volatility > 0 else 0

        # Sortino Ratio
        downside_vol = risk_metrics.downside_volatility / 100
        sortino = (annualized_return - self.risk_free_rate) / downside_vol if downside_vol > 0 else 0

        # Calmar Ratio
        max_dd = abs(risk_metrics.max_drawdown_pct / 100)
        calmar = annualized_return / max_dd if max_dd > 0 else 0

        # Information Ratio (if benchmark available)
        information = 0
        if benchmark is not None and len(benchmark) > 0:
            excess_returns = returns - benchmark
            tracking_error = excess_returns.std() * np.sqrt(self.periods_per_year)
            if tracking_error > 0:
                information = excess_returns.mean() * self.periods_per_year / tracking_error

        # Omega Ratio
        threshold = 0
        above_threshold = returns[returns > threshold].sum()
        below_threshold = abs(returns[returns < threshold].sum())
        omega = above_threshold / below_threshold if below_threshold > 0 else 0

        return RiskAdjustedMetrics(
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            information_ratio=information,
            omega_ratio=omega
        )

    def compare_to_random(
        self,
        returns: pd.Series,
        n_simulations: int = 1000
    ) -> Tuple[float, bool]:
        """
        Compare strategy returns to random baseline using Monte Carlo.

        Args:
            returns: Strategy returns
            n_simulations: Number of random simulations

        Returns:
            Tuple of (p_value, is_significant)
        """
        strategy_sharpe = self._quick_sharpe(returns)

        # Generate random returns with same distribution
        random_sharpes = []
        for _ in range(n_simulations):
            random_returns = np.random.permutation(returns.values)
            random_sharpes.append(self._quick_sharpe(pd.Series(random_returns)))

        # Calculate p-value
        random_sharpes = np.array(random_sharpes)
        p_value = (random_sharpes >= strategy_sharpe).sum() / n_simulations

        return p_value, p_value < 0.05

    def _quick_sharpe(self, returns: pd.Series) -> float:
        """Quick Sharpe ratio calculation."""
        if len(returns) < 2 or returns.std() == 0:
            return 0
        return returns.mean() / returns.std() * np.sqrt(self.periods_per_year)


def create_metrics_calculator(
    risk_free_rate: float = 0.0,
    periods_per_year: int = 365
) -> MetricsCalculator:
    """Create a metrics calculator instance."""
    return MetricsCalculator(risk_free_rate, periods_per_year)
