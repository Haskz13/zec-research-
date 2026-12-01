#!/usr/bin/env python3
"""
Run backtests on specific ZEC price movement periods:
1. Run up to $800 level (2017)
2. Drop from $800 level (2018)
3. Run up to ATH ~$370 (2021)
4. Drop from ATH (2021-2022)
"""

import sys
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime

# Add project to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.backtest.engine import BacktestEngine, BacktestConfig, SignalStrategy
from src.backtest.metrics import MetricsCalculator
from src.signals.composite_builder import CompositeBuilder

# Load historical data
data_path = os.path.join(project_root, "data", "zec_full_history.parquet")
periods_path = os.path.join(project_root, "data", "backtest_periods.json")

def load_data():
    """Load historical data."""
    df = pd.read_parquet(data_path)
    with open(periods_path) as f:
        periods = json.load(f)
    return df, periods


def run_backtest_on_period(df, period, strategy_params=None):
    """Run backtest on a specific period."""

    start = pd.Timestamp(period["start"])
    end = pd.Timestamp(period["end"])

    # Get data for this period
    period_df = df.loc[start:end].copy()

    if len(period_df) < 20:
        return None, f"Insufficient data: {len(period_df)} days"

    print(f"\n{'='*60}")
    print(f"BACKTEST: {period['name']}")
    print(f"{'='*60}")
    print(f"Period: {start.date()} to {end.date()} ({len(period_df)} days)")
    print(f"Price: ${period['start_price']:.2f} -> ${period['end_price']:.2f}")
    print(f"Type: {period['type'].upper()}")

    # Configure backtest
    config = BacktestConfig(
        initial_capital=10000,
        position_size_pct=1.0,
        slippage_pct=0.001,
        trading_fee_pct=0.001,
        allow_shorting=period["type"] == "drop",  # Allow shorts on drops
        stop_loss_pct=0.10,  # 10% stop loss
        take_profit_pct=0.30  # 30% take profit
    )

    # Strategy parameters - use different settings for bull vs bear
    if period["type"] == "run_up":
        strategy = SignalStrategy(
            bull_entry_threshold=65,
            bull_exit_threshold=40,
            bear_entry_threshold=80,  # Higher threshold for counter-trend
            bear_exit_threshold=50,
            use_regime_filter=True
        )
    else:  # drop
        strategy = SignalStrategy(
            bull_entry_threshold=80,  # Higher threshold for counter-trend
            bull_exit_threshold=50,
            bear_entry_threshold=65,
            bear_exit_threshold=40,
            use_regime_filter=True
        )

    try:
        # Calculate composite scores
        composite = CompositeBuilder()
        scores = composite.calculate_scores(period_df)

        # Generate signals
        signals = strategy.generate_signals(scores)

        # Print signal statistics
        long_signals = (signals == 1).sum()
        short_signals = (signals == -1).sum()
        flat_signals = (signals == 0).sum()
        print(f"\nSignal distribution:")
        print(f"  Long: {long_signals} ({long_signals/len(signals)*100:.1f}%)")
        print(f"  Short: {short_signals} ({short_signals/len(signals)*100:.1f}%)")
        print(f"  Flat: {flat_signals} ({flat_signals/len(signals)*100:.1f}%)")

        # Run backtest
        engine = BacktestEngine(config)
        result = engine.run(period_df, signals)

        # Print results
        metrics = result.metrics

        print(f"\n--- Performance Metrics ---")
        print(f"Total Return: {metrics.return_metrics.total_return_pct:.2f}%")
        print(f"Buy & Hold Return: {metrics.return_metrics.buy_hold_return_pct:.2f}%")
        print(f"Excess Return: {metrics.return_metrics.excess_return_pct:.2f}%")
        print(f"Sharpe Ratio: {metrics.risk_adjusted.sharpe_ratio:.3f}")
        print(f"Sortino Ratio: {metrics.risk_adjusted.sortino_ratio:.3f}")
        print(f"Max Drawdown: {metrics.risk_metrics.max_drawdown_pct:.2f}%")

        print(f"\n--- Trade Metrics ---")
        print(f"Total Trades: {metrics.trade_metrics.total_trades}")
        print(f"Win Rate: {metrics.trade_metrics.win_rate:.1f}%")
        print(f"Profit Factor: {metrics.trade_metrics.profit_factor:.2f}")
        print(f"Avg Win: {metrics.trade_metrics.avg_win:.2f}%")
        print(f"Avg Loss: {metrics.trade_metrics.avg_loss:.2f}%")

        # Determine if strategy beat buy & hold
        beat_benchmark = metrics.return_metrics.total_return_pct > metrics.return_metrics.buy_hold_return_pct

        print(f"\n{'✓ BEAT' if beat_benchmark else '✗ UNDERPERFORMED'} Buy & Hold by {metrics.return_metrics.excess_return_pct:.2f}%")

        return result, metrics

    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()
        return None, str(e)


def run_all_backtests():
    """Run backtests on all periods."""

    print("\n" + "="*70)
    print("ZEC ANALYZER - PERIOD BACKTESTS")
    print("="*70)
    print("\nThis analysis covers:")
    print("1. Run to $800 level (2017 bull run)")
    print("2. Drop from $800 level (2018 bear market)")
    print("3. Run to ATH ~$370 (2021 bull run)")
    print("4. Drop from ATH (2021-2022 bear market)")

    df, periods = load_data()

    print(f"\nLoaded {len(df)} days of historical data")
    print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")

    results = {}

    for i, period in enumerate(periods, 1):
        result, metrics = run_backtest_on_period(df, period)
        results[period["name"]] = {
            "result": result,
            "metrics": metrics,
            "period": period
        }

    # Summary comparison
    print("\n" + "="*70)
    print("SUMMARY COMPARISON")
    print("="*70)

    print(f"\n{'Period':<30} {'Return%':>10} {'B&H%':>10} {'Excess%':>10} {'Sharpe':>8} {'Trades':>8}")
    print("-" * 76)

    for name, data in results.items():
        if data["result"] is not None:
            m = data["metrics"]
            print(f"{name:<30} {m.return_metrics.total_return_pct:>10.1f} "
                  f"{m.return_metrics.buy_hold_return_pct:>10.1f} "
                  f"{m.return_metrics.excess_return_pct:>10.1f} "
                  f"{m.risk_adjusted.sharpe_ratio:>8.3f} "
                  f"{m.trade_metrics.total_trades:>8}")

    # Analysis insights
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)

    bull_runs = [r for r in results.values() if r["period"]["type"] == "run_up" and r["result"]]
    bear_runs = [r for r in results.values() if r["period"]["type"] == "drop" and r["result"]]

    if bull_runs:
        avg_bull_sharpe = np.mean([r["metrics"].risk_adjusted.sharpe_ratio for r in bull_runs])
        print(f"\nBull Runs (n={len(bull_runs)}):")
        print(f"  Average Sharpe: {avg_bull_sharpe:.3f}")

    if bear_runs:
        avg_bear_sharpe = np.mean([r["metrics"].risk_adjusted.sharpe_ratio for r in bear_runs])
        print(f"\nBear Runs (n={len(bear_runs)}):")
        print(f"  Average Sharpe: {avg_bear_sharpe:.3f}")

    # Check which periods the strategy beat buy & hold
    beat_count = sum(1 for r in results.values()
                     if r["result"] and r["metrics"].return_metrics.excess_return_pct > 0)
    total = sum(1 for r in results.values() if r["result"])

    print(f"\nStrategy beat Buy & Hold in {beat_count}/{total} periods")

    return results


if __name__ == "__main__":
    results = run_all_backtests()
