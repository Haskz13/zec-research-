#!/usr/bin/env python3
"""
ZEC Technical Analysis System - Main Analyzer Interface

Usage:
    from zec_analyzer import ZECAnalyzer

    analyzer = ZECAnalyzer()
    analyzer.update_data()  # Fetch latest data
    signals = analyzer.get_signals()
    print(signals)

CLI:
    python zec_analyzer.py --current         # Current signals
    python zec_analyzer.py --backtest        # Run full backtest
    python zec_analyzer.py --timeframe 4h    # Focus on specific timeframe
    python zec_analyzer.py --export csv      # Export signals to CSV
"""

import sys
import json
import click
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data import DataManager
from src.signals import SignalGenerator, create_signal_generator
from src.backtest import (
    BacktestEngine, BacktestConfig, SignalStrategy,
    WalkForwardOptimizer, create_walk_forward_optimizer
)
from src.utils import setup_logger, get_logger, get_config


class ZECAnalyzer:
    """
    Main interface for ZEC technical analysis.

    Provides:
    - Real-time signal generation
    - Multi-timeframe analysis
    - Backtesting capabilities
    - Data management
    """

    def __init__(self, debug: bool = False):
        """
        Initialize the ZEC analyzer.

        Args:
            debug: Enable debug logging
        """
        self.config = get_config()
        setup_logger(level="DEBUG" if debug else "INFO")
        self.logger = get_logger("zec_analyzer")

        self.data_manager = DataManager()
        self.signal_generator = SignalGenerator()

    def update_data(self, force: bool = False) -> Dict[str, int]:
        """
        Update all price data from sources.

        Args:
            force: Force full refresh (not incremental)

        Returns:
            Dict with update counts per timeframe
        """
        self.logger.info("Updating ZEC price data...")

        if force:
            return {
                tf: len(self.data_manager.fetch_timeframe_data(tf, force_refresh=True) or [])
                for tf in self.config.timeframes.timeframes.keys()
            }
        else:
            return self.data_manager.update_data()

    def get_signals(
        self,
        timeframes: List[str] = None,
        force_refresh: bool = False
    ) -> Dict:
        """
        Get current trading signals for all timeframes.

        Args:
            timeframes: Specific timeframes to analyze (default: all)
            force_refresh: Force data refresh

        Returns:
            Dict with complete signal analysis
        """
        return self.signal_generator.get_signals_dict(timeframes, force_refresh)

    def get_timeframe_signal(self, timeframe: str) -> Dict:
        """
        Get signal for a specific timeframe.

        Args:
            timeframe: Timeframe to analyze (15m, 1h, 4h, 1d, 1w)

        Returns:
            Dict with timeframe signal details
        """
        result = self.signal_generator.get_signals([timeframe])

        if timeframe in result.timeframes:
            sig = result.timeframes[timeframe]
            return {
                "timeframe": timeframe,
                "bull_score": sig.bull_score,
                "bear_score": sig.bear_score,
                "regime": sig.regime,
                "confidence": sig.confidence,
                "key_levels": sig.key_levels,
                "active_signals": sig.active_signals,
                "trend_strength": sig.trend_strength,
                "volatility": sig.volatility
            }

        return {"error": f"No data for {timeframe}"}

    def run_backtest(
        self,
        timeframe: str = "4h",
        initial_capital: float = 10000,
        walk_forward: bool = True
    ) -> Dict:
        """
        Run backtest on historical data.

        Args:
            timeframe: Timeframe to backtest
            initial_capital: Starting capital
            walk_forward: Use walk-forward optimization

        Returns:
            Dict with backtest results
        """
        self.logger.info(f"Running backtest on {timeframe}...")

        # Fetch data
        df = self.data_manager.fetch_timeframe_data(timeframe, force_refresh=False)

        if df is None or len(df) < 200:
            return {"error": "Insufficient data for backtest"}

        config = BacktestConfig(
            initial_capital=initial_capital,
            slippage_pct=self.config.analysis.slippage_pct,
            trading_fee_pct=self.config.analysis.trading_fee_pct
        )

        if walk_forward:
            optimizer = create_walk_forward_optimizer(
                train_days=self.config.analysis.training_window_days,
                test_days=self.config.analysis.testing_window_days
            )

            try:
                result = optimizer.run(df, config)

                return {
                    "type": "walk_forward",
                    "timeframe": timeframe,
                    "windows": len(result.windows),
                    "is_robust": result.is_robust,
                    "metrics": {
                        "total_return_pct": result.combined_test_metrics.return_metrics.total_return_pct,
                        "annualized_return_pct": result.combined_test_metrics.return_metrics.annualized_return_pct,
                        "sharpe_ratio": result.combined_test_metrics.risk_adjusted.sharpe_ratio,
                        "sortino_ratio": result.combined_test_metrics.risk_adjusted.sortino_ratio,
                        "max_drawdown_pct": result.combined_test_metrics.risk_metrics.max_drawdown_pct,
                        "win_rate": result.combined_test_metrics.trade_metrics.win_rate,
                        "profit_factor": result.combined_test_metrics.trade_metrics.profit_factor,
                        "total_trades": result.combined_test_metrics.trade_metrics.total_trades
                    },
                    "parameter_stability": result.parameter_stability,
                    "report": optimizer.generate_report(result)
                }

            except Exception as e:
                self.logger.error(f"Walk-forward failed: {e}")
                return {"error": str(e)}

        else:
            # Simple backtest
            engine = BacktestEngine(config)
            result = engine.run_with_composite_signals(df)

            return {
                "type": "simple",
                "timeframe": timeframe,
                "metrics": {
                    "total_return_pct": result.metrics.return_metrics.total_return_pct,
                    "buy_hold_return_pct": result.metrics.return_metrics.buy_hold_return_pct,
                    "excess_return_pct": result.metrics.return_metrics.excess_return_pct,
                    "sharpe_ratio": result.metrics.risk_adjusted.sharpe_ratio,
                    "max_drawdown_pct": result.metrics.risk_metrics.max_drawdown_pct,
                    "win_rate": result.metrics.trade_metrics.win_rate,
                    "total_trades": result.metrics.trade_metrics.total_trades
                }
            }

    def get_price(self) -> Dict:
        """
        Get current ZEC price.

        Returns:
            Dict with price information
        """
        return self.data_manager.get_latest_price() or {"error": "Could not fetch price"}

    def get_data_status(self) -> Dict:
        """
        Get status of available data.

        Returns:
            Dict with data info per timeframe
        """
        return self.data_manager.get_data_info()

    def export_signals(
        self,
        filepath: str,
        format: str = "json"
    ) -> bool:
        """
        Export current signals to file.

        Args:
            filepath: Output file path
            format: "json" or "csv"

        Returns:
            True if successful
        """
        signals = self.get_signals()

        try:
            if format == "json":
                with open(filepath, "w") as f:
                    json.dump(signals, f, indent=2, default=str)
            elif format == "csv":
                import pandas as pd
                # Flatten for CSV
                rows = []
                for tf, data in signals.get("timeframes", {}).items():
                    row = {"timeframe": tf, **data}
                    rows.append(row)
                pd.DataFrame(rows).to_csv(filepath, index=False)

            self.logger.info(f"Exported signals to {filepath}")
            return True

        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            return False


# CLI Interface
@click.group()
@click.option("--debug/--no-debug", default=False)
@click.pass_context
def cli(ctx, debug):
    """ZEC Technical Analysis System."""
    ctx.ensure_object(dict)
    ctx.obj["analyzer"] = ZECAnalyzer(debug=debug)


@cli.command()
@click.option("--force", "-f", is_flag=True, help="Force refresh")
@click.pass_context
def current(ctx, force):
    """Show current signals for all timeframes."""
    analyzer = ctx.obj["analyzer"]

    if force:
        analyzer.update_data(force=True)

    signals = analyzer.get_signals()

    # Display results
    click.echo("\n" + "=" * 70)
    click.echo("ZEC TRADING SIGNALS")
    click.echo("=" * 70)

    click.echo(f"\nTimestamp: {signals.get('timestamp', 'N/A')}")
    click.echo(f"Current Price: ${signals.get('current_price', 'N/A')}")

    click.echo("\n--- Timeframe Analysis ---")
    for tf, data in signals.get("timeframes", {}).items():
        click.echo(f"\n{tf}:")
        click.echo(f"  Bull Score: {data.get('bull_score', 'N/A')}")
        click.echo(f"  Bear Score: {data.get('bear_score', 'N/A')}")
        click.echo(f"  Regime: {data.get('regime', 'N/A')}")
        click.echo(f"  Confidence: {data.get('confidence', 'N/A')}")
        if data.get("active_signals"):
            click.echo(f"  Active Signals: {', '.join(data['active_signals'][:3])}")

    mtf = signals.get("multi_timeframe_confluence", {})
    click.echo("\n--- Multi-Timeframe Analysis ---")
    click.echo(f"  Alignment Score: {mtf.get('alignment_score', 'N/A')}")
    click.echo(f"  Dominant Bias: {mtf.get('dominant_bias', 'N/A')}")

    rec = signals.get("recommended_action", {})
    click.echo("\n--- Recommended Action ---")
    click.echo(f"  Bias: {rec.get('bias', 'N/A')}")
    click.echo(f"  Confidence: {rec.get('confidence', 'N/A')}")
    click.echo(f"  Reasoning: {rec.get('reasoning', 'N/A')}")

    click.echo("\n" + "=" * 70)


@cli.command()
@click.option("--timeframe", "-t", default="4h", help="Timeframe to backtest")
@click.option("--capital", "-c", default=10000, help="Initial capital")
@click.option("--walk-forward/--simple", default=True, help="Use walk-forward optimization")
@click.pass_context
def backtest(ctx, timeframe, capital, walk_forward):
    """Run strategy backtest."""
    analyzer = ctx.obj["analyzer"]

    click.echo(f"\nRunning {'walk-forward' if walk_forward else 'simple'} backtest on {timeframe}...")
    click.echo("This may take a few minutes...\n")

    result = analyzer.run_backtest(timeframe, capital, walk_forward)

    if "error" in result:
        click.echo(f"Error: {result['error']}", err=True)
        return

    if "report" in result:
        click.echo(result["report"])
    else:
        click.echo("--- Backtest Results ---")
        for key, value in result.get("metrics", {}).items():
            click.echo(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")


@cli.command()
@click.option("--timeframe", "-t", required=True, help="Specific timeframe")
@click.pass_context
def timeframe(ctx, timeframe):
    """Analyze a specific timeframe."""
    analyzer = ctx.obj["analyzer"]

    result = analyzer.get_timeframe_signal(timeframe)

    if "error" in result:
        click.echo(f"Error: {result['error']}", err=True)
        return

    click.echo(f"\n--- {timeframe} Analysis ---")
    click.echo(f"Bull Score: {result['bull_score']}")
    click.echo(f"Bear Score: {result['bear_score']}")
    click.echo(f"Regime: {result['regime']}")
    click.echo(f"Confidence: {result['confidence']}")
    click.echo(f"Trend Strength: {result.get('trend_strength', 'N/A')}")
    click.echo(f"Volatility: {result.get('volatility', 'N/A')}")

    levels = result.get("key_levels", {})
    click.echo(f"\nKey Levels:")
    click.echo(f"  Support: ${levels.get('support', 'N/A')}")
    click.echo(f"  Resistance: ${levels.get('resistance', 'N/A')}")

    if result.get("active_signals"):
        click.echo(f"\nActive Signals: {', '.join(result['active_signals'])}")


@cli.command()
@click.option("--format", "-f", type=click.Choice(["json", "csv"]), default="json")
@click.option("--output", "-o", type=click.Path(), required=True)
@click.pass_context
def export(ctx, format, output):
    """Export signals to file."""
    analyzer = ctx.obj["analyzer"]

    if analyzer.export_signals(output, format):
        click.echo(f"Exported to {output}")
    else:
        click.echo("Export failed", err=True)


@cli.command()
@click.pass_context
def price(ctx):
    """Get current ZEC price."""
    analyzer = ctx.obj["analyzer"]
    result = analyzer.get_price()

    if "error" in result:
        click.echo(f"Error: {result['error']}", err=True)
        return

    click.echo(f"\nCurrent ZEC Price: ${result.get('price') or result.get('last_price', 'N/A')}")
    if "change_24h" in result:
        click.echo(f"24h Change: {result['change_24h']:.2f}%")
    if "volume_24h" in result:
        click.echo(f"24h Volume: ${result['volume_24h']:,.0f}")


@cli.command()
@click.option("--force", "-f", is_flag=True)
@click.pass_context
def update(ctx, force):
    """Update price data."""
    analyzer = ctx.obj["analyzer"]

    click.echo("Updating data...")
    result = analyzer.update_data(force=force)

    for tf, count in result.items():
        click.echo(f"  {tf}: {count} records")


@cli.command()
@click.pass_context
def status(ctx):
    """Show data status."""
    analyzer = ctx.obj["analyzer"]
    info = analyzer.get_data_status()

    click.echo("\n--- Data Status ---")
    for tf, data in info.items():
        click.echo(f"\n{tf}:")
        if "error" in data:
            click.echo(f"  Error: {data['error']}")
        elif "status" in data:
            click.echo(f"  Status: {data['status']}")
        else:
            click.echo(f"  Records: {data.get('records', 'N/A')}")
            click.echo(f"  Start: {data.get('start_date', 'N/A')}")
            click.echo(f"  End: {data.get('end_date', 'N/A')}")


if __name__ == "__main__":
    cli()
