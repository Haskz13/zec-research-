#!/usr/bin/env python3
"""
ZEC Technical Analysis Research System - Main Entry Point

This is the primary CLI for the ZEC analysis system.
Run with --help for available commands.
"""

import sys
import json
import click
from datetime import datetime
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.data import DataManager, DataQualityChecker
from src.utils import setup_logger, get_logger, Config


@click.group()
@click.option("--debug/--no-debug", default=False, help="Enable debug logging")
@click.pass_context
def cli(ctx, debug):
    """ZEC Technical Analysis Research System.

    A doctoral-level technical analysis system for ZCASH (ZEC).
    """
    # Setup logging
    log_level = "DEBUG" if debug else "INFO"
    setup_logger(level=log_level)

    # Store config in context
    ctx.ensure_object(dict)
    ctx.obj["config"] = Config.load()
    ctx.obj["logger"] = get_logger("cli")


@cli.command()
@click.option("--timeframe", "-t", default=None, help="Specific timeframe to fetch (15m, 1h, 4h, 1d, 1w)")
@click.option("--force", "-f", is_flag=True, help="Force refresh, bypassing cache")
@click.pass_context
def fetch(ctx, timeframe, force):
    """Fetch ZEC price data from available sources.

    Downloads OHLCV data and stores it locally in Parquet format.
    Tries multiple sources (CoinGecko, Binance, CCXT) with fallback.
    """
    logger = ctx.obj["logger"]
    logger.info("Starting data fetch...")

    dm = DataManager()

    if timeframe:
        # Fetch specific timeframe
        logger.info(f"Fetching {timeframe} data...")
        df = dm.fetch_timeframe_data(timeframe, force_refresh=force)

        if df is not None:
            click.echo(f"Successfully fetched {len(df)} records for {timeframe}")
            click.echo(f"Date range: {df.index.min()} to {df.index.max()}")
        else:
            click.echo(f"Failed to fetch data for {timeframe}", err=True)
            sys.exit(1)
    else:
        # Fetch all timeframes
        results = dm.fetch_all_timeframes(force_refresh=force)

        click.echo("\nFetch Results:")
        click.echo("-" * 40)
        for tf, df in results.items():
            click.echo(f"{tf}: {len(df)} records")

        if not results:
            click.echo("Failed to fetch any data", err=True)
            sys.exit(1)


@cli.command()
@click.pass_context
def status(ctx):
    """Show status of available data.

    Displays information about cached data for each timeframe.
    """
    dm = DataManager()
    info = dm.get_data_info()

    click.echo("\nData Status:")
    click.echo("=" * 60)

    for tf, data in info.items():
        click.echo(f"\n{tf}:")
        if "error" in data:
            click.echo(f"  Error: {data['error']}")
        elif "status" in data:
            click.echo(f"  Status: {data['status']}")
        else:
            click.echo(f"  Records: {data['records']}")
            click.echo(f"  Start: {data['start_date']}")
            click.echo(f"  End: {data['end_date']}")
            click.echo(f"  Size: {data['file_size_mb']:.2f} MB")


@cli.command()
@click.option("--timeframe", "-t", default="1d", help="Timeframe to check")
@click.pass_context
def quality(ctx, timeframe):
    """Run data quality checks.

    Validates the data for gaps, outliers, and anomalies.
    """
    logger = ctx.obj["logger"]

    dm = DataManager()
    df = dm.get_data(timeframe)

    if df is None:
        click.echo(f"No data available for {timeframe}. Run 'fetch' first.", err=True)
        sys.exit(1)

    checker = DataQualityChecker()
    report = checker.generate_report(df, timeframe)

    click.echo(report)


@cli.command()
@click.pass_context
def price(ctx):
    """Get current ZEC price.

    Fetches the latest price from available sources.
    """
    dm = DataManager()
    price_info = dm.get_latest_price()

    if price_info:
        click.echo("\nCurrent ZEC Price:")
        click.echo("-" * 40)
        click.echo(f"Source: {price_info.get('source', 'unknown')}")

        if "last_price" in price_info:
            click.echo(f"Price: ${price_info['last_price']:.4f}")
        elif "price" in price_info:
            click.echo(f"Price: ${price_info['price']:.4f}")

        if "price_change_percent" in price_info:
            change = price_info["price_change_percent"]
            click.echo(f"24h Change: {change:+.2f}%")
        elif "change_24h" in price_info:
            change = price_info["change_24h"]
            click.echo(f"24h Change: {change:+.2f}%")

        if "volume" in price_info:
            click.echo(f"Volume: {price_info['volume']:,.0f}")
        elif "volume_24h" in price_info:
            click.echo(f"24h Volume: ${price_info['volume_24h']:,.0f}")

        click.echo(f"Updated: {price_info.get('fetched_at', 'unknown')}")
    else:
        click.echo("Failed to fetch price data", err=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def update(ctx):
    """Update data incrementally.

    Fetches only new data since last update.
    """
    logger = ctx.obj["logger"]
    logger.info("Updating data...")

    dm = DataManager()
    updates = dm.update_data()

    click.echo("\nUpdate Results:")
    click.echo("-" * 40)
    for tf, count in updates.items():
        click.echo(f"{tf}: {count} new records")


@cli.command()
@click.option("--output", "-o", type=click.Path(), help="Output file path")
@click.option("--format", "-f", "fmt", type=click.Choice(["json", "csv"]), default="json")
@click.pass_context
def export(ctx, output, fmt):
    """Export data to file.

    Export processed data to JSON or CSV format.
    """
    dm = DataManager()
    all_data = dm.fetch_all_timeframes()

    if fmt == "json":
        export_data = {}
        for tf, df in all_data.items():
            export_data[tf] = {
                "records": len(df),
                "start": df.index.min().isoformat(),
                "end": df.index.max().isoformat(),
                "data": df.reset_index().to_dict(orient="records")[-100:]  # Last 100
            }

        if output:
            with open(output, "w") as f:
                json.dump(export_data, f, indent=2, default=str)
            click.echo(f"Exported to {output}")
        else:
            click.echo(json.dumps(export_data, indent=2, default=str))

    elif fmt == "csv":
        if not output:
            click.echo("CSV export requires --output path", err=True)
            sys.exit(1)

        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)

        for tf, df in all_data.items():
            filepath = output_path / f"zec_{tf}.csv"
            df.to_csv(filepath)
            click.echo(f"Exported {tf} to {filepath}")


@cli.command()
@click.pass_context
def test_pipeline(ctx):
    """Test the data pipeline.

    Performs a basic test of all data sources and validation.
    """
    logger = ctx.obj["logger"]
    click.echo("\nTesting Data Pipeline...")
    click.echo("=" * 60)

    # Test 1: CoinGecko
    click.echo("\n[1/4] Testing CoinGecko...")
    from src.data import CoinGeckoClient
    cg = CoinGeckoClient()

    price = cg.get_current_price()
    if price:
        click.echo(f"  OK: Got ZEC price ${price['price']:.4f}")
    else:
        click.echo("  FAIL: Could not get price from CoinGecko")

    # Test 2: Binance
    click.echo("\n[2/4] Testing Binance...")
    from src.data import BinanceClient
    bn = BinanceClient()

    if bn.is_accessible():
        ticker = bn.get_24h_ticker()
        if ticker:
            click.echo(f"  OK: Binance accessible, ZEC at ${ticker['last_price']:.4f}")
        else:
            click.echo("  WARN: Binance accessible but no ticker")
    else:
        click.echo("  SKIP: Binance not accessible (may be regionally restricted)")

    # Test 3: CCXT
    click.echo("\n[3/4] Testing CCXT fallback...")
    from src.data import CCXTClient
    ccxt_client = CCXTClient()

    if ccxt_client.available:
        ticker = ccxt_client.get_ticker()
        if ticker:
            click.echo(f"  OK: Got price from {ticker['exchange']}: ${ticker['last']:.4f}")
        else:
            click.echo("  WARN: CCXT available but no ticker from any exchange")
    else:
        click.echo("  SKIP: CCXT library not installed")

    # Test 4: Data Manager integration
    click.echo("\n[4/4] Testing DataManager integration...")
    dm = DataManager()

    # Try to fetch 1d data (most reliable)
    df = dm.fetch_timeframe_data("1d")
    if df is not None and len(df) > 0:
        click.echo(f"  OK: Fetched {len(df)} daily records")
        click.echo(f"      Date range: {df.index.min().date()} to {df.index.max().date()}")

        # Quality check
        checker = DataQualityChecker()
        result = checker.validate(df, "1d")
        if result.is_valid:
            click.echo("  OK: Data quality checks passed")
        else:
            click.echo(f"  WARN: Quality issues: {result.issues}")
    else:
        click.echo("  FAIL: Could not fetch daily data")

    click.echo("\n" + "=" * 60)
    click.echo("Pipeline test complete.")


if __name__ == "__main__":
    cli()
