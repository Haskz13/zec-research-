# ZEC Technical Analysis Research System

A doctoral-level technical analysis system for ZCASH (ZEC) price prediction.

## Overview

This system provides research-grade price prediction capabilities with:
- Multi-source data collection (CoinGecko, Binance, CCXT)
- Rigorous data quality validation
- Multi-timeframe analysis (15m, 1h, 4h, 1d, 1w)
- Walk-forward backtesting to prevent overfitting
- Separate bull/bear signal composites

## Project Status

### Phase 1: Data Infrastructure ✓
- [x] Multi-source data collection
- [x] Rate limiting and retry logic
- [x] Data quality checks
- [x] Parquet storage
- [x] CLI interface

### Phase 2: Indicators (Pending)
- [ ] Momentum indicators (RSI, MACD, etc.)
- [ ] Trend indicators (EMA, Ichimoku, etc.)
- [ ] Volatility indicators (Bollinger, ATR, etc.)
- [ ] Volume indicators (OBV, MFI, etc.)
- [ ] Market structure detection

### Phase 3: Composite Signals (Pending)
- [ ] Bull/Bear score aggregation
- [ ] Regime detection
- [ ] Multi-timeframe confluence

### Phase 4: Backtesting (Pending)
- [ ] Walk-forward optimization
- [ ] Performance metrics
- [ ] Statistical validation

### Phase 5: Output System (Pending)
- [ ] Signal generator
- [ ] CLI enhancements
- [ ] Export functionality

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd zec-research

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Test the data pipeline
python main.py test-pipeline

# Fetch all timeframe data
python main.py fetch

# Check data status
python main.py status

# Get current ZEC price
python main.py price

# Run data quality checks
python main.py quality --timeframe 1d
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `fetch` | Fetch ZEC price data from sources |
| `status` | Show status of available data |
| `quality` | Run data quality checks |
| `price` | Get current ZEC price |
| `update` | Update data incrementally |
| `export` | Export data to file |
| `test-pipeline` | Test the data pipeline |

### Options

```bash
# Fetch specific timeframe
python main.py fetch --timeframe 4h

# Force refresh (bypass cache)
python main.py fetch --force

# Enable debug logging
python main.py --debug fetch

# Export to CSV
python main.py export --format csv --output ./exports/
```

## Project Structure

```
zec_research/
├── src/
│   ├── data/                 # Data collection and storage
│   │   ├── coingecko_client.py
│   │   ├── binance_client.py
│   │   ├── ccxt_client.py
│   │   ├── data_manager.py
│   │   └── quality_checks.py
│   ├── indicators/           # Technical indicators (Phase 2)
│   ├── signals/              # Signal generation (Phase 3)
│   ├── backtest/             # Backtesting engine (Phase 4)
│   └── utils/
│       ├── config.py
│       └── logger.py
├── tests/                    # Test suite
├── notebooks/                # Analysis notebooks
├── data/                     # Data storage
│   ├── raw/
│   ├── processed/
│   └── features/
├── output/                   # Reports and exports
├── main.py                   # CLI entry point
├── requirements.txt
└── README.md
```

## Data Sources

The system uses multiple data sources with automatic fallback:

1. **CoinGecko** (Primary)
   - Free tier: 10-30 calls/min
   - Good for daily/weekly data
   - Market cap and volume metrics

2. **Binance** (Secondary)
   - Best granularity for lower timeframes
   - May be regionally restricted
   - Auto-detected and gracefully skipped if unavailable

3. **CCXT** (Fallback)
   - Multi-exchange support (Kraken, Coinbase, KuCoin, Gate)
   - Used when primary sources fail

## Data Quality

All data undergoes quality validation:
- Gap detection and handling
- Outlier detection (IQR method)
- OHLC consistency checks
- Volume anomaly flagging
- Automatic fixes where possible

## Configuration

Environment variables (optional):
```bash
DEBUG=true          # Enable debug logging
LOG_LEVEL=DEBUG     # Set log level
```

Configuration can be modified in `src/utils/config.py`.

## Development

```bash
# Run tests
pytest tests/

# Run with debug output
python main.py --debug fetch
```

## Notes

- ZEC is a low-liquidity altcoin; expect gaps in data
- Binance may not be accessible in all regions
- 15-minute data requires Binance or CCXT (not available from CoinGecko free tier)
- Data is stored in Parquet format for efficient access

## License

MIT License
