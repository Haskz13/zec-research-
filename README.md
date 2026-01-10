# ZEC Technical Analysis Research System

A doctoral-level technical analysis system for ZCASH (ZEC) price prediction.

## Overview

This system provides research-grade price prediction capabilities with:
- Multi-source data collection (CoinGecko, Binance, CCXT)
- 30+ technical indicators across 5 categories
- Multi-timeframe analysis (15m, 1h, 4h, 1d, 1w)
- Composite bull/bear scoring with regime detection
- Walk-forward backtesting to prevent overfitting
- Actionable trading signals with confidence levels

## Project Status

### Phase 1: Data Infrastructure ✓
- [x] Multi-source data collection (CoinGecko, Binance, CCXT)
- [x] Rate limiting and retry logic
- [x] Data quality checks (gaps, outliers, anomalies)
- [x] Parquet storage

### Phase 2: Indicators ✓
- [x] Momentum (RSI, Stochastic RSI, MACD, ROC, Williams %R, CCI)
- [x] Trend (EMA Ribbon, Ichimoku, ADX, Supertrend, VWAP)
- [x] Volatility (Bollinger Bands, ATR, Keltner, TTM Squeeze)
- [x] Volume (OBV, CMF, MFI, Volume Profile)
- [x] Market Structure (Swing Points, Support/Resistance, Fibonacci, FVG)

### Phase 3: Composite Signals ✓
- [x] Bull/Bear score aggregation (0-100 scale)
- [x] Market regime detection (trending, ranging, high volatility)
- [x] Multi-timeframe confluence analysis
- [x] Regime-specific signal weighting

### Phase 4: Backtesting ✓
- [x] Walk-forward optimization
- [x] Comprehensive metrics (Sharpe, Sortino, Max DD, etc.)
- [x] Realistic execution (slippage, fees)
- [x] Statistical validation

### Phase 5: Output System ✓
- [x] ZECAnalyzer main interface
- [x] CLI with all commands
- [x] JSON/CSV export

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

### Python API

```python
from zec_analyzer import ZECAnalyzer

# Initialize analyzer
analyzer = ZECAnalyzer()

# Update data from sources
analyzer.update_data()

# Get current signals
signals = analyzer.get_signals()
print(signals)

# Example output:
{
    "timestamp": "2025-01-10T14:30:00Z",
    "current_price": 45.67,
    "timeframes": {
        "4h": {
            "bull_score": 72,
            "bear_score": 34,
            "regime": "TRENDING_UP",
            "confidence": "MEDIUM",
            "key_levels": {"support": 44.20, "resistance": 48.80},
            "active_signals": ["macd_bullish_cross", "rsi_oversold_recovery"]
        },
        ...
    },
    "multi_timeframe_confluence": {
        "alignment_score": 68,
        "dominant_bias": "BULLISH",
        "conflicts": []
    },
    "recommended_action": {
        "bias": "LONG",
        "confidence": "MEDIUM",
        "reasoning": "3/5 timeframes bullish, volume confirming"
    }
}
```

### CLI Usage

```bash
# Current signals for all timeframes
python zec_analyzer.py current

# Force refresh data first
python zec_analyzer.py current --force

# Analyze specific timeframe
python zec_analyzer.py timeframe -t 4h

# Run walk-forward backtest
python zec_analyzer.py backtest --timeframe 4h

# Run simple backtest (faster, but may overfit)
python zec_analyzer.py backtest --timeframe 1d --simple

# Get current price
python zec_analyzer.py price

# Export signals to file
python zec_analyzer.py export -f json -o signals.json
python zec_analyzer.py export -f csv -o signals.csv

# Update data incrementally
python zec_analyzer.py update

# Show data status
python zec_analyzer.py status
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `current` | Show current signals for all timeframes |
| `timeframe -t TF` | Analyze specific timeframe |
| `backtest` | Run strategy backtest |
| `price` | Get current ZEC price |
| `update` | Update data incrementally |
| `status` | Show data status |
| `export` | Export signals to file |

### Backtest Options

```bash
# Walk-forward optimization (recommended)
python zec_analyzer.py backtest --timeframe 4h --walk-forward

# Simple backtest (faster but may overfit)
python zec_analyzer.py backtest --timeframe 4h --simple

# Custom capital
python zec_analyzer.py backtest -c 50000
```

## Signal Interpretation

### Bull/Bear Scores (0-100)

| Score Range | Interpretation |
|-------------|----------------|
| 80-100 | Very strong signal |
| 65-79 | Strong signal |
| 50-64 | Moderate signal |
| < 50 | Weak signal |

### Confidence Levels

| Level | Meaning |
|-------|---------|
| HIGH | Strong confluence across indicators and timeframes |
| MEDIUM | Moderate confluence, some conflicting signals |
| LOW | Weak confluence, unclear direction |

### Market Regimes

| Regime | Trading Approach |
|--------|------------------|
| TRENDING_UP | Follow bullish signals |
| TRENDING_DOWN | Follow bearish signals |
| RANGING_TIGHT | Mean reversion, range bounds |
| RANGING_WIDE | Range trading with wider stops |
| HIGH_VOLATILITY | Reduce position size, widen stops |

## Project Structure

```
zec-research/
├── src/
│   ├── data/
│   │   ├── coingecko_client.py    # CoinGecko API client
│   │   ├── binance_client.py      # Binance API client
│   │   ├── ccxt_client.py         # Multi-exchange fallback
│   │   ├── data_manager.py        # Data orchestration
│   │   └── quality_checks.py      # Data validation
│   ├── indicators/
│   │   ├── base.py                # Base indicator class
│   │   ├── momentum.py            # RSI, MACD, etc.
│   │   ├── trend.py               # EMA, Ichimoku, etc.
│   │   ├── volatility.py          # Bollinger, ATR, etc.
│   │   ├── volume.py              # OBV, MFI, etc.
│   │   └── market_structure.py    # S/R, Fibonacci, FVG
│   ├── signals/
│   │   ├── regime_detector.py     # Market regime classification
│   │   ├── composite_builder.py   # Bull/Bear score aggregation
│   │   └── signal_generator.py    # Multi-TF orchestration
│   ├── backtest/
│   │   ├── engine.py              # Backtest execution
│   │   ├── metrics.py             # Performance calculation
│   │   └── walk_forward.py        # Walk-forward optimization
│   └── utils/
│       ├── config.py              # Configuration
│       └── logger.py              # Logging
├── tests/                         # Test suite
├── data/                          # Data storage (gitignored)
├── output/                        # Reports and exports
├── zec_analyzer.py               # Main entry point
├── main.py                       # Alternative CLI
└── requirements.txt
```

## Technical Indicators

### Momentum
- RSI (14) with smoothed variant
- Stochastic RSI (14, 3, 3)
- MACD (12, 26, 9) with fast variant
- ROC (12)
- Williams %R (14)
- CCI (20)

### Trend
- EMA Ribbon (8, 21, 55, 89, 144)
- Ichimoku Cloud (9, 26, 52)
- ADX/DI (14)
- Supertrend (10, 3) with fast variant
- VWAP with std dev bands
- Linear Regression Channel

### Volatility
- Bollinger Bands (20, 2) with variants
- ATR (14)
- Keltner Channels (20, 10, 2)
- Historical Volatility
- TTM Squeeze

### Volume
- On-Balance Volume (OBV)
- Chaikin Money Flow (20)
- Money Flow Index (14)
- Volume Profile (approximation)
- Volume-Weighted Momentum

### Market Structure
- Swing High/Low detection
- Support/Resistance zones
- Fibonacci retracement levels
- Fair Value Gaps (FVG)
- BTC/ETH correlation

## Backtesting

### Walk-Forward Optimization

The system uses walk-forward analysis to prevent overfitting:

1. Data is split into rolling train/test windows (default: 180/60 days)
2. Parameters are optimized on training data only
3. Performance is measured on out-of-sample test data
4. Only out-of-sample results are reported

This ensures realistic performance estimates.

### Default Parameters

- Slippage: 0.1% (realistic for ZEC liquidity)
- Trading fees: 0.1%
- Position size: 100% of capital
- Walk-forward: 180-day train, 60-day test

### Performance Metrics

- Sharpe Ratio
- Sortino Ratio
- Calmar Ratio
- Maximum Drawdown
- Win Rate
- Profit Factor
- Total/Annualized Returns

## Data Sources

| Source | Use Case | Limitations |
|--------|----------|-------------|
| CoinGecko | Daily/weekly data, market cap | 10-30 calls/min, hourly granularity max |
| Binance | All timeframes, best granularity | May be regionally restricted |
| CCXT | Fallback for any exchange | Depends on exchange availability |

## Important Notes

1. **No Overfitting**: The walk-forward backtest reports ONLY out-of-sample performance. Be suspicious of any in-sample results.

2. **Realistic Expectations**: ZEC is a low-liquidity altcoin. A system that works 55-60% of the time with good risk/reward is excellent.

3. **Interpretability**: Every signal includes the underlying indicators that triggered it. This is not a black box.

4. **Graceful Degradation**: If Binance is blocked, the system automatically uses alternatives. If an indicator fails, it's skipped.

5. **Research Focus**: This is a research tool. Some indicators will fail testing - that's expected and documented.

## Environment Variables

```bash
DEBUG=true          # Enable debug logging
LOG_LEVEL=DEBUG     # Set log level
```

## Development

```bash
# Run tests
pytest tests/ -v

# Check syntax
python -m py_compile zec_analyzer.py

# Run with debug
python zec_analyzer.py --debug current
```

## License

MIT License
