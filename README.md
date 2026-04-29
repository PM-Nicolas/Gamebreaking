# Gamebreaking

**Quantitative Algorithmic Trading System with Cross-Fold RL Feedback**

Production-grade trading system using LightGBM ensemble models with walk-forward validation, regime detection, and a self-developed cross-fold reinforcement learning feedback mechanism for adaptive ticker selection without overfitting.

---

## Overview

Gamebreaking is an end-to-end algorithmic trading system that combines machine learning, regime detection, and adaptive feedback mechanisms to trade equities and cryptocurrencies. The system runs 24/7 on a dedicated server with live integration to Interactive Brokers paper trading.

The project demonstrates the full lifecycle of building a production trading system: from data pipeline construction through model training, backtesting, live deployment, and continuous improvement based on observed performance.

---

## Key Features

### Multi-Horizon Ensemble Model
- LightGBM classifiers across three time horizons (4-bar, 26-bar, 78-bar)
- 2-of-3 voting system for signal generation
- Per-fold threshold optimization with safety bounds

### Walk-Forward Validation
- 19 sequential folds across 2024-2026 data
- Strict temporal separation: 9 months train / 2 months validation / 1 month test
- No data leakage between folds

### Cross-Fold RL Feedback
- Self-developed mechanism that tracks per-ticker performance across folds
- Tickers with poor cumulative win-rate are blocked in subsequent folds
- Automatic re-enabling when performance recovers
- Solves the classic overfitting problem of static ticker exclusions

### Regime Detection
- Hidden Markov Model (HMM) classifies market regimes
- Position sizing adjusts based on detected regime
- Separate models for Bull, Bear, Sideways, and Crash conditions

### Risk Management
- Position-level stop-loss and max-hold limits
- Portfolio-level concurrent position limits
- Half-Kelly position sizing
- Automated drawdown-based deleveraging

### Live Integration
- Interactive Brokers API connection (TWS/IB Gateway)
- Real-time order execution and position tracking
- Paper trading on 16 assets (11 equities + 5 cryptocurrencies)
- Asset universe: AAPL, MSFT, NVDA, AMD, TSLA, AMZN, GOOGL, META, XOM, WMT, UNH, BTC, ETH, SOL, ADA, XRP

---

## Technical Stack

- **Language:** Python 3.11+
- **ML:** LightGBM, scikit-learn
- **Data:** pandas, numpy
- **Trading API:** ib_insync (Interactive Brokers)
- **Data Sources:** Polygon API, Yahoo Finance fallback
- **Statistical Modeling:** hmmlearn (HMM regime detection)
- **Deployment:** Linux VPS (Ubuntu), systemd service

---

## Project Structure
src/
├── intraday_signal_model.py    # Core LightGBM ensemble + walk-forward training
├── live_intraday_trader.py     # Live trading loop with IBKR integration
├── backtest_ml.py              # Feature engineering pipeline
├── regime_detector.py          # HMM-based market regime classification
├── rl_agent.py                 # Reinforcement learning agent
├── risk_ml.py                  # Risk management and position sizing
└── polygon_data.py             # Market data fetcher
---

## Key Engineering Lessons

This project provided several critical learning experiences in quantitative finance:

**Lookahead Bias Discovery:** The original model showed an in-sample Sharpe of 0.89, which was inflated by lookahead bias in the `ret_1d` and `vwap_dev` features. After identifying and fixing the bug (shifting daily features by one business day), realistic out-of-sample Sharpe was 0.018. This experience reinforced the critical importance of strict temporal validation.

**Static Ticker Exclusion vs Dynamic Feedback:** Initial attempts to handle losing tickers used static blacklists (EXCLUDED_TICKERS), which is overfitting on historical data. The cross-fold RL feedback mechanism solves this by allowing tickers to be dynamically blocked and re-enabled based on observed performance.

**Feature Engineering Limits:** Adding new features (breakout detection, order flow proxies) consistently worsened performance because the data per ticker per fold was insufficient (~0.56 trades/ticker/fold). The lesson: more sophisticated features require more data, not the opposite.

**Regime Shift in Production:** A reinforcement learning agent trained on 2023-2025 bull market data collapsed in early 2026 (Sharpe -2.956 OOS), demonstrating the critical risk of regime-shift in production trading systems.

---

## Performance Metrics (Final Production Version)

After extensive iterations and the lookahead bias fix:

- Sharpe Ratio: +0.477
- Win Rate: 52.9%
- Profit Factor: 1.106
- Trades per Month: 18.3
- Maximum Drawdown: 1.40%

These metrics represent realistic, lookahead-bias-free performance on walk-forward validation across 19 folds.

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set API keys
echo POLYGON_API_KEY=your_key_here > .env

# Run backtest
python src/intraday_signal_model.py --tickers AAPL MSFT NVDA --start 2024-01-01 --backtest

# Run live trading (requires IBKR TWS/Gateway)
python src/live_intraday_trader.py --port 7497 --mode paper
```

---

## Why This Project Matters

Gamebreaking was built as a self-directed learning project to develop quantitative analysis skills applicable to professional finance roles. The methodologies (walk-forward validation, regime detection, cross-fold feedback) translate directly to other domains - particularly real estate underwriting, where similar disciplines around data leakage, regime shifts, and adaptive modeling are essential.

The project demonstrates engineering maturity rare among self-taught practitioners: the ability to identify subtle bugs (lookahead bias), reject easy-but-wrong solutions (static exclusions), and rigorously document failures alongside successes.

---

## Author

**Nico Zinn**
Banking apprentice (Volksbank Kraichgau) building tools at the intersection of finance and technology.

GitHub: [@PM-Nicolas](https://github.com/PM-Nicolas)
Related project: [PropAnalyzer Reloaded](https://github.com/PM-Nicolas/PropAnalyzer)

---

## License

MIT