# 📈 ML Stock Market Analyzer

An end-to-end machine learning pipeline that analyzes stocks from four angles: **price forecasting with an LSTM built from scratch in NumPy**, **news sentiment scoring**, **technical-indicator models** and **portfolio optimization**. Every model is evaluated against a simple baseline, so the results show honestly how much (or how little) signal there is.

![Price and indicators](outputs/price_indicators.png)

## ✨ What it does

| Step | Module | Description |
|---|---|---|
| 1. Data | `src/data_loader.py` | Downloads 5 years of daily OHLCV data with `yfinance` and computes indicators: SMA, EMA, MACD, RSI (Wilder), Bollinger Bands, ATR, OBV and lagged returns. Falls back to synthetic data offline, with a loud warning |
| 2. Forecast | `src/lstm_model.py` | An LSTM written **from scratch in NumPy**: forward pass, **backpropagation through time** and the **Adam** optimizer, with gradient clipping and best-epoch selection. It predicts next-day log returns and forecasts 30 days ahead with a 95% band |
| 3. Sentiment | `src/sentiment.py` | Lexicon-based financial sentiment with intensifiers and negation handling, scored per source (News, Twitter/X, Reddit, Analysts) and combined into a 0–100 score |
| 4. Technical models | `src/technical_model.py` | Gradient Boosting (next-day return) and Random Forest (up/down direction) on scale-free indicators, validated with walk-forward cross-validation |
| 5. Portfolio | `src/portfolio.py` | Markowitz mean-variance analysis with 5,000 Monte Carlo long-only portfolios to find the max-Sharpe weights, plus the max drawdown of that portfolio |

> **Note:** sentiment uses **simulated** headlines by default (results are flagged `simulated=True`). Pass real headlines with `SentimentAnalyzer().analyze(ticker, headlines_by_source={...})`, for example from NewsAPI, the Twitter API or PRAW.

## 🧠 Key design decisions

- **Returns, not prices.** Prices trend (non-stationary), so the LSTM learns next-day log returns and the tree models use scale-free features (price/SMA ratios, ATR %, OBV trend).
- **No look-ahead.** Every feature on day *t* uses data up to day *t* only; the target is day *t+1*. A unit test checks this.
- **No leakage in scaling.** The LSTM's scaler is fitted on the training period only.
- **Time-ordered validation.** An 80/20 time split for the LSTM, and `TimeSeriesSplit` (always train on the past, test on the future) for the tree models.
- **Baselines everywhere.** The LSTM is compared with "tomorrow = today", the regressor with "predict 0% return", and the classifier with "always predict the majority class".

## 📊 Results (5 years of data to 30 Nov 2026, held-out periods)

| Model | Metric | Model | Baseline |
|---|---|---|---|
| LSTM, AAPL (last 251 days) | Price MAE | $3.37 | $3.39 (tomorrow = today) |
| | Directional accuracy | 48.2% | 51.8% (always up) |
| Gradient Boosting, AAPL (walk-forward CV) | Return MAE | 1.23% | 1.13% (predict 0%) |
| Random Forest, AAPL (walk-forward CV) | Direction accuracy | 50.2% | 54.1% (majority class) |
| Max-Sharpe portfolio (5 stocks) | Sharpe / max drawdown | 0.92 / −27.6% | – |

**What this shows:** daily stock prices behave close to a random walk, so neither the LSTM nor the tree models beat the simple baselines in a meaningful way. That is the expected result for daily data (the efficient market hypothesis). The LSTM's training curves also show overfitting after about epoch 5, which is why the best-validation epoch is kept.

| LSTM training curves and forecast | Held-out predictions (technical model) |
|---|---|
| ![LSTM forecast](outputs/lstm_forecast.png) | ![Technical regression](outputs/technical_regression.png) |

| Sentiment (simulated headlines) | Portfolio optimization |
|---|---|
| ![Sentiment](outputs/sentiment_bar.png) | ![Portfolio](outputs/portfolio.png) |

![Cross-ticker correlation](outputs/cross_ticker_corr.png)

## 🛠️ Tech stack

Python · NumPy · Pandas · scikit-learn · yfinance · Matplotlib · Seaborn · pytest · Jupyter

## 📁 Project structure

```
ML-Stock-Market-Analyzer/
├── main.py              # End-to-end runner (command line)
├── src/                 # Pipeline modules
├── tests/               # Offline unit tests (incl. LSTM gradient check)
├── notebooks/           # Full analysis notebook with charts
├── outputs/             # Generated charts
├── docs/                # Project presentation
└── requirements.txt
```

## 🚀 How to run

```bash
git clone https://github.com/prathimaannareddy/ML-Stock-Market-Analyzer.git
cd ML-Stock-Market-Analyzer
pip install -r requirements.txt

python main.py                       # default: AAPL MSFT GOOGL TSLA AMZN + portfolio
python main.py --tickers AAPL NVDA   # custom tickers
python main.py --ticker TSLA         # single-ticker deep dive

python -m pytest -q                  # run the tests (no internet needed)
```

To see all the charts, open `notebooks/ML_Stock_Analyzer_Capstone.ipynb` in Jupyter.

## 🔭 Possible next steps

- Real sentiment data (NewsAPI, PRAW) and a finance-tuned model such as FinBERT
- An exact optimizer (`scipy.optimize`) and covariance shrinkage for the portfolio
- A backtest of the signals with transaction costs
- More predictive inputs than past prices alone (earnings, macro data)

## ⚠️ Disclaimer

This is an educational project and not financial advice.
