# 📈 ML Stock Market Analyzer

An end-to-end machine learning pipeline that analyzes stocks from four angles: **price forecasting with an LSTM**, **news sentiment scoring**, **technical-indicator regression**, and **portfolio optimization**. It ends with a summary report for each ticker and an optimal portfolio.

![Price and indicators](outputs/price_indicators.png)

## ✨ What it does

| Step | Module | Description |
|---|---|---|
| 1. Data | `src/data_loader.py` | Downloads 2 years of OHLCV data with `yfinance` (falls back to realistic synthetic data when offline) and computes technical indicators |
| 2. Forecast | `src/lstm_model.py` | An LSTM written **from scratch in NumPy** forecasts the next 30 days with a confidence band. Reports MAE, RMSE, R² and directional accuracy |
| 3. Sentiment | `src/sentiment.py` | Lexicon-based financial sentiment scoring aggregated across sources (News, Twitter/X, Reddit, Analysts) into a 0–100 score |
| 4. Technical model | `src/technical_model.py` | Gradient Boosting and Random Forest on indicators to predict returns and buy/sell signals, validated with time-series cross-validation |
| 5. Portfolio | `src/portfolio.py` | Markowitz mean-variance optimization with 5,000 Monte Carlo portfolios to find the max-Sharpe weights |

> **Note:** sentiment headlines are simulated for this academic project. `_fetch_headlines()` in `sentiment.py` can be swapped for NewsAPI, the Twitter API or PRAW to use live data.

## 📊 Results

| LSTM forecast | Technical regression |
|---|---|
| ![LSTM forecast](outputs/lstm_forecast.png) | ![Technical regression](outputs/technical_regression.png) |

| Sentiment | Portfolio optimization |
|---|---|
| ![Sentiment](outputs/sentiment_bar.png) | ![Portfolio](outputs/portfolio.png) |

![Cross-ticker correlation](outputs/cross_ticker_corr.png)

## 🛠️ Tech stack

Python · NumPy · Pandas · scikit-learn · yfinance · Matplotlib · Seaborn · Jupyter

## 📁 Project structure

```
ML-Stock-Market-Analyzer/
├── main.py              # End-to-end runner (command line)
├── src/                 # Pipeline modules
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
```

To see all the charts, open `notebooks/ML_Stock_Analyzer_Capstone.ipynb` in Jupyter.

## ⚠️ Disclaimer

This is an educational project and not financial advice.
