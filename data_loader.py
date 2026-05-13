"""
data_loader.py
--------------
Downloads OHLCV data and computes technical indicators.
"""

import numpy as np
import pandas as pd


def generate_synthetic_data(ticker: str, n_days: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic OHLCV data when live download is unavailable."""
    rng = np.random.default_rng(seed + sum(ord(c) for c in ticker))

    base_prices = {"AAPL": 155.0, "MSFT": 380.0, "GOOGL": 150.0,
                   "TSLA": 210.0, "AMZN": 178.0, "NVDA": 500.0}
    start_price = base_prices.get(ticker, 100.0)

    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    returns = rng.normal(0.0004, 0.018, n_days)
    prices = start_price * np.cumprod(1 + returns)

    high  = prices * (1 + rng.uniform(0.003, 0.015, n_days))
    low   = prices * (1 - rng.uniform(0.003, 0.015, n_days))
    open_ = prices * (1 + rng.normal(0, 0.006, n_days))
    vol   = rng.integers(20_000_000, 80_000_000, n_days)

    df = pd.DataFrame({"Open": open_, "High": high, "Low": low,
                       "Close": prices, "Volume": vol}, index=dates)
    df.index.name = "Date"
    return df


def fetch_data(ticker: str, period: str = "2y") -> pd.DataFrame:
    """Fetch via yfinance; fall back to synthetic data on failure."""
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError("Empty response")
        # yfinance sometimes returns MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df
    except Exception:
        return generate_synthetic_data(ticker)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA, EMA, RSI, MACD, Bollinger Bands, OBV, ATR to dataframe."""
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    # Moving averages
    df["SMA_20"]  = close.rolling(20).mean()
    df["SMA_50"]  = close.rolling(50).mean()
    df["SMA_200"] = close.rolling(200).mean()
    df["EMA_12"]  = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"]  = close.ewm(span=26, adjust=False).mean()

    # MACD
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # RSI
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df["BB_Mid"]   = close.rolling(20).mean()
    bb_std         = close.rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    # OBV
    obv = [0]
    for i in range(1, len(df)):
        if close.iloc[i] > close.iloc[i - 1]:
            obv.append(obv[-1] + df["Volume"].iloc[i])
        elif close.iloc[i] < close.iloc[i - 1]:
            obv.append(obv[-1] - df["Volume"].iloc[i])
        else:
            obv.append(obv[-1])
    df["OBV"] = obv

    # ATR (Average True Range)
    hl  = high - low
    hpc = (high - close.shift()).abs()
    lpc = (low  - close.shift()).abs()
    df["ATR"] = pd.concat([hl, hpc, lpc], axis=1).max(axis=1).rolling(14).mean()

    # Lag features
    for lag in [1, 2, 3, 5, 10]:
        df[f"Close_lag{lag}"]  = close.shift(lag)
        df[f"Return_lag{lag}"] = close.pct_change(lag).shift(1)

    # Target: next-day return direction (1=up, 0=down)
    df["Target"]       = (close.shift(-1) > close).astype(int)
    df["Target_Return"] = close.pct_change().shift(-1)

    return df.dropna()
