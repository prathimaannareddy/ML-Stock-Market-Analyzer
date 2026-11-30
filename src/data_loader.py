"""
data_loader.py
--------------
Downloads OHLCV data and computes technical indicators.
"""

import warnings

import numpy as np
import pandas as pd


def generate_synthetic_data(ticker: str, n_days: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data (geometric random walk) for offline use."""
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
    df.attrs["source"] = "synthetic"
    return df


def fetch_data(ticker: str, period: str = "2y", allow_synthetic: bool = True) -> pd.DataFrame:
    """Fetch daily OHLCV via yfinance.

    If the download fails and allow_synthetic is True, fall back to synthetic
    data **and warn loudly**, so results are never silently based on fake data.
    The data origin is stored in df.attrs["source"] ("yfinance" or "synthetic").
    """
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError("empty response")
        # Newer yfinance versions return MultiIndex columns (field, ticker)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        df.attrs["source"] = "yfinance"
        return df
    except Exception as exc:
        if not allow_synthetic:
            raise
        warnings.warn(
            f"Could not download {ticker} ({exc}). USING SYNTHETIC DATA: "
            "results are for demonstration only.",
            RuntimeWarning, stacklevel=2,
        )
        return generate_synthetic_data(ticker)


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA, EMA, RSI, MACD, Bollinger Bands, OBV, ATR, lag features and targets.

    Every feature on row t only uses data up to and including day t.
    The targets describe day t+1, so there is no look-ahead in the features.
    """
    source = df.attrs.get("source", "unknown")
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

    # Scale-free versions: how far the price is from its average (in %).
    # Tree models cannot extrapolate raw price levels, ratios generalise better.
    df["SMA20_Ratio"] = close / df["SMA_20"] - 1
    df["SMA50_Ratio"] = close / df["SMA_50"] - 1

    # MACD
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

    # RSI with Wilder's smoothing (exponential average with alpha = 1/14)
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = (100 - (100 / (1 + rs))).fillna(100)   # no losses at all -> RSI 100

    # Bollinger Bands
    df["BB_Mid"]   = close.rolling(20).mean()
    bb_std         = close.rolling(20).std()
    df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
    df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]

    # OBV (vectorised): add volume on up days, subtract it on down days
    direction = np.sign(close.diff()).fillna(0)
    df["OBV"] = (direction * df["Volume"]).cumsum()
    # OBV trend: OBV relative to its 20-day average, scaled by average volume
    df["OBV_Trend"] = (df["OBV"] - df["OBV"].rolling(20).mean()) / df["Volume"].rolling(20).mean()

    # ATR (Average True Range)
    hl  = high - low
    hpc = (high - close.shift()).abs()
    lpc = (low  - close.shift()).abs()
    df["ATR"] = pd.concat([hl, hpc, lpc], axis=1).max(axis=1).rolling(14).mean()
    df["ATR_Pct"] = df["ATR"] / close

    # Lag features (past information only)
    for lag in [1, 2, 3, 5, 10]:
        df[f"Close_lag{lag}"]  = close.shift(lag)
        df[f"Return_lag{lag}"] = close.pct_change(lag).shift(1)

    # Targets: next-day return and direction (1 = up, 0 = down).
    # The most recent day has no "next day" yet, so its targets stay NaN. That row
    # is kept, because it is the one we want a prediction for; the models drop it
    # when training.
    df["Target_Return"] = close.pct_change().shift(-1)
    df["Target"]        = np.where(df["Target_Return"].isna(), np.nan,
                                   (df["Target_Return"] > 0).astype(float))

    feature_cols = [c for c in df.columns if c not in ("Target_Return", "Target")]
    df = df.dropna(subset=feature_cols)
    df.attrs["source"] = source
    return df


def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a known next-day target (everything except the latest day)."""
    return df.dropna(subset=["Target_Return", "Target"])
