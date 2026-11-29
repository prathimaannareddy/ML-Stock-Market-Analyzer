"""
technical_model.py
------------------
Gradient-boosted regression (scikit-learn GradientBoostingRegressor) to predict
next-day returns from technical indicators.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score


FEATURE_COLS = [
    "RSI", "MACD", "MACD_Signal", "MACD_Hist",
    "BB_Width", "ATR",
    "SMA_20", "SMA_50",
    "Return_lag1", "Return_lag2", "Return_lag3",
    "Return_lag5", "Return_lag10",
    "OBV",
]

# Features used for classification (direction)
CLASS_FEATURES = [
    "RSI", "MACD_Hist", "BB_Width", "ATR",
    "Return_lag1", "Return_lag2", "Return_lag5",
]


class TechnicalRegressionModel:
    """Predict next-day % return from technical indicators."""

    def __init__(self):
        self.reg    = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, subsample=0.8, random_state=42
        )
        self.clf    = RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        )
        self.scaler = StandardScaler()
        self._fitted = False
        self.feature_importances_ = None

    def _prep(self, df: pd.DataFrame, features: list[str]):
        available = [f for f in features if f in df.columns]
        X = df[available].copy().replace([np.inf, -np.inf], np.nan).fillna(0)
        return X, available

    def fit(self, df: pd.DataFrame):
        X, feats = self._prep(df, FEATURE_COLS)
        y_reg    = df["Target_Return"].values
        y_cls    = df["Target"].values

        Xs = self.scaler.fit_transform(X)
        self.reg.fit(Xs, y_reg)
        self.clf.fit(Xs[:, :len(CLASS_FEATURES)], y_cls)

        self.feature_importances_ = dict(
            zip(feats, self.reg.feature_importances_)
        )
        self._feature_cols = feats
        self._fitted = True

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        X, _ = self._prep(df, self._feature_cols)
        Xs   = self.scaler.transform(X)
        pred_ret = self.reg.predict(Xs)
        pred_dir = self.clf.predict(Xs[:, :len(CLASS_FEATURES)])
        return pd.DataFrame(
            {"Predicted_Return": pred_ret, "Predicted_Direction": pred_dir},
            index=df.index
        )

    def cv_scores(self, df: pd.DataFrame) -> dict:
        """5-fold time-series cross-validation metrics."""
        X, feats = self._prep(df, FEATURE_COLS)
        y = df["Target_Return"].values
        tscv = TimeSeriesSplit(n_splits=5)
        maes, rmses = [], []
        for tr, te in tscv.split(X):
            Xtrain, Xtest = X.iloc[tr], X.iloc[te]
            ytrain, ytest = y[tr], y[te]
            Xtr_s = self.scaler.fit_transform(Xtrain)
            Xte_s = self.scaler.transform(Xtest)
            m = GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.05,
                max_depth=3, random_state=42
            )
            m.fit(Xtr_s, ytrain)
            ypred = m.predict(Xte_s)
            maes.append(mean_absolute_error(ytest, ypred))
            rmses.append(np.sqrt(mean_squared_error(ytest, ypred)))
        return {
            "CV_MAE_mean":  round(float(np.mean(maes)), 6),
            "CV_MAE_std":   round(float(np.std(maes)), 6),
            "CV_RMSE_mean": round(float(np.mean(rmses)), 6),
            "CV_RMSE_std":  round(float(np.std(rmses)), 6),
        }

    def signal_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate human-readable buy/sell signals for the latest row."""
        row = df.iloc[-1]
        records = []
        indicators = {
            "RSI (14)":      (row.get("RSI", 50), "rsi"),
            "MACD":          (row.get("MACD", 0), "macd"),
            "SMA 50":        (row.get("SMA_50", 0), "sma50"),
            "SMA 200":       (row.get("SMA_200", 0), "sma200"),
            "BB Width":      (row.get("BB_Width", 0.05), "bb"),
            "OBV Trend":     (row.get("OBV", 0), "obv"),
        }
        close = row["Close"]
        for name, (val, kind) in indicators.items():
            if kind == "rsi":
                sig = "Sell" if val > 70 else ("Buy" if val < 30 else "Hold")
            elif kind == "macd":
                sig = "Buy" if val > 0 else "Sell"
            elif kind in ("sma50", "sma200"):
                sig = "Buy" if close > val else "Sell"
            elif kind == "bb":
                sig = "Buy" if val < 0.05 else ("Sell" if val > 0.12 else "Hold")
            else:
                sig = "Buy"
            records.append({"Indicator": name, "Value": round(val, 2), "Signal": sig})
        return pd.DataFrame(records)
