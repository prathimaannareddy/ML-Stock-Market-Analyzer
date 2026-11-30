"""Offline tests for the pipeline (synthetic data only, no internet needed).

Run with:  python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import generate_synthetic_data, add_technical_indicators, fetch_data, training_rows
from lstm_model import NumpyLSTM, LSTMForecaster
from sentiment import SentimentAnalyzer, lexicon_score
from technical_model import TechnicalRegressionModel
from portfolio import PortfolioOptimizer


@pytest.fixture(scope="module")
def df():
    return add_technical_indicators(generate_synthetic_data("AAPL"))


# ── LSTM ──────────────────────────────────────────────────────────────────────
def test_lstm_gradients_match_numerical_gradients():
    """Backprop gradients must equal finite-difference gradients (gradient check)."""
    rng = np.random.default_rng(0)
    net = NumpyLSTM(input_size=1, hidden_size=4, seed=1)
    X = rng.normal(size=(3, 5, 1))
    y = rng.normal(size=3)

    def loss():
        pred, _ = net.forward(X)
        return np.mean((pred - y) ** 2)

    pred, cache = net.forward(X)
    grads = net.backward(2 * (pred - y) / len(y), cache)

    eps = 1e-6
    for name, param in net.params.items():
        flat = param.ravel()
        for idx in rng.choice(flat.size, size=min(10, flat.size), replace=False):
            old = flat[idx]
            flat[idx] = old + eps
            up = loss()
            flat[idx] = old - eps
            down = loss()
            flat[idx] = old
            numeric = (up - down) / (2 * eps)
            assert np.isclose(grads[name].ravel()[idx], numeric, rtol=1e-4, atol=1e-7), name


def test_lstm_training_reduces_loss():
    prices = generate_synthetic_data("MSFT")["Close"].values
    model = LSTMForecaster(seq_len=20, hidden=8, epochs=5).fit(prices)
    assert model._train_losses[-1] < model._train_losses[0]


def test_lstm_forecast_and_metrics():
    prices = generate_synthetic_data("MSFT")["Close"].values
    model = LSTMForecaster(seq_len=20, hidden=8, epochs=3).fit(prices)
    fc, up, lo = model.predict_sequence(n_steps=10)
    assert fc.shape == (10,) and np.all(lo < fc) and np.all(fc < up)
    m = model.eval_metrics()
    for key in ("MAE", "RMSE", "R2", "Directional_Accuracy", "Naive_MAE"):
        assert np.isfinite(m[key])
    assert 0 <= m["Directional_Accuracy"] <= 1


# ── Data and indicators ──────────────────────────────────────────────────────
def test_indicators_have_no_look_ahead():
    """Changing tomorrow's price must not change today's features."""
    raw = generate_synthetic_data("AAPL")
    a = add_technical_indicators(raw)
    raw2 = raw.copy()
    raw2.iloc[-1, raw2.columns.get_loc("Close")] *= 1.5
    b = add_technical_indicators(raw2)
    day = a.index[-2]
    features = [c for c in a.columns if c not in ("Target", "Target_Return", "Close",
                                                  "High", "Low", "Open", "Volume")]
    pd.testing.assert_series_equal(a.loc[day, features], b.loc[day, features])


def test_latest_day_kept_without_target(df):
    assert pd.isna(df["Target_Return"].iloc[-1])
    assert training_rows(df)["Target_Return"].notna().all()


def test_rsi_in_range(df):
    assert df["RSI"].between(0, 100).all()


def test_fetch_falls_back_with_warning(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "yfinance":
            raise ImportError("offline")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.warns(RuntimeWarning, match="SYNTHETIC"):
        out = fetch_data("AAPL")
    assert out.attrs["source"] == "synthetic"


# ── Technical model ──────────────────────────────────────────────────────────
def test_cv_does_not_change_fitted_model(df):
    model = TechnicalRegressionModel().fit(df)
    before = model.predict(df)
    model.cv_scores(df)
    after = model.predict(df)
    pd.testing.assert_frame_equal(before, after)


def test_signal_table_includes_ml_rows(df):
    model = TechnicalRegressionModel().fit(df)
    table = model.signal_table(df)
    assert {"ML: predicted return", "ML: probability up"} <= set(table["Indicator"])
    assert set(table["Signal"]) <= {"Buy", "Sell", "Hold"}


# ── Sentiment ────────────────────────────────────────────────────────────────
def test_lexicon_handles_negation():
    assert lexicon_score("Revenue growth was strong") == 1.0
    assert lexicon_score("Revenue growth was not strong") < 1.0
    assert lexicon_score("CEO to speak at conference") == 0.5


def test_sentiment_uses_real_headlines_when_given():
    sa = SentimentAnalyzer()
    res = sa.analyze("XYZ", headlines_by_source={
        "News headlines": ["XYZ beats estimates, strong growth"],
        "Reddit": ["XYZ crash, big losses"],
    })
    assert not res.simulated
    assert res.sources["News headlines"] > res.sources["Reddit"]
    assert 0 <= res.composite <= 1


def test_simulated_sentiment_is_flagged():
    res = SentimentAnalyzer().analyze("AAPL")
    assert res.simulated and len(res.trend) == 30


# ── Portfolio ────────────────────────────────────────────────────────────────
def test_portfolio_weights_and_drawdown():
    prices = {t: generate_synthetic_data(t)["Close"] for t in ("AAPL", "MSFT", "TSLA")}
    res = PortfolioOptimizer(n_mc=500).optimize(prices)
    assert np.isclose(res.weights.sum(), 1.0)
    assert np.all(res.weights >= 0)
    assert -1 <= res.max_drawdown <= 0
    assert res.sharpe_ratio == pytest.approx(res.mc_sharpes.max())
