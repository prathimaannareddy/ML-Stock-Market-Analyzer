"""
main.py
-------
End-to-end runner: fetch data → LSTM forecast → sentiment → technical signals
→ portfolio optimization → print summary report.

Usage:
    python main.py                        # defaults: AAPL MSFT GOOGL TSLA AMZN
    python main.py --tickers AAPL NVDA    # custom tickers
    python main.py --ticker TSLA          # single ticker deep-dive
"""

import sys
import argparse
import numpy as np
import pandas as pd

from pathlib import Path

# Print box-drawing characters correctly on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_loader       import fetch_data, add_technical_indicators
from lstm_model        import LSTMForecaster
from sentiment         import SentimentAnalyzer
from technical_model   import TechnicalRegressionModel
from portfolio         import PortfolioOptimizer


DIVIDER = "─" * 62


def fmt(label: str, value) -> str:
    return f"  {label:<32} {value}"


def run_single(ticker: str, verbose: bool = True) -> dict:
    if verbose:
        print(f"\n{'='*62}")
        print(f"  Analyzing: {ticker}")
        print(f"{'='*62}")

    # ── 1. Data ──────────────────────────────────────────────────────────────
    if verbose: print("\n[1/4] Loading data & computing indicators …")
    raw = fetch_data(ticker, period="5y")
    df  = add_technical_indicators(raw)
    if verbose:
        print(f"  Data source: {raw.attrs.get('source', 'unknown')}")
        print(f"  Rows: {len(df)}  |  Columns: {len(df.columns)}")
        print(f"  Date range: {df.index[0].date()} → {df.index[-1].date()}")
        print(f"  Latest close: ${df['Close'].iloc[-1]:.2f}")

    # ── 2. LSTM ───────────────────────────────────────────────────────────────
    if verbose: print("\n[2/4] Training LSTM forecaster (NumPy, BPTT + Adam) …")
    lstm = LSTMForecaster(seq_len=60, hidden=32, epochs=30)
    lstm.fit(raw["Close"].values)          # full price history, not only indicator rows
    forecast, ci_up, ci_lo = lstm.predict_sequence(n_steps=30)
    metrics = lstm.eval_metrics()
    last_close = raw["Close"].iloc[-1]
    if verbose:
        print(f"  30-day forecast: ${forecast[-1]:.2f}  "
              f"({'▲' if forecast[-1] > last_close else '▼'}"
              f" {abs((forecast[-1]/last_close-1)*100):.1f}%)  "
              f"95% band ${ci_lo[-1]:.2f} – ${ci_up[-1]:.2f}")
        print(f"  Best epoch {metrics['Best_Epoch']}/{lstm.epochs}, "
              f"validated on the last {metrics['Val_Samples']} days")
        print(fmt("MAE  (LSTM vs naive)", f"${metrics['MAE']:.2f} vs ${metrics['Naive_MAE']:.2f}"))
        print(fmt("RMSE (LSTM vs naive)", f"${metrics['RMSE']:.2f} vs ${metrics['Naive_RMSE']:.2f}"))
        print(fmt("R² (price level)", f"{metrics['R2']:.4f}"))
        print(fmt("Directional accuracy", f"{metrics['Directional_Accuracy']*100:.1f}% "
                  f"(always-up: {metrics['Up_Day_Rate']*100:.1f}%)"))

    # ── 3. Sentiment ──────────────────────────────────────────────────────────
    if verbose: print("\n[3/4] Sentiment analysis …")
    sa   = SentimentAnalyzer()
    sent = sa.analyze(ticker)
    if verbose:
        note = "  (SIMULATED demo headlines)" if sent.simulated else ""
        print(f"  Composite: {sent.composite*100:.0f}/100  [{sent.label}]{note}")
        for src, sc in sent.sources.items():
            bar = "█" * int(sc * 20) + "░" * (20 - int(sc * 20))
            print(f"  {src:<22} {bar} {sc*100:.0f}%")

    # ── 4. Technical regression ───────────────────────────────────────────────
    if verbose: print("\n[4/4] Technical indicator regression …")
    trm = TechnicalRegressionModel()
    trm.fit(df)
    sigs = trm.signal_table(df)
    cv   = trm.cv_scores(df)
    if verbose:
        print(sigs.to_string(index=False))
        print(f"\n  Walk-forward CV (5 folds):")
        print(f"  Return MAE  : {cv['CV_MAE_mean']:.5f} ± {cv['CV_MAE_std']:.5f}"
              f"   (baseline 'predict 0%': {cv['Baseline_MAE']:.5f})")
        print(f"  Return RMSE : {cv['CV_RMSE_mean']:.5f} ± {cv['CV_RMSE_std']:.5f}")
        print(f"  Direction accuracy: {cv['CV_Dir_Accuracy']*100:.1f}%"
              f"   (baseline 'majority class': {cv['Baseline_Dir_Accuracy']*100:.1f}%)")

        imp_sorted = sorted(trm.feature_importances_.items(),
                            key=lambda x: x[1], reverse=True)[:5]
        print("\n  Top-5 feature importances:")
        for feat, imp in imp_sorted:
            bar = "█" * int(imp * 200)
            print(f"    {feat:<25} {bar} {imp*100:.1f}%")

    return {
        "ticker": ticker, "df": df, "forecast": forecast,
        "ci_up": ci_up, "ci_lo": ci_lo, "lstm_metrics": metrics,
        "sentiment": sent, "signals": sigs, "cv": cv,
        "importances": trm.feature_importances_,
    }


def run_portfolio(tickers: list[str], results: dict, verbose: bool = True):
    if verbose:
        print(f"\n{'='*62}")
        print("  Portfolio Optimization (Markowitz / Max-Sharpe)")
        print(f"{'='*62}")

    price_dict = {t: results[t]["df"]["Close"] for t in tickers}
    opt  = PortfolioOptimizer(risk_free_rate=0.045, n_mc=5000)
    port = opt.optimize(price_dict)

    if verbose:
        print(f"\n  Optimal weights (max Sharpe):")
        for t, w in zip(port.tickers, port.weights):
            bar = "█" * int(w * 50) + "░" * (50 - int(w * 50))
            print(f"    {t:<8} {bar} {w*100:.1f}%")
        print(f"\n  Expected return : {port.expected_return*100:.1f}%")
        print(f"  Volatility      : {port.expected_volatility*100:.1f}%")
        print(f"  Sharpe ratio    : {port.sharpe_ratio:.2f}")
        print(f"  Max drawdown    : {port.max_drawdown*100:.1f}%")

    return port


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="+",
                        default=["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"])
    parser.add_argument("--ticker", type=str, default=None,
                        help="Single ticker deep-dive (overrides --tickers)")
    args = parser.parse_args()

    tickers = [args.ticker] if args.ticker else args.tickers

    print("\n" + DIVIDER)
    print("  ML STOCK MARKET ANALYZER  —  Capstone Project")
    print(DIVIDER)

    results = {}
    for t in tickers:
        results[t] = run_single(t)

    if len(tickers) > 1:
        port = run_portfolio(tickers, results)

    print(f"\n{'='*62}")
    print("  Analysis complete.")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()
