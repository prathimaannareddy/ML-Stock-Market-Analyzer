"""
portfolio.py
------------
Mean-variance (Markowitz) portfolio optimization with Sharpe ratio maximization.
Samples random long-only portfolios (Monte Carlo) and picks the one with the
highest Sharpe ratio. The efficient frontier is approximated from the same
samples. A numerical optimiser (e.g. scipy.optimize.minimize) would find the
exact optimum; Monte Carlo is used here because it is simple and shows the whole
risk/return cloud.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class PortfolioResult:
    tickers: list[str]
    weights: np.ndarray             # Optimal weights (Sharpe-max)
    expected_return: float          # Annualized
    expected_volatility: float      # Annualized
    sharpe_ratio: float
    max_drawdown: float
    frontier_returns: np.ndarray
    frontier_vols: np.ndarray
    frontier_sharpes: np.ndarray
    mc_returns: np.ndarray          # Monte Carlo sampled portfolios
    mc_vols: np.ndarray
    mc_sharpes: np.ndarray
    cov_matrix: np.ndarray
    corr_matrix: np.ndarray


class PortfolioOptimizer:
    """
    Parameters
    ----------
    risk_free_rate : float  – annual risk-free rate (default 4.5 % ≈ 10yr UST)
    n_mc           : int    – number of Monte Carlo portfolios to sample
    """

    def __init__(self, risk_free_rate: float = 0.045, n_mc: int = 5000):
        self.rfr  = risk_free_rate
        self.n_mc = n_mc

    def optimize(self, price_dict: dict[str, pd.Series]) -> PortfolioResult:
        """
        price_dict: {ticker: pd.Series of closing prices (aligned dates)}
        """
        tickers = list(price_dict.keys())
        prices  = pd.DataFrame(price_dict).dropna()
        returns = prices.pct_change().dropna()

        # Annualise with 252 trading days: mean x 252, covariance x 252
        # (so volatility scales with sqrt(252)). These are historical estimates;
        # expected returns in particular are noisy and drive the weights strongly.
        mu  = returns.mean().values * 252
        cov = returns.cov().values  * 252
        cor = returns.corr().values
        n   = len(tickers)

        # ── Monte Carlo portfolios ──────────────────────────────────────────
        rng = np.random.default_rng(99)
        w_mc = rng.dirichlet(np.ones(n), size=self.n_mc)   # rows sum to 1
        r_mc = w_mc @ mu
        v_mc = np.sqrt(np.einsum("ij,jk,ik->i", w_mc, cov, w_mc))
        s_mc = (r_mc - self.rfr) / v_mc

        # ── Optimal (max Sharpe) ────────────────────────────────────────────
        best_idx = np.argmax(s_mc)
        w_opt    = w_mc[best_idx]

        r_opt = float(r_mc[best_idx])
        v_opt = float(v_mc[best_idx])
        s_opt = float(s_mc[best_idx])

        # ── Efficient frontier (approximated from the Monte Carlo samples) ──
        target_rets = np.linspace(mu.min(), mu.max(), 80)
        f_vols = []
        for tr in target_rets:
            # Lowest volatility among the 50 sampled portfolios whose
            # return is closest to this target return
            idx = np.argsort(np.abs(r_mc - tr))[:50]
            f_vols.append(float(v_mc[idx].min()))
        f_vols = np.array(f_vols)
        f_sharpes = (target_rets - self.rfr) / f_vols

        # ── Max drawdown of the optimal portfolio ──────────────────────────
        # Growth of $1 invested with the optimal weights (rebalanced daily),
        # then the largest fall from a previous peak.
        port_returns = returns.values @ w_opt
        wealth = np.cumprod(1 + port_returns)
        running_peak = np.maximum.accumulate(wealth)
        max_dd = float(np.min(wealth / running_peak - 1))

        return PortfolioResult(
            tickers=tickers,
            weights=w_opt,
            expected_return=r_opt,
            expected_volatility=v_opt,
            sharpe_ratio=s_opt,
            max_drawdown=max_dd,
            frontier_returns=target_rets,
            frontier_vols=f_vols,
            frontier_sharpes=f_sharpes,
            mc_returns=r_mc,
            mc_vols=v_mc,
            mc_sharpes=s_mc,
            cov_matrix=cov,
            corr_matrix=cor,
        )
