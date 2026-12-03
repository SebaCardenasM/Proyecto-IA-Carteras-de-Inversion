"""
baselines.py
Baseline 1: cartera ingenua 1/N.
Baseline 2: Markowitz, cartera de tangencia (máx. Sharpe) sin límite de cardinalidad.
"""
import numpy as np
from scipy.optimize import minimize
from portfolio import sharpe


def pesos_1_sobre_n(n):
    return np.ones(n) / n


def _markowitz_scipy(mu, cov, rf):
    """Respaldo con SLSQP si PyPortfolioOpt no está instalado."""
    n = len(mu)
    res = minimize(lambda w: -sharpe(w, mu, cov, rf), np.ones(n) / n,
                   method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return np.clip(res.x, 0, None) / np.clip(res.x, 0, None).sum()


def pesos_markowitz(mu, cov, rf, tickers):
    """Cartera de tangencia con PyPortfolioOpt (pesos >= 0, suman 1)."""
    try:
        import pandas as pd
        from pypfopt import EfficientFrontier
        mu_s = pd.Series(mu, index=tickers)
        cov_df = pd.DataFrame(cov, index=tickers, columns=tickers)
        ef = EfficientFrontier(mu_s, cov_df, weight_bounds=(0, 1))
        ef.max_sharpe(risk_free_rate=rf)
        w = ef.clean_weights(cutoff=0)          # dict {ticker: peso}
        return np.array([w[t] for t in tickers])
    except ImportError:
        print("[aviso] PyPortfolioOpt no instalado: se usa SLSQP de scipy como respaldo")
        return _markowitz_scipy(mu, cov, rf)
