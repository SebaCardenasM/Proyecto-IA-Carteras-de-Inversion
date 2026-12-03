"""
portfolio.py
Funciones base del problema de cartera: estadísticos, reparación de pesos,
Ratio de Sharpe y métricas de backtest. No dependen de DEAP.
"""
import numpy as np
import pandas as pd

DIAS_ANIO = 252  # días bursátiles por año usados para anualizar


def estadisticos_anuales(retornos: pd.DataFrame):
    """Retorno esperado anual (mu) y matriz de covarianza anual (cov)
    a partir de retornos diarios SIMPLES. Solo se usa el período de calibración."""
    mu = retornos.mean().values * DIAS_ANIO
    cov = retornos.cov().values * DIAS_ANIO
    return mu, cov


def reparar(w, k):
    """Convierte un cromosoma cualquiera en una cartera válida:
       1) pesos negativos -> 0 (sin ventas cortas)
       2) se conservan solo los k pesos más grandes (cardinalidad <= k)
       3) se normaliza para que sumen 1 (presupuesto 100 %)."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    if w.sum() < 1e-12:                    # caso degenerado: todo en 0
        w = np.ones_like(w)
    if k < len(w):
        idx = np.argsort(w)[::-1][:k]      # posiciones de los k mayores
        mascara = np.zeros_like(w)
        mascara[idx] = 1.0
        w = w * mascara
        if w.sum() < 1e-12:                # los k mayores eran 0
            w[idx] = 1.0
    return w / w.sum()


def sharpe(w, mu, cov, rf):
    """Ratio de Sharpe anualizado: (mu'w - rf) / sqrt(w' Sigma w)."""
    vol = float(np.sqrt(w @ cov @ w))
    if vol < 1e-12:
        return -np.inf
    return float((mu @ w - rf) / vol)

def utilidad_media_varianza(w, mu, cov, aversion):
    """Utilidad media-varianza anualizada."""
    retorno = float(mu @ w)
    varianza = float(w @ cov @ w)
    penalizacion = (aversion / 2) * varianza

    return float(retorno - penalizacion)

def metricas_backtest(ret_diarios: pd.Series, rf: float):
    """Métricas sobre una serie de retornos diarios de la cartera
    (pesos constantes, rebalanceo diario, sin costos de transacción)."""
    ret_anual = ret_diarios.mean() * DIAS_ANIO
    vol_anual = ret_diarios.std() * np.sqrt(DIAS_ANIO)
    riqueza = (1 + ret_diarios).cumprod()
    mdd = float((riqueza / riqueza.cummax() - 1).min())
    return {
        "sharpe": float((ret_anual - rf) / vol_anual) if vol_anual > 0 else float("nan"),
        "retorno_anual": float(ret_anual),
        "volatilidad": float(vol_anual),
        "max_drawdown": mdd,
        "retorno_acumulado": float(riqueza.iloc[-1] - 1),
    }
