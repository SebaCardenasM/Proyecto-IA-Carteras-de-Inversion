
"""
frontera.py
Representación de carteras factibles y aproximación
de la frontera eficiente durante la calibración.
"""
import numpy as np
import pandas as pd
from portfolio import reparar, sharpe


def evaluar_cartera(w, mu, cov, rf):
    """Calcula los indicadores de una cartera."""
    retorno = float(mu @ w)
    volatilidad = float(np.sqrt(w @ cov @ w))

    return {
        "retorno": retorno,
        "volatilidad": volatilidad,
        "sharpe": sharpe(w, mu, cov, rf),
        "n_activos": int((w > 1e-4).sum()),
    }


def generar_nube(mu, cov, rf, k, cantidad=3000, semilla=42):
    """Genera una muestra de carteras factibles aleatorias."""
    rng = np.random.default_rng(semilla)
    n = len(mu)

    puntos = []

    for _ in range(cantidad):
        w = rng.random(n)
        w = reparar(w, k)

        punto = evaluar_cartera(w, mu, cov, rf)
        puntos.append(punto)

    return pd.DataFrame(puntos)


def obtener_no_dominadas(nube):
    """Identifica las carteras no dominadas de la muestra."""

    # Ordenar por menor volatilidad y mayor retorno.
    ordenadas = nube.sort_values(
        by=["volatilidad", "retorno"],
        ascending=[True, False]
    )

    seleccionadas = []
    mejor_retorno = -np.inf

    # Recorrer las carteras ordenadas.
    for _, fila in ordenadas.iterrows():

        # Conservar si mejora el retorno observado.
        if fila["retorno"] > mejor_retorno:
            seleccionadas.append(fila)
            mejor_retorno = fila["retorno"]

    # Devolver las carteras seleccionadas.
    return pd.DataFrame(
        seleccionadas,
        columns=nube.columns
    )
