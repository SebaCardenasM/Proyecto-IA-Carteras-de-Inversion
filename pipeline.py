
"""
pipeline.py
Flujo completo: precios -> retornos -> split calibración/validación ->
baselines + AG (calibración) -> evaluación fuera de muestra (validación).
Lo usan tanto main_avance1.py como el dashboard (app.py).
"""
import numpy as np
import pandas as pd
from portfolio import estadisticos_anuales, sharpe, metricas_backtest
from baselines import pesos_1_sobre_n, pesos_markowitz
from ga import ejecutar_ag
from frontera import evaluar_cartera

def ejecutar(precios, cal=("2018-01-01", "2022-12-31"), val=("2023-01-01", "2025-12-31"),
             k=5, pop=200, gen=100, cxpb=0.8, mutpb=0.2, rf=0.02, corridas=5,
             semilla=42, log=print, objetivo="sharpe", aversion=2.0):

    if objetivo not in ("sharpe", "utilidad"):
        raise ValueError("Función objetivo no válida.")

    if not np.isfinite(aversion) or aversion < 0:
        raise ValueError("La aversión al riesgo debe ser finita y no negativa.")

    retornos = precios.pct_change().dropna()
    r_cal = retornos.loc[cal[0]:cal[1]]
    r_val = retornos.loc[val[0]:val[1]]
    tickers = list(precios.columns)
    log(f"Calibración: {len(r_cal)} días | Validación: {len(r_val)} días")

    # mu y Sigma SOLO con calibración (evita look-ahead bias)
    mu, cov = estadisticos_anuales(r_cal)

    pesos = {"1/N": pesos_1_sobre_n(len(tickers)),
             "Markowitz": pesos_markowitz(mu, cov, rf, tickers)}

    nombre_objetivo = (
        "Sharpe" if objetivo == "sharpe"
        else "Utilidad media-varianza"
    )

    log(f"Función objetivo del AG: {nombre_objetivo}")

    if objetivo == "utilidad":
        log(f"Aversión al riesgo: {aversion}")

    corridas_ag = []
    for i in range(corridas):
        r = ejecutar_ag(
            mu, cov, rf, k, pop, gen, cxpb, mutpb,
            seed=semilla + i,
            objetivo=objetivo,
            aversion=aversion
        )

        log(f"  AG corrida {i+1}/{corridas}: "
            f"{nombre_objetivo} calibración = {r['fitness']:.4f} "
            f"({r['segundos']:.1f} s)")

        corridas_ag.append(r)

    # Métricas de CADA corrida (Sharpe en calibración y en validación)
    for r in corridas_ag:
        r["sharpe_cal"] = sharpe(r["pesos"], mu, cov, rf)
        serie = pd.Series(r_val.values @ r["pesos"], index=r_val.index)
        r["sharpe_val"] = metricas_backtest(serie, rf)["sharpe"]

    def _media_std(valores):
        # std muestral (ddof=1); con una sola corrida no hay dispersión
        v = np.array(valores, dtype=float)
        return {"media": float(v.mean()),
                "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}

    resumen_ag = {
        "aptitud": _media_std([r["fitness"] for r in corridas_ag]),
        "sharpe_cal": _media_std([r["sharpe_cal"] for r in corridas_ag]),
        "sharpe_val": _media_std([r["sharpe_val"] for r in corridas_ag]),
    }

    # la mejor corrida se elige por aptitud en CALIBRACIÓN (nunca por validación)
    indice_mejor = max(
        range(len(corridas_ag)),
        key=lambda i: corridas_ag[i]["fitness"]
    )

    mejor = corridas_ag[indice_mejor]
    pesos["AG (DEAP)"] = mejor["pesos"]

    puntos_estrategias = []

    for nombre, w in pesos.items():
        punto = evaluar_cartera(w, mu, cov, rf)
        punto["estrategia"] = nombre
        puntos_estrategias.append(punto)

    resultados, curvas = {}, {}
    for nombre, w in pesos.items():
        serie_val = pd.Series(r_val.values @ w, index=r_val.index)
        m = metricas_backtest(serie_val, rf)
        m["sharpe_calibracion"] = sharpe(w, mu, cov, rf)
        m["n_activos"] = int((w > 1e-4).sum())
        m["pesos"] = {t: float(x) for t, x in zip(tickers, w)}
        resultados[nombre] = m
        curvas[nombre] = (1 + serie_val).cumprod()

    return {
        "params": dict(
            cal=cal, val=val, k=k, pop=pop, gen=gen,
            cxpb=cxpb, mutpb=mutpb, rf=rf,
            corridas=corridas, semilla=semilla,
            objetivo=objetivo, aversion=aversion,
            torneo=3,
            cruce="cxBlend(alpha=0.5)",
            mutacion="mutGaussian(sigma=0.2, indpb=0.2)"
        ),
        "n_cal": len(r_cal),
        "n_val": len(r_val),
        "resultados": resultados,
        "curvas": pd.DataFrame(curvas),
        "ag_corridas": [{"fitness": r["fitness"],
                         "sharpe_cal": r["sharpe_cal"],
                         "sharpe_val": r["sharpe_val"],
                         "hist_max": r["hist_max"],
                         "hist_avg": r["hist_avg"],
                         "segundos": r["segundos"]}
                        for r in corridas_ag],
        "indice_mejor_ag": indice_mejor,
        "resumen_ag": resumen_ag,
        "retornos": retornos,
        "puntos_estrategias": pd.DataFrame(puntos_estrategias),
        "mu_calibracion": mu,
        "cov_calibracion": cov,
    }
