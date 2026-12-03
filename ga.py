"""
ga.py
Algoritmo Genético con DEAP (codificación real).

 - Individuo : lista de n floats en [0,1] (un gen por activo).
 - Aptitud   : Ratio de Sharpe o utilidad media-varianza de la cartera
               "reparada" (ver portfolio.reparar), calculada sobre
               el PERÍODO DE CALIBRACIÓN.
 - Cruce     : cxBlend (BLX-alpha, alpha=0.5), adecuado a codificación real.
 - Mutación  : mutGaussian (sigma=0.2, indpb=0.2).
 - Selección : torneo de tamaño 3.
 - Los genes se acotan a [0,1] después de cruzar/mutar.
 - La reparación se aplica solo al EVALUAR (el genotipo no se modifica).
"""
import random
import time
import numpy as np
from deap import base, creator, tools, algorithms
from portfolio import reparar, sharpe, utilidad_media_varianza

# Se crean una sola vez (evita errores al re-ejecutar, p. ej. en Streamlit)
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", list, fitness=creator.FitnessMax)


def _acotar(lo, hi):
    """Decorador: tras cruce/mutación fuerza cada gen a quedar en [lo, hi]."""
    def decorador(func):
        def envoltura(*args, **kwargs):
            hijos = func(*args, **kwargs)
            for hijo in hijos:
                for i in range(len(hijo)):
                    hijo[i] = min(max(hijo[i], lo), hi)
            return hijos
        return envoltura
    return decorador


def ejecutar_ag(mu, cov, rf, k, pop=200, gen=100, cxpb=0.8, mutpb=0.2,
                seed=42, p_cero=0.4, verbose=False,
                objetivo="sharpe", aversion=2.0):
    """Corre una ejecución del AG. Devuelve pesos finales, aptitud y curvas."""

    if objetivo not in ("sharpe", "utilidad"):
        raise ValueError("Función objetivo no válida.")

    if not np.isfinite(aversion) or aversion < 0:
        raise ValueError("La aversión al riesgo debe ser finita y no negativa.")

    random.seed(seed)
    np.random.seed(seed)
    n = len(mu)

    def gen_inicial():
        # parte de los genes parte en 0 para favorecer carteras dispersas
        return 0.0 if random.random() < p_cero else random.random()

    def evaluar(ind):
        pesos = reparar(ind, k)

        if objetivo == "utilidad":
            aptitud = utilidad_media_varianza(
                pesos, mu, cov, aversion
            )
        else:
            aptitud = sharpe(pesos, mu, cov, rf)

        return (aptitud,)

    tb = base.Toolbox()
    tb.register("gen", gen_inicial)
    tb.register("individuo", tools.initRepeat, creator.Individual, tb.gen, n)
    tb.register("poblacion", tools.initRepeat, list, tb.individuo)
    tb.register("evaluate", evaluar)
    tb.register("mate", tools.cxBlend, alpha=0.5)
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.2, indpb=0.2)
    tb.register("select", tools.selTournament, tournsize=3)
    tb.decorate("mate", _acotar(0.0, 1.0))
    tb.decorate("mutate", _acotar(0.0, 1.0))

    poblacion = tb.poblacion(n=pop)
    mejor_hist = tools.HallOfFame(1)          # mejor individuo de todas las generaciones
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    t0 = time.time()
    _, log = algorithms.eaSimple(poblacion, tb, cxpb=cxpb, mutpb=mutpb, ngen=gen,
                                 stats=stats, halloffame=mejor_hist, verbose=verbose)
    return {
        "pesos": reparar(mejor_hist[0], k),
        "fitness": float(mejor_hist[0].fitness.values[0]),
        "hist_max": [float(x) for x in log.select("max")],
        "hist_avg": [float(x) for x in log.select("avg")],
        "segundos": time.time() - t0,
    }