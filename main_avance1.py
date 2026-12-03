"""
main_avance1.py  -  Avance 1: ejecuta el flujo completo y guarda evidencia en outputs/.

Uso:
    python main_avance1.py                 # datos reales (yfinance)
    python main_avance1.py --sintetico     # prueba sin internet (NO usar en el informe)
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import cargar_precios, precios_sinteticos, explorar
from pipeline import ejecutar


class Tee:
    """Escribe en consola y en outputs/log.txt (evidencia de pruebas)."""
    def __init__(self, ruta): self.f = open(ruta, "w", encoding="utf-8")
    def __call__(self, *a):
        txt = " ".join(str(x) for x in a); print(txt); self.f.write(txt + "\n"); self.f.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sintetico", action="store_true")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--pop", type=int, default=200)
    p.add_argument("--gen", type=int, default=100)
    p.add_argument("--cxpb", type=float, default=0.8)
    p.add_argument("--mutpb", type=float, default=0.2)
    p.add_argument("--rf", type=float, default=0.02)
    p.add_argument("--corridas", type=int, default=5)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = Tee(os.path.join(a.out, "log.txt"))

    # 1) ENTRADA: datos
    precios = precios_sinteticos() if a.sintetico else cargar_precios()
    if a.sintetico:
        log("*** DATOS SINTÉTICOS: solo para probar el código ***")
    retornos = precios.pct_change().dropna()
    expl = explorar(precios, retornos)
    log(f"Dataset: {expl['n_filas_precios']} días x {expl['n_activos']} activos "
        f"({expl['fecha_inicio']} a {expl['fecha_fin']}), nulos={expl['valores_nulos']}")
    log(f"Correlación media entre activos: {expl['corr_media']:.3f} "
        f"(min {expl['corr_min']:.3f}, max {expl['corr_max']:.3f})")

    # 2) PROCESAMIENTO + 3) SALIDA
    res = ejecutar(precios, k=a.k, pop=a.pop, gen=a.gen, cxpb=a.cxpb, mutpb=a.mutpb,
                   rf=a.rf, corridas=a.corridas, log=log)
    log("\nMétricas en VALIDACIÓN (fuera de muestra):")
    log(f"{'Estrategia':<12}{'Sharpe':>8}{'Ret.anual':>11}{'Vol':>8}{'MDD':>9}{'N act.':>8}")
    for nom, m in res["resultados"].items():
        log(f"{nom:<12}{m['sharpe']:>8.3f}{m['retorno_anual']:>11.2%}"
            f"{m['volatilidad']:>8.2%}{m['max_drawdown']:>9.2%}{m['n_activos']:>8d}")

    ra = res["resumen_ag"]
    log(f"\nAG sobre {len(res['ag_corridas'])} corridas (media ± desv. est.):")
    log(f"  Sharpe calibración: {ra['sharpe_cal']['media']:.3f} ± {ra['sharpe_cal']['std']:.3f}")
    log(f"  Sharpe validación : {ra['sharpe_val']['media']:.3f} ± {ra['sharpe_val']['std']:.3f}")

    # Guardado de evidencia
    salida = {"sintetico": a.sintetico, "exploracion": expl,
              "params": res["params"], "n_cal": res["n_cal"], "n_val": res["n_val"],
              "resultados": res["resultados"], "ag_corridas": res["ag_corridas"],
              "resumen_ag": res["resumen_ag"]}
    with open(os.path.join(a.out, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    res["curvas"].to_csv(os.path.join(a.out, "retorno_acumulado_validacion.csv"))

    # Figura 1: convergencia (media y rango entre corridas)
    H = np.array([c["hist_max"] for c in res["ag_corridas"]])
    plt.figure(figsize=(4.2, 3))
    plt.plot(H.mean(0), label="Máx. (media corridas)")
    plt.fill_between(range(H.shape[1]), H.min(0), H.max(0), alpha=0.25)
    plt.plot(np.mean([c["hist_avg"] for c in res["ag_corridas"]], 0), "--", label="Promedio población")
    plt.xlabel("Generación"); plt.ylabel("Sharpe (calibración)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_convergencia.png"), dpi=170); plt.close()

    # Figura 2: retorno acumulado en validación
    plt.figure(figsize=(4.2, 3))
    for c in res["curvas"].columns:
        plt.plot(res["curvas"].index, res["curvas"][c], label=c)
    plt.ylabel("Riqueza (inicio = 1)"); plt.legend(); plt.grid(alpha=.3); plt.xticks(rotation=30)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_backtest.png"), dpi=170); plt.close()

    # Figura 3: pesos AG vs Markowitz
    t = list(res["resultados"]["AG (DEAP)"]["pesos"].keys()); x = np.arange(len(t))
    plt.figure(figsize=(4.2, 3))
    plt.bar(x - .2, [res["resultados"]["AG (DEAP)"]["pesos"][i] for i in t], .4, label="AG")
    plt.bar(x + .2, [res["resultados"]["Markowitz"]["pesos"][i] for i in t], .4, label="Markowitz")
    plt.xticks(x, t, rotation=70, fontsize=7); plt.ylabel("Peso"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "fig_pesos.png"), dpi=170); plt.close()
    log(f"\nEvidencia guardada en '{a.out}/'")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
