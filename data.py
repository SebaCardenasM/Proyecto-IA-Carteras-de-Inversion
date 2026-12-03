"""
data.py
Carga de precios (yfinance, con caché en CSV), datos sintéticos de prueba
y exploración básica del dataset.
"""
import os
import numpy as np
import pandas as pd

TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "JPM", "JNJ", "XOM",
           "PG", "KO", "WMT", "SPY", "QQQ", "GLD", "TLT"]   # 15 activos


def cargar_precios(tickers=TICKERS, inicio="2018-01-01", fin="2025-12-31",
                   cache="data/precios.csv"):
    """Precios de cierre ajustado diarios. Usa el CSV si ya fue descargado."""
    if cache and os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf
    df = yf.download(tickers, start=inicio, end=fin, auto_adjust=True,
                     progress=False, threads=False)["Close"]
    # A single failed ticker can otherwise leave an empty frame after dropna,
    # which later fails with a confusing IndexError during dataset exploration.
    df = df.reindex(columns=tickers).dropna(how="any")
    if df.empty:
        raise RuntimeError(
            "La descarga de precios quedó vacía. Comprueba la conexión, "
            "borra data/precios.csv si está vacío y vuelve a ejecutar."
        )
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        df.to_csv(cache)
    return df


def precios_sinteticos(tickers=TICKERS, inicio="2018-01-01", fin="2025-12-31", seed=0):
    """SOLO PARA PROBAR EL CÓDIGO SIN INTERNET: retornos con un factor común.
    No representa mercados reales; no usar para resultados del informe."""
    rng = np.random.default_rng(seed)
    fechas = pd.bdate_range(inicio, fin)
    n = len(tickers)
    beta = rng.uniform(0.3, 1.2, n)
    mu_d = rng.uniform(0.0001, 0.0008, n)
    sig = rng.uniform(0.006, 0.018, n)
    mercado = rng.normal(0, 0.009, len(fechas))
    ret = mu_d + np.outer(mercado, beta) + rng.normal(0, 1, (len(fechas), n)) * sig
    return pd.DataFrame(100 * np.cumprod(1 + ret, axis=0), index=fechas, columns=tickers)


def explorar(precios: pd.DataFrame, retornos: pd.DataFrame):
    """Resumen de tamaño, variables y distribución de los retornos."""
    resumen = pd.DataFrame({
        "ret_medio_anual": retornos.mean() * 252,
        "vol_anual": retornos.std() * np.sqrt(252),
        "asimetria": retornos.skew(),
        "curtosis": retornos.kurt(),
        "min_diario": retornos.min(),
        "max_diario": retornos.max(),
    })
    corr = retornos.corr().values
    off = corr[np.triu_indices_from(corr, k=1)]
    return {
        "n_filas_precios": int(precios.shape[0]),
        "n_activos": int(precios.shape[1]),
        "fecha_inicio": str(precios.index[0].date()),
        "fecha_fin": str(precios.index[-1].date()),
        "valores_nulos": int(precios.isna().sum().sum()),
        "corr_media": float(off.mean()),
        "corr_min": float(off.min()),
        "corr_max": float(off.max()),
        "por_activo": resumen.round(4).to_dict(orient="index"),
    }
