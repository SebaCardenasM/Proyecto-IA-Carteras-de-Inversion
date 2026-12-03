
"""
app.py - Dashboard (Streamlit).
Ejecutar: streamlit run app.py
Reutiliza pipeline.ejecutar(); aquí solo hay interfaz.
"""
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

from data import TICKERS, cargar_precios
from pipeline import ejecutar
from frontera import (
    evaluar_cartera,
    generar_nube,
    obtener_no_dominadas
)

st.set_page_config(
    page_title="Carteras con Algoritmos Genéticos",
    layout="wide"
)

st.title("Optimización de carteras con Algoritmos Genéticos")

# ---- Barra lateral: parámetros ----
with st.sidebar:
    st.header("Parámetros")

    tickers = st.multiselect(
        "Tickers (12-15)", TICKERS, default=TICKERS
    )

    cal = st.text_input(
        "Calibración (inicio, fin)",
        "2018-01-01, 2022-12-31"
    ).split(",")

    val = st.text_input(
        "Validación (inicio, fin)",
        "2023-01-01, 2025-12-31"
    ).split(",")

    k = st.slider(
        "Cardinalidad máxima k",
        2, max(2, len(tickers)),
        min(5, max(2, len(tickers)))
    )

    pop = st.number_input(
        "Población", 20, 1000, 200, step=20
    )

    gen = st.number_input(
        "Generaciones", 10, 500, 100, step=10
    )

    cxpb = st.slider("Prob. cruce", 0.0, 1.0, 0.8)
    mutpb = st.slider("Prob. mutación", 0.0, 1.0, 0.2)

    rf = st.number_input(
        "Tasa libre de riesgo (anual)",
        0.0, 0.2, 0.02, step=0.005
    )

    presupuesto = st.number_input(
        "Presupuesto de inversión (USD)",
        100, 10000000, 10000, step=100
    )

    st.subheader("Función objetivo")

    objetivo = st.selectbox(
        "Criterio de optimización del AG",
        options=["sharpe", "utilidad"],
        format_func=lambda x: {
            "sharpe": "Maximizar Ratio de Sharpe",
            "utilidad": "Maximizar utilidad media-varianza"
        }[x]
    )

    aversion = st.slider(
        "Aversión al riesgo (λ)",
        min_value=0.0,
        max_value=10.0,
        value=2.0,
        step=0.5,
        disabled=(objetivo == "sharpe"),
        help="Un valor mayor penaliza más la varianza de la cartera."
    )

    if objetivo == "sharpe":
        st.caption(
            "La aversión al riesgo no interviene en este modo."
        )
    else:
        st.caption(
            "La aversión al riesgo modifica la función de aptitud del AG."
        )

    correr = st.button("Ejecutar optimización")


if correr:

    if len(tickers) < 2:
        st.error("Debes seleccionar al menos dos activos.")
        st.stop()

    precios = cargar_precios()[tickers]

    with st.spinner("Ejecutando optimización de carteras..."):
        res = ejecutar(
            precios,
            tuple(s.strip() for s in cal),
            tuple(s.strip() for s in val),
            k, int(pop), int(gen), cxpb, mutpb, rf,
            corridas=5,
            log=lambda *a: None,
            objetivo=objetivo,
            aversion=aversion
        )

    nombre_objetivo = (
        "Ratio de Sharpe" if objetivo == "sharpe"
        else "Utilidad media-varianza"
    )

    st.success("Optimización finalizada correctamente.")
    st.write(f"Función objetivo del AG: **{nombre_objetivo}**")

    if objetivo == "utilidad":
        st.write(f"Aversión al riesgo: **{aversion}**")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Resumen",
        "Evolución",
        "Backtest",
        "Cartera",
        "Frontera eficiente"
    ])

    # ---- Resumen ----
    with tab1:
        st.subheader("Comparación de estrategias en validación")

        cols = st.columns(3)

        for c, (n, m) in zip(cols, res["resultados"].items()):
            c.metric(
                n,
                f"Sharpe {m['sharpe']:.2f}",
                f"Ret {m['retorno_anual']:.1%}"
            )

        st.dataframe(
            pd.DataFrame(res["resultados"]).drop("pesos").T
        )

        # Media ± desviación de todas las corridas del AG
        st.subheader("AG: media ± desviación estándar de las corridas")
        ra = res["resumen_ag"]
        n_c = len(res["ag_corridas"])
        tabla_ag = pd.DataFrame({
            "Media": [ra["sharpe_cal"]["media"], ra["sharpe_val"]["media"]],
            "Desv. est.": [ra["sharpe_cal"]["std"], ra["sharpe_val"]["std"]],
        }, index=["Sharpe calibración", "Sharpe validación"])
        st.dataframe(tabla_ag.round(4))
        st.caption(
            f"Calculado sobre {n_c} corridas con semillas distintas. "
            "La cartera 'AG (DEAP)' de la tabla superior es la mejor corrida "
            "según la aptitud en calibración."
        )
        st.dataframe(pd.DataFrame({
            "Semilla": [res["params"]["semilla"] + i for i in range(n_c)],
            "Aptitud (calibración)": [c["fitness"] for c in res["ag_corridas"]],
            "Sharpe calibración": [c["sharpe_cal"] for c in res["ag_corridas"]],
            "Sharpe validación": [c["sharpe_val"] for c in res["ag_corridas"]],
        }).round(4))

        if objetivo == "utilidad":
            st.info(
                "El AG maximiza utilidad media-varianza. "
                "Sharpe se mantiene como métrica de comparación. "
                "Los baselines conservan su formulación original."
            )

    # ---- Evolución ----
    with tab2:
        st.subheader("Evolución de la función de aptitud")

        indice = res["indice_mejor_ag"]
        mejor_corrida = res["ag_corridas"][indice]

        st.write(
            f"Mejor corrida: {indice + 1} "
            f"de {len(res['ag_corridas'])}"
        )

        st.metric(
            f"{nombre_objetivo} en calibración",
            f"{mejor_corrida['fitness']:.4f}"
        )

        evolucion = pd.DataFrame({
            "Máximo": mejor_corrida["hist_max"],
            "Promedio": mejor_corrida["hist_avg"]
        })

        evolucion.index.name = "Generación"

        st.line_chart(evolucion)

        st.caption(
            f"El gráfico representa la evolución de {nombre_objetivo} "
            "durante el período de calibración."
        )

    # ---- Backtest ----
    with tab3:
        st.subheader("Evolución del capital en validación")

        st.line_chart(res["curvas"])

        st.caption(
            "Capital inicial normalizado a 1. "
            "No se consideran costos de transacción."
        )

    # ---- Cartera ----
    with tab4:
        st.subheader("Composición de las carteras")

        pesos = pd.DataFrame({
            n: m["pesos"]
            for n, m in res["resultados"].items()
            if n != "1/N"
        })

        st.bar_chart(pesos, stack=False)

        st.subheader("Distribución porcentual")

        st.dataframe(
            (pesos * 100).round(2)
        )

        st.subheader("Distribución del presupuesto (USD)")

        montos = pesos * presupuesto

        st.dataframe(montos.round(2))

        st.caption(
            f"Presupuesto total: ${presupuesto:,.2f} USD"
        )

        st.caption(
            "Se permiten inversiones fraccionarias y no se "
            "consideran costos de transacción."
        )

        st.caption(
            "Ejercicio académico. No constituye recomendación "
            "financiera ni consejo de inversión."
        )

    # ---- Frontera eficiente ----
    with tab5:
        st.subheader("Retorno esperado y riesgo de las carteras")

        mu = res["mu_calibracion"]
        cov = res["cov_calibracion"]
        rf_cal = res["params"]["rf"]
        k_cal = res["params"]["k"]

        # Indicadores de las estrategias en calibración
        puntos = []

        for nombre, resultado in res["resultados"].items():

            w = np.array([
                resultado["pesos"][t]
                for t in precios.columns
            ])

            punto = evaluar_cartera(
                w, mu, cov, rf_cal
            )

            punto["estrategia"] = nombre
            puntos.append(punto)

        estrategias = pd.DataFrame(puntos)

        # Generar nube de carteras factibles
        nube = generar_nube(
            mu,
            cov,
            rf_cal,
            k_cal,
            cantidad=3000,
            semilla=42
        )

        # Identificar carteras no dominadas
        no_dominadas = obtener_no_dominadas(nube)

        # Capa 1: nube de carteras aleatorias
        grafico_nube = alt.Chart(nube).mark_circle(
            color="#9CA3AF",
            size=12,
            opacity=0.25
        ).encode(
            x=alt.X(
                "volatilidad:Q",
                title="Volatilidad anualizada (%)",
                axis=alt.Axis(format=".1%"),
                scale=alt.Scale(zero=False)
            ),
            y=alt.Y(
                "retorno:Q",
                title="Retorno esperado anualizado (%)",
                axis=alt.Axis(format=".1%"),
                scale=alt.Scale(zero=False)
            ),
            tooltip=[
                alt.Tooltip(
                    "retorno:Q",
                    title="Retorno",
                    format=".2%"
                ),
                alt.Tooltip(
                    "volatilidad:Q",
                    title="Volatilidad",
                    format=".2%"
                ),
                alt.Tooltip(
                    "sharpe:Q",
                    title="Sharpe",
                    format=".4f"
                ),
                alt.Tooltip(
                    "n_activos:Q",
                    title="Activos"
                )
            ]
        )

        # Capa 2: carteras no dominadas
        grafico_no_dominadas = alt.Chart(
            no_dominadas
        ).mark_circle(
            color="#22C55E",
            size=65,
            opacity=1
        ).encode(
            x="volatilidad:Q",
            y="retorno:Q",
            tooltip=[
                alt.Tooltip(
                    "retorno:Q",
                    title="Retorno",
                    format=".2%"
                ),
                alt.Tooltip(
                    "volatilidad:Q",
                    title="Volatilidad",
                    format=".2%"
                ),
                alt.Tooltip(
                    "sharpe:Q",
                    title="Sharpe",
                    format=".4f"
                ),
                alt.Tooltip(
                    "n_activos:Q",
                    title="Activos"
                )
            ]
        )

        # Capa 3: estrategias de referencia
        grafico_estrategias = alt.Chart(
            estrategias
        ).mark_circle(
            size=150,
            opacity=1,
            stroke="white",
            strokeWidth=1
        ).encode(
            x="volatilidad:Q",
            y="retorno:Q",
            color=alt.Color(
                "estrategia:N",
                title="Estrategia",
                scale=alt.Scale(
                    domain=["1/N", "Markowitz", "AG (DEAP)"],
                    range=["#60A5FA", "#F59E0B", "#EF4444"]
                )
            ),
            tooltip=[
                alt.Tooltip(
                    "estrategia:N",
                    title="Estrategia"
                ),
                alt.Tooltip(
                    "retorno:Q",
                    title="Retorno",
                    format=".2%"
                ),
                alt.Tooltip(
                    "volatilidad:Q",
                    title="Volatilidad",
                    format=".2%"
                ),
                alt.Tooltip(
                    "sharpe:Q",
                    title="Sharpe",
                    format=".4f"
                ),
                alt.Tooltip(
                    "n_activos:Q",
                    title="Activos"
                )
            ]
        )

        # Combinar las tres capas
        grafico = (
            grafico_nube
            + grafico_no_dominadas
            + grafico_estrategias
        ).properties(
            height=450
        ).interactive()

        st.altair_chart(
            grafico,
            use_container_width=True
        )

        st.caption(
            "Gris: carteras factibles aleatorias. "
            "Verde: carteras no dominadas de la muestra."
        )

        # Indicadores de la muestra
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Carteras generadas",
            len(nube)
        )

        col2.metric(
            "Carteras no dominadas",
            len(no_dominadas)
        )

        col3.metric(
            "Cardinalidad máxima",
            k_cal
        )

        st.subheader("Indicadores en calibración")

        st.dataframe(
            estrategias.round(4)
        )

        st.caption(
            "Los indicadores se calculan exclusivamente "
            "con los datos del período de calibración."
        )

        st.subheader("Carteras no dominadas de la muestra")

        st.dataframe(
            no_dominadas.round(4)
        )

        st.info(
            "1/N y Markowitz se muestran como referencias. "
            "Estas estrategias no están necesariamente sujetas "
            "a la restricción de cardinalidad del AG."
        )

        st.warning(
            "La representación corresponde a una aproximación "
            "de la frontera eficiente basada en una muestra "
            "aleatoria. No garantiza encontrar la frontera "
            "eficiente global."
        )
