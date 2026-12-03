# Avance 1 - Optimización de carteras con Algoritmos Genéticos

## Ejecución
    pip install -r requirements.txt
    python main_avance1.py            # descarga datos (yfinance), corre baselines + AG, guarda outputs/
    python generar_informe.py         # arma informe_avance1.pdf con las cifras reales de outputs/
    streamlit run app.py              # borrador del dashboard
`python main_avance1.py --sintetico` prueba el flujo sin internet (NO usar esas cifras en el informe).

## Antes de entregar
1. Ejecutar con datos reales y guardar la salida de consola / outputs/log.txt como evidencia.
2. Completar en el informe la "Reflexión crítica" (sección 7) con lo que el equipo revisó y decidió.
3. Tomar captura del dashboard si lo alcanzan a probar (app.py no fue probado con Streamlit).

## Preguntas probables en la exposición (todos deben poder responderlas)
- ¿Por qué se calculan mu y Sigma solo con calibración? -> evitar look-ahead bias.
- ¿Cómo se garantiza suma 100 % y máx. k activos? -> portfolio.reparar(): clip a >=0, top-k, normalizar.
- ¿Por qué la reparación no modifica el cromosoma? -> se evalúa la cartera reparada, el genotipo sigue explorando.
- ¿Por qué Markowitz debería tener >= Sharpe que el AG en calibración? -> no tiene límite k (techo teórico).
- ¿Por qué cxBlend y mutGaussian? -> codificación real; los genes se acotan a [0,1] tras variar.
- ¿Por qué 5 corridas y cómo se elige la mejor? -> el AG es estocástico; se elige por Sharpe de calibración.
- ¿Qué simplifica el backtest? -> pesos constantes, rebalanceo diario, sin costos de transacción.
- ¿Qué métricas y cómo se anualizan? -> 252 días; Sharpe, retorno, volatilidad, drawdown máximo.
