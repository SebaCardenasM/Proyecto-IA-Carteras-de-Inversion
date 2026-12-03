import pandas as pd
from frontera import obtener_no_dominadas

# Datos ficticios para comprobar la función.
nube = pd.DataFrame({
    "volatilidad": [0.10, 0.12, 0.15, 0.18, 0.20],
    "retorno": [0.08, 0.07, 0.12, 0.10, 0.15],
    "sharpe": [0.60, 0.42, 0.67, 0.44, 0.65],
    "n_activos": [5, 5, 5, 5, 5]
})

resultado = obtener_no_dominadas(nube)

print("Carteras originales:")
print(nube)

print("\nCarteras no dominadas:")
print(resultado)

assert len(resultado) == 3

assert resultado["retorno"].tolist() == [
    0.08, 0.12, 0.15
]

print("\nPrueba superada correctamente.")