import numpy as np

# Fijar una semilla para poder repetir la simulación.
rng = np.random.default_rng(42)
cantidad = 200

# Generar las características de las viviendas.
area = rng.integers(45, 221, size=cantidad)
habitaciones = rng.integers(1, 6, size=cantidad)
antiguedad = rng.integers(0, 41, size=cantidad)

# Calcular el precio simulado en millones de colones.
ruido = rng.normal(0, 7, size=cantidad)
precio = 18 + 0.48 * area + 5 * habitaciones - 0.65 * antiguedad + ruido

# Mostrar el total y los primeros cinco registros.
print(f"Viviendas generadas: {cantidad}\n")
print("Área (m²) | Habitaciones | Antigüedad (años) | Precio (millones de CRC)")

for i in range(5):
    print(f"{area[i]:9d} | {habitaciones[i]:12d} | "
          f"{antiguedad[i]:17d} | {precio[i]:.2f}")





    # Mezclar las posiciones para dividir las viviendas al azar.
indices = rng.permutation(cantidad)
entrenamiento = indices[:160]
prueba = indices[160:]

# Comprobar el tamaño de los grupos y que no compartan viviendas.
print("\nDivisión de los datos")
print(f"Viviendas para entrenamiento: {len(entrenamiento)}")
print(f"Viviendas para prueba: {len(prueba)}")
print(f"Viviendas en ambos grupos: {len(np.intersect1d(entrenamiento, prueba))}")




# Preparar las entradas del modelo.
# La columna de unos permite calcular el intercepto.
X = np.column_stack((np.ones(cantidad), area, habitaciones, antiguedad))

# Ajustar la regresión solo con las 160 viviendas de entrenamiento.
coeficientes, *_ = np.linalg.lstsq(
    X[entrenamiento], precio[entrenamiento], rcond=None
)

intercepto, coef_area, coef_habitaciones, coef_antiguedad = coeficientes

print("\nCoeficientes del modelo entrenado")
print(f"Intercepto: {intercepto:.3f}")
print(f"Área: {coef_area:.3f}")
print(f"Habitaciones: {coef_habitaciones:.3f}")
print(f"Antigüedad: {coef_antiguedad:.3f}")




# Predecir el precio de las 40 viviendas reservadas para prueba.
precio_real = precio[prueba]
precio_estimado = X[prueba] @ coeficientes

# Mostrar las primeras cinco comparaciones.
print("\nPrecios en millones de colones")
print("Vivienda | Precio simulado | Precio estimado | Diferencia")

for i in range(5):
    diferencia = precio_estimado[i] - precio_real[i]
    print(f"{i + 1:8d} | {precio_real[i]:15.2f} | "
          f"{precio_estimado[i]:15.2f} | {diferencia:+.2f}")


    # Calcular los errores de las 40 predicciones.
errores = precio_real - precio_estimado
mae = np.mean(np.abs(errores))
rmse = np.sqrt(np.mean(errores**2))
r2 = 1 - np.sum(errores**2) / np.sum((precio_real - precio_real.mean())**2)

# Usar el precio promedio de entrenamiento como referencia.
precio_promedio = precio[entrenamiento].mean()
mae_referencia = np.mean(np.abs(precio_real - precio_promedio))

print("\nEvaluación con las 40 viviendas de prueba")
print(f"MAE del modelo: {mae:.2f} millones de CRC")
print(f"RMSE del modelo: {rmse:.2f} millones de CRC")
print(f"R² del modelo: {r2:.3f}")
print(f"MAE del método de referencia: {mae_referencia:.2f} millones de CRC")




from pathlib import Path

import matplotlib.pyplot as plt

# Usar la misma escala en los dos ejes.
limite_inferior = min(precio_real.min(), precio_estimado.min()) - 5
limite_superior = max(precio_real.max(), precio_estimado.max()) + 5

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(precio_real, precio_estimado, color="teal", label="Viviendas de prueba")
ax.plot(
    [limite_inferior, limite_superior],
    [limite_inferior, limite_superior],
    "--", color="gray", label="Predicción exacta"
)
ax.set_xlim(limite_inferior, limite_superior)
ax.set_ylim(limite_inferior, limite_superior)
ax.set_aspect("equal")
ax.set_xlabel("Precio simulado (millones de CRC)")
ax.set_ylabel("Precio estimado (millones de CRC)")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()
ruta_grafica = Path(__file__).with_name("figura_6_precios.png")
fig.savefig(ruta_grafica, dpi=200)
plt.show()