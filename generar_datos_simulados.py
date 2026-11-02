"""
Genera una señal sEMG SIMULADA para probar el código mientras no tengan
grabaciones reales. Protocolo: 5 s reposo / 5 s contracción, repetido.

Crea data/semg_simulado.csv con columnas:
    tiempo_s, emg, etiqueta (0 = reposo, 1 = contracción), repeticion

Cuando tengan datos reales del ESP32, guárdenlos con ESAS MISMAS columnas
y cambien la ruta en entrenar.py.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def simular(fs=1000, repeticiones=10, seg_reposo=5, seg_contraccion=5, semilla=0):
    rng = np.random.default_rng(semilla)
    partes, etiquetas, reps = [], [], []
    for r in range(repeticiones):
        # reposo: ruido de fondo pequeño
        n = fs * seg_reposo
        partes.append(rng.normal(0, 0.02, n))
        etiquetas.append(np.zeros(n, int)); reps.append(np.full(n, r))
        # contracción: ruido "muscular" de mayor amplitud con envolvente suave
        n = fs * seg_contraccion
        fuerza = rng.uniform(0.02, 0.5)               # incluye contracciones débiles
        env = np.sin(np.linspace(0, np.pi, n)) ** 0.6  # sube y baja
        partes.append(rng.normal(0, 1, n) * fuerza * env + rng.normal(0, 0.02, n))
        etiquetas.append(np.ones(n, int)); reps.append(np.full(n, r))
    emg = np.concatenate(partes)
    emg += 0.05 * np.sin(2 * np.pi * 60 * np.arange(len(emg)) / fs)  # ruido de 60 Hz
    t = np.arange(len(emg)) / fs
    return pd.DataFrame({"tiempo_s": t, "emg": emg,
                         "etiqueta": np.concatenate(etiquetas),
                         "repeticion": np.concatenate(reps)})


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    df = simular()
    df.to_csv("data/semg_simulado.csv", index=False)
    print(f"Listo: data/semg_simulado.csv  ({len(df)} muestras, {df.tiempo_s.iloc[-1]:.0f} s)")
