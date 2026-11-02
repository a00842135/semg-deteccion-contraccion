"""
PROYECTO: ¿Hay contracción o no? — Clasificación binaria de sEMG

Pasos:
  1. Cargar la señal (CSV con columnas tiempo_s, emg, etiqueta, repeticion)
  2. Filtrar
  3. Ventanear y sacar características
  4. Entrenar modelos (Regresión logística, LDA, SVM, k-NN)
  5. Validar separando por REPETICIÓN (para no inflar el resultado)
  6. Comparar contra un umbral simple de RMS
  7. Guardar gráficas y los pesos del modelo para el ESP32

Ejecutar:   python entrenar.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

from features import filtrar, ventanear, matriz_caracteristicas, NOMBRES_CARACTERISTICAS

# ----------------------------- CONFIGURACIÓN -----------------------------
ARCHIVO = "data/semg_simulado.csv"   # <- cambien por su archivo real
FS = 1000                            # frecuencia de muestreo (Hz)
VENTANA_MS = 200
PASO_MS = 100
SALIDA = Path("resultados")
# -------------------------------------------------------------------------


def main():
    SALIDA.mkdir(exist_ok=True)
    if not Path(ARCHIVO).exists():
        raise SystemExit(f"No encuentro {ARCHIVO}. Corre primero: python generar_datos_simulados.py")

    # 1. Cargar
    df = pd.read_csv(ARCHIVO)
    emg = df["emg"].to_numpy()
    lab = df["etiqueta"].to_numpy().astype(int)
    rep = df["repeticion"].to_numpy().astype(int)

    # 2. Filtrar
    emg_f = filtrar(emg, FS)

    # 3. Ventanas + características
    V, y, g = ventanear(emg_f, lab, rep, FS, VENTANA_MS, PASO_MS)
    X = matriz_caracteristicas(V, FS)
    print(f"Ventanas: {len(y)}  (reposo={np.sum(y==0)}, contracción={np.sum(y==1)})")
    pd.DataFrame(X, columns=NOMBRES_CARACTERISTICAS).assign(etiqueta=y, repeticion=g) \
      .to_csv(SALIDA / "caracteristicas.csv", index=False)

    # 4-5. Modelos con validación cruzada agrupada por repetición
    modelos = {
        "Regresión logística": LogisticRegression(max_iter=1000),
        "LDA": LinearDiscriminantAnalysis(),
        "SVM (RBF)": SVC(kernel="rbf"),
        "k-NN (k=5)": KNeighborsClassifier(5),
    }
    cv = GroupKFold(n_splits=5)
    resultados, predicciones = [], {}
    for nombre, modelo in modelos.items():
        pipe = make_pipeline(StandardScaler(), modelo)
        pred = cross_val_predict(pipe, X, y, groups=g, cv=cv)
        predicciones[nombre] = pred
        resultados.append({"modelo": nombre,
                           "accuracy": accuracy_score(y, pred),
                           "F1": f1_score(y, pred)})

    # 6. Línea base: umbral de RMS (media + 3 desviaciones del reposo),
    #    calculado con el mismo esquema de validación para que sea justo
    rms = X[:, 0]
    pred_umbral = np.zeros_like(y)
    for tr, te in cv.split(X, y, g):
        reposo = rms[tr][y[tr] == 0]
        umbral = reposo.mean() + 3 * reposo.std()
        pred_umbral[te] = (rms[te] > umbral).astype(int)
    predicciones["Umbral RMS"] = pred_umbral
    resultados.append({"modelo": "Umbral RMS (línea base)",
                       "accuracy": accuracy_score(y, pred_umbral),
                       "F1": f1_score(y, pred_umbral)})

    tabla = pd.DataFrame(resultados).sort_values("F1", ascending=False)
    tabla.to_csv(SALIDA / "comparacion_modelos.csv", index=False)
    print("\n" + tabla.to_string(index=False, float_format="%.3f"))

    # Gráficas
    graficar_senal(df["tiempo_s"].to_numpy(), emg_f, lab)
    graficar_matrices(y, predicciones)
    graficar_caracteristicas(X, y)

    # 7. Exportar LDA entrenado con TODOS los datos para usarlo en el ESP32
    exportar_para_esp32(X, y)
    print(f"\nListo. Revisa la carpeta '{SALIDA}/'")


def graficar_senal(t, emg_f, lab):
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.plot(t, emg_f, lw=0.4, color="#333")
    ax.fill_between(t, emg_f.min(), emg_f.max(), where=lab == 1,
                    color="tab:orange", alpha=0.2, label="contracción")
    ax.set(xlabel="Tiempo (s)", ylabel="sEMG filtrada", title="Señal y etiquetas")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(SALIDA / "senal.png", dpi=150); plt.close(fig)


def graficar_matrices(y, predicciones):
    fig, axs = plt.subplots(1, len(predicciones), figsize=(4 * len(predicciones), 3.6))
    for ax, (nombre, pred) in zip(axs, predicciones.items()):
        ConfusionMatrixDisplay(confusion_matrix(y, pred),
                               display_labels=["Reposo", "Contracción"]).plot(ax=ax, colorbar=False)
        ax.set_title(nombre, fontsize=10)
    fig.tight_layout(); fig.savefig(SALIDA / "matrices_confusion.png", dpi=150); plt.close(fig)


def graficar_caracteristicas(X, y):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for i, ax in enumerate(axs.flat):
        ax.boxplot([X[y == 0, i], X[y == 1, i]])
        ax.set_xticks([1, 2], ["Reposo", "Contracción"])
        ax.set_title(NOMBRES_CARACTERISTICAS[i])
    fig.suptitle("Características por clase"); fig.tight_layout()
    fig.savefig(SALIDA / "caracteristicas.png", dpi=150); plt.close(fig)


def exportar_para_esp32(X, y):
    """Guarda media, desviación y pesos del LDA. En el ESP32:
         z = (x - media) / desv ;  score = w·z + b ;  contracción si score > 0"""
    pipe = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()).fit(X, y)
    sc, lda = pipe.named_steps["standardscaler"], pipe.named_steps["lineardiscriminantanalysis"]
    datos = {"caracteristicas": NOMBRES_CARACTERISTICAS,
             "media": sc.mean_.tolist(), "desv": sc.scale_.tolist(),
             "pesos": lda.coef_[0].tolist(), "sesgo": float(lda.intercept_[0])}
    (SALIDA / "modelo_lda.json").write_text(json.dumps(datos, indent=2))

    fmt = lambda v: ", ".join(f"{x:.6f}f" for x in v)
    codigo = f"""// Modelo LDA generado por entrenar.py — pegar en el sketch del ESP32
const int N_FEAT = {len(NOMBRES_CARACTERISTICAS)};  // {', '.join(NOMBRES_CARACTERISTICAS)}
const float MEDIA[N_FEAT] = {{{fmt(sc.mean_)}}};
const float DESV[N_FEAT]  = {{{fmt(sc.scale_)}}};
const float PESOS[N_FEAT] = {{{fmt(lda.coef_[0])}}};
const float SESGO = {lda.intercept_[0]:.6f}f;

bool hayContraccion(const float feat[N_FEAT]) {{
  float score = SESGO;
  for (int i = 0; i < N_FEAT; i++) score += PESOS[i] * (feat[i] - MEDIA[i]) / DESV[i];
  return score > 0;
}}
"""
    (SALIDA / "modelo_lda.h").write_text(codigo)


if __name__ == "__main__":
    main()
