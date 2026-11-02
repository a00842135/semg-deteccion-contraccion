# Detección de contracción muscular con sEMG (Machine Learning)

Clasificación binaria: cada ventana corta de señal sEMG se clasifica como **reposo (0)** o **contracción (1)**.

## Cómo correrlo (Windows, VS Code)

1. Abre esta carpeta en VS Code.
2. Abre la terminal: menú **Terminal → New Terminal**.
3. Instala las librerías (solo la primera vez):
   ```
   pip install -r requirements.txt
   ```
4. Genera datos de prueba (simulados):
   ```
   python generar_datos_simulados.py
   ```
5. Entrena y evalúa:
   ```
   python entrenar.py
   ```
6. Revisa la carpeta `resultados/`: gráficas, tabla de comparación y el modelo para el ESP32.

## Archivos

| Archivo | Qué hace |
|---|---|
| `features.py` | Filtro (20–450 Hz + notch 60 Hz), ventaneo y características (RMS, MAV, WL, ZC, SSC, frecuencia mediana) |
| `generar_datos_simulados.py` | Crea una señal falsa (5 s reposo / 5 s contracción) para probar el código |
| `entrenar.py` | Entrena 4 modelos, los compara contra un umbral de RMS y exporta el modelo |

## Usar datos reales

Graben con el ESP32 siguiendo el protocolo (reposo / contracción, varias repeticiones) y guarden un CSV con estas columnas:

```
tiempo_s, emg, etiqueta, repeticion
```

Luego cambien `ARCHIVO` y `FS` al inicio de `entrenar.py`.

## Validación

Las ventanas se traslapan, así que **no** se reparten al azar. Se usa `GroupKFold` por repetición: el modelo se prueba con repeticiones que nunca vio al entrenar.

## Salidas

- `senal.png`: señal filtrada con las zonas de contracción
- `caracteristicas.png`: cómo se separan las clases en cada característica
- `matrices_confusion.png`: matriz de confusión de cada modelo
- `comparacion_modelos.csv`: accuracy y F1
- `modelo_lda.h`: pesos del LDA listos para pegar en el sketch del ESP32
