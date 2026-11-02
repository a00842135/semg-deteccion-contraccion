"""
Funciones para preparar la señal sEMG:
  1. Filtrado (pasa-banda 20-450 Hz + notch 60 Hz)
  2. Ventaneo (cortar la señal en pedazos cortos)
  3. Características por ventana (RMS, MAV, WL, ZC, SSC, frecuencia mediana)
"""
import numpy as np
from scipy.signal import butter, iirnotch, filtfilt, welch

NOMBRES_CARACTERISTICAS = ["RMS", "MAV", "WL", "ZC", "SSC", "FMED"]


def filtrar(senal, fs, banda=(20, 450), notch=60):
    """Pasa-banda Butterworth de 4o orden + notch para la línea eléctrica."""
    nyq = fs / 2
    alto = min(banda[1], 0.95 * nyq)
    b, a = butter(4, [banda[0] / nyq, alto / nyq], btype="band")
    y = filtfilt(b, a, senal)
    if notch and notch < nyq:
        bn, an = iirnotch(notch / nyq, Q=30)
        y = filtfilt(bn, an, y)
    return y


def ventanear(senal, etiquetas, grupos, fs, ventana_ms=200, paso_ms=100):
    """Corta la señal en ventanas con traslape.
    A cada ventana le toca la etiqueta que más se repite dentro de ella
    (y el grupo/repetición al que pertenece)."""
    n = int(fs * ventana_ms / 1000)
    p = int(fs * paso_ms / 1000)
    X, y, g = [], [], []
    for ini in range(0, len(senal) - n + 1, p):
        fin = ini + n
        trozo_lab = etiquetas[ini:fin]
        # descartamos ventanas que quedan justo en la transición reposo/contracción
        frac = trozo_lab.mean()
        if 0.2 < frac < 0.8:
            continue
        X.append(senal[ini:fin])
        y.append(int(frac >= 0.5))
        g.append(np.bincount(grupos[ini:fin]).argmax())
    return np.array(X), np.array(y), np.array(g)


def caracteristicas(ventana, fs, umbral_zc=0.01):
    """Calcula las 6 características clásicas de EMG para UNA ventana."""
    x = ventana - ventana.mean()
    rms = np.sqrt(np.mean(x ** 2))
    mav = np.mean(np.abs(x))
    wl = np.sum(np.abs(np.diff(x)))
    # cruces por cero (con umbral para ignorar ruido)
    zc = np.sum((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= umbral_zc))
    # cambios de signo de la pendiente
    d1, d2 = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    ssc = np.sum((d1 * d2) >= umbral_zc ** 2)
    # frecuencia mediana
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), 128))
    acum = np.cumsum(pxx)
    fmed = f[np.searchsorted(acum, acum[-1] / 2)]
    return np.array([rms, mav, wl, zc, ssc, fmed])


def matriz_caracteristicas(ventanas, fs):
    return np.vstack([caracteristicas(v, fs) for v in ventanas])
