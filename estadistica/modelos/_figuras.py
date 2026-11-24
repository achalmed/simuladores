"""simuladores/estadistica/modelos/_figuras.py — figuras de los libros hechas con las líneas del motor (solo numpy).

El motor dibuja líneas; aquí se arma con ellas lo que los libros dibujan de otro modo: el contorno de un histograma, los
bastones de una masa de probabilidad, la función de distribución empírica, la nube de puntos y el diagrama de caja. Las
partes sueltas van separadas por nan.
"""

import numpy as np

_CORTE = [np.nan]


def histograma(datos, lo, hi, clases=40, total=None):
    """Contorno del histograma de densidad (o, con `total`, de frecuencia relativa por clase)."""
    c, b = np.histogram(datos, bins=clases, range=(lo, hi))
    h = c / (len(datos) * (b[1] - b[0])) if total is None else c / total
    return np.repeat(b, 2), np.concatenate([[0.0], np.repeat(h, 2), [0.0]])


def barras(x, alto, ancho=1.0):
    """Contorno de barras contiguas centradas en los enteros x (la masa de una variable discreta)."""
    b = np.append(np.asarray(x, float) - ancho / 2, x[-1] + ancho / 2)
    return np.repeat(b, 2), np.concatenate([[0.0], np.repeat(alto, 2), [0.0]])


def bastones(x, alto):
    """Un bastón vertical por valor."""
    x, alto = np.asarray(x, float), np.asarray(alto, float)
    n = np.full_like(x, np.nan)
    return np.column_stack([x, x, n]).ravel(), np.column_stack([np.zeros_like(alto), alto, n]).ravel()


def verticales(xs, altos):
    """Segmentos verticales desde 0 (límites, valores críticos)."""
    return bastones(xs, altos)


def horizontales(x0, x1, y):
    """Un segmento horizontal por fila."""
    x0, x1, y = (np.asarray(v, float) for v in (x0, x1, y))
    n = np.full_like(y, np.nan)
    return np.column_stack([x0, x1, n]).ravel(), np.column_stack([y, y, n]).ravel()


def nube(x, y, ancho_eje):
    """Nube de puntos: un trazo mínimo por punto (el 0,5% del ancho del eje)."""
    d = 0.0025 * ancho_eje
    return horizontales(np.asarray(x) - d, np.asarray(x) + d, y)


def caja(x, altura=1.0, grosor=0.5, k=1.5, limites=False):
    """(x, y) del diagrama de caja de `x` a la altura dada: caja Q1-Q3, mediana y bigotes hasta el último dato dentro de
    Q1 − k·RIC y Q3 + k·RIC; los que quedan fuera, con un aspa. Con `limites`, además las dos vallas."""
    x = np.sort(np.asarray(x, float))
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    dentro, fuera = x[(x >= lo) & (x <= hi)], x[(x < lo) | (x > hi)]
    a, b = altura - grosor / 2, altura + grosor / 2
    px = [q1, q3, q3, q1, q1, np.nan, q2, q2, np.nan, dentro[0], q1, np.nan, q3, dentro[-1], np.nan]
    py = [a, a, b, b, a, np.nan, a, b, np.nan, altura, altura, np.nan, altura, altura, np.nan]
    if len(fuera):
        dx, dy = 0.006 * (x[-1] - x[0]), grosor / 14
        for f in np.unique(fuera):
            px += [f - dx, f + dx, np.nan, f - dx, f + dx, np.nan]
            py += [altura - dy, altura + dy, np.nan, altura + dy, altura - dy, np.nan]
    if limites:
        px += [lo, lo, np.nan, hi, hi]
        py += [a - grosor / 3, b + grosor / 3, np.nan, a - grosor / 3, b + grosor / 3]
    return np.array(px), np.array(py)
