"""simuladores/estadistica/modelos/_marcas.py — nubes de puntos de varias clases hechas con las líneas del motor (solo numpy).

El motor dibuja una nube de un solo color; aquí cada clase es una línea con su marca (+, x, rombo, círculo), y las partes van
separadas por nan. `ancho` y `alto` son los de los ejes: una marca mide el 1,4% del ancho.
"""

import numpy as np

_T = np.linspace(0, 2 * np.pi, 13)
_FORMAS = {
    "+": (np.array([-1, 1, np.nan, 0, 0]), np.array([0, 0, np.nan, -1, 1])),
    "x": (np.array([-.75, .75, np.nan, -.75, .75]), np.array([-.75, .75, np.nan, .75, -.75])),
    "d": (np.array([-1, 0, 1, 0, -1.]), np.array([0, 1, 0, -1, 0.])),
    "o": (np.cos(_T), np.sin(_T)),
}


def marcas(x, y, forma, ancho, alto, tam=1.0):
    """(x, y) de la línea que dibuja una marca de la forma pedida en cada punto (nan si no hay ninguno)."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    if not len(x):
        return np.array([np.nan]), np.array([np.nan])
    fx, fy = _FORMAS[forma]
    k = 0.007 * tam
    cx = np.column_stack([x[:, None] + k * ancho * fx, np.full(len(x), np.nan)])
    cy = np.column_stack([y[:, None] + k * alto * 1.5 * fy, np.full(len(y), np.nan)])
    return cx.ravel()[:-1], cy.ravel()[:-1]


def unir(*partes):
    """Varias líneas en una, separadas por nan."""
    xs, ys = [], []
    for x, y in partes:
        xs += [np.asarray(x, float), [np.nan]]
        ys += [np.asarray(y, float), [np.nan]]
    return np.concatenate(xs[:-1]), np.concatenate(ys[:-1])
