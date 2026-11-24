"""simuladores/econometria/modelos/nivel_06/_gama.py — lo común de los dos ejemplos de la gama de Greene (r18 y r19).

El ingreso y la educación del ejemplo C.1 (Greene 2011, p. 1050: las 20 observaciones se imprimen en el cálculo de las
medias) y las funciones digama y trigama por recurrencia y serie asintótica, para escalares o vectores.
"""

import numpy as np

INGRESO = np.array([20.5, 31.5, 47.7, 26.2, 44.0, 8.28, 30.8, 17.2, 19.9, 9.96, 55.8, 25.2, 29.0, 85.5, 15.1, 28.5, 21.4, 17.7,
                    6.42, 84.9])
EDUCACION = np.array([12, 16, 18, 16, 12, 12, 16, 12, 10, 12, 16, 20, 12, 16, 10, 18, 16, 20, 12, 16], float)


def digama(x):
    """ψ(x) = d ln Γ(x)/dx: se sube 10 enteros por recurrencia y se aplica la serie."""
    x = np.asarray(x, float)
    s = -sum(1 / (x + k) for k in range(10))
    z = x + 10
    i = 1 / z ** 2
    return s + np.log(z) - 0.5 / z - i / 12 + i ** 2 / 120 - i ** 3 / 252


def trigama(x):
    """ψ′(x)."""
    x = np.asarray(x, float)
    s = sum(1 / (x + k) ** 2 for k in range(10))
    z = x + 10
    i = 1 / z ** 2
    return s + 1 / z + 0.5 * i + (1 / 6 - i / 30 + i ** 2 / 42 - i ** 3 / 30) * i / z
