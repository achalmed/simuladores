"""simuladores/macro/modelos/nivel_08/_rbc.py — motor compartido del bloque RBC del nivel 8 (no es un modelo).

El modelo de ciclos reales log-linealizado de Romer (2011, cap. 5), resuelto por coeficientes indeterminados:
  C̃ = aCK·K̃ + aCA·Ã   (5.43)      L̃ = aLK·K̃ + aLA·Ã   (5.44)      K̃(t+1) = bKK·K̃ + bKA·Ã   (5.53)
  aCK + (ℓ*/(1−ℓ*) + α)·aLK = α   (5.48)      aCA + (ℓ*/(1−ℓ*) + α)·aLA = 1 − α   (5.49)
  Ỹ = α·K̃ + (1−α)(L̃ + Ã)   (5.54)          Ã = ρA·Ã(−1) + εA   (5.9)
Las restricciones que faltan salen, como dice la obra (p. 210), de log-linealizar la acumulación (5.2) y la ecuación
de Euler (5.23). Con la calibración de la p. 211 (α = 1/3, g = 0,5 %, n = 0,25 %, δ = 2,5 %, ρA = 0,95, (G/Y)* = 0,2,
r* = 1,5 % y ℓ* = 1/3) reproduce los coeficientes publicados: aLA = 0,35, aLK = −0,31, aCA = 0,38, aCK = 0,59,
bKA = 0,08 y bKK = 0,95. La elasticidad del trabajo η es (1 − ℓ*)/ℓ*: 2 en esa calibración.

Procedencia: Romer (2011, pp. 207-212), en la biblioteca (Calibre 378).
"""

import numpy as np

G, N = 0.005, 0.0025        # crecimiento de la tecnología y de la población, p. 211


def resolver(alpha_n, eta, rho, delta=0.025, rstar=0.015, g_y=0.2):
    """Coeficientes de las reglas (5.43), (5.44) y (5.53) y las participaciones C/Y e I/Y de la senda equilibrada."""
    alpha = 1 - alpha_n
    crece = np.exp(N + G)
    y_k = (rstar + delta) / alpha                                # r* = α·Y/K − δ, de (5.4)
    inv = crece - (1 - delta)                                    # I/K que sostiene el crecimiento, de (5.2)
    c_k = y_k * (1 - g_y) - inv
    m = 1 / eta + alpha                                          # ℓ*/(1−ℓ*) + α
    phi = (1 - alpha) * (rstar + delta) / (1 + rstar)            # efecto de Ã + L̃ − K̃ en 1 + r
    # bKK = (u0 − u1·aCK) y Euler: aCK = bKK·[aCK − φ(aLK − 1)], con aLK = (α − aCK)/m
    u0 = ((1 - delta) + y_k * (alpha + (1 - alpha) * alpha / m)) / crece
    u1 = (y_k * (1 - alpha) / m + c_k) / crece
    v0, v1 = -phi * (alpha / m - 1), 1 + phi / m
    a2, a1, a0 = -u1 * v1, u0 * v1 - u1 * v0 - 1, u0 * v0
    disc = np.sqrt(a1 * a1 - 4 * a2 * a0)
    aCK = max((-a1 + disc) / (2 * a2), (-a1 - disc) / (2 * a2))  # la raíz estable: aCK > 0, bKK < 1
    aLK = (alpha - aCK) / m
    bKK = u0 - u1 * aCK
    # Ã: aCA = bKA·[aCK − φ(aLK − 1)] + ρ·[aCA − φ(1 + aLA)], con aLA = (1 − α − aCA)/m
    z = aCK - phi * (aLK - 1)
    q0 = y_k * (1 - alpha) * (1 + (1 - alpha) / m) / crece
    q1 = (y_k * (1 - alpha) / m + c_k) / crece
    aCA = (q0 * z - rho * phi * (1 + (1 - alpha) / m)) / (1 + q1 * z - rho - rho * phi / m)
    aLA = (1 - alpha - aCA) / m
    bKA = q0 - q1 * aCA
    return {"aCK": aCK, "aCA": aCA, "aLK": aLK, "aLA": aLA, "bKK": bKK, "bKA": bKA, "alpha": alpha,
            "c_y": c_k / y_k, "i_y": inv / y_k, "phi": phi, "m": m}


def sendas(a, k0, s):
    """(y, l, c, i, k): respuestas log-lineales a la senda de tecnología `a` desde el capital k0, con s = resolver(…)."""
    k = np.empty(len(a))
    k[0] = k0
    for t in range(len(a) - 1):
        k[t + 1] = s["bKK"] * k[t] + s["bKA"] * a[t]
    l = s["aLK"] * k + s["aLA"] * a
    c = s["aCK"] * k + s["aCA"] * a
    y = s["alpha"] * k + (1 - s["alpha"]) * (l + a)
    i = (y - s["c_y"] * c) / s["i_y"]                            # Y = C + I + G con G en su senda
    return y, l, c, i, k
