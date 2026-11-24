"""simuladores/macro/modelos/nivel_08/_gasto_nk.py — el multiplicador del gasto en el modelo nuevo keynesiano.

No es un modelo: son las ecuaciones de Christiano («The zero bound and fiscal policy», láminas de Christiano,
Eichenbaum y Rebelo, 2011) que usan m60, m70, m91 y m95:
  IS       Ŷ + [γ(1−σ) − 1]gĜ = Ŷ(+1) + [γ(1−σ) − 1]gĜ(+1) − (1−g)[β·dR − π(+1)]                (lámina 33)
  Phillips π = β·π(+1) + κ[(1/(1−g) + N/(1−N))Ŷ − (g/(1−g))Ĝ]
  regla    β·dR = φ1·π + φ2·Ŷ, sin inercia (ρR = 0, k = l = 0)
Tiempos normales: Ŷ = A·Ĝ y π = B·Ĝ con Ĝ = ρ·Ĝ(−1), y el multiplicador dY/dG = A/g.
Límite inferior: la tasa no responde y la situación dura con probabilidad p (láminas 50-52); sale de las mismas dos
ecuaciones con dR = 0 y ρ = p. Con la calibración de la lámina 39 (κ = 0,03; γ = 0,28571; N = 1/3) el multiplicador es
1,05, como con la de la 38 (κ = 0,035; γ = N = 0,23), y con la de la 53, 3,7.

Procedencia: Calibre 4349, láminas 33, 38, 39 y 50-53.
"""

GAMMA, N, G = 0.28571, 1 / 3, 0.2          # láminas 39 y 53


def _coeficientes(sigma, g):
    return (GAMMA * (1 - sigma) - 1) * g, 1 / (1 - g) + N / (1 - N)


def residuos(sigma, kappa, beta, phi1, phi2, rho, A, B, g=G):
    """Lo que falta para que Ŷ = A·Ĝ y π = B·Ĝ cumplan las tres ecuaciones de la lámina 33 (sin despejar nada)."""
    z, s = _coeficientes(sigma, g)
    Y, pi, G0 = A, B, 1.0
    Y1, pi1, G1 = A * rho, B * rho, rho                      # período siguiente
    dR = (phi1 * pi + phi2 * Y) / beta                       # regla con ρR = 0 y k = l = 0
    r_is = Y + z * G0 - (Y1 + z * G1 - (1 - g) * (beta * dR - pi1))
    r_pc = pi - (beta * pi1 + kappa * (s * Y - g / (1 - g) * G0))
    return r_is, r_pc


def normal(sigma, kappa, beta, phi1, phi2, rho, g=G):
    """(dY/dG, dπ/dĜ) con la regla activa: coeficientes indeterminados de la lámina 35 con ρR = 0."""
    z, s = _coeficientes(sigma, g)
    # π = B·Ĝ:  B(1 − βρ) = κ(s·A − g/(1−g));   IS: (1−ρ)(A + z) = −(1−g)[φ1·B + φ2·A − ρ·B]
    q = kappa / (1 - beta * rho)
    izq = (1 - rho) + (1 - g) * (phi2 + (phi1 - rho) * q * s)
    A = (-(1 - rho) * z + (1 - g) * (phi1 - rho) * q * g / (1 - g)) / izq
    return A / g, q * (s * A - g / (1 - g))


def limite(sigma, kappa, beta, p, g=G):
    """(dY/dG, dπ/dĜ) con la tasa en cero mientras dure la situación (probabilidad p): láminas 51 y 52."""
    z, s = _coeficientes(sigma, g)
    w = p * (1 - g) / (1 - p)
    B = kappa * (-s * z - g / (1 - g)) / (1 - beta * p - kappa * s * w)
    return (-z + w * B) / g, B


def existe(kappa, beta, p, g=G):
    """¿La solución en el límite es válida (denominador positivo de la lámina 52)?"""
    s = 1 / (1 - g) + N / (1 - N)
    return 1 - beta * p - kappa * s * p * (1 - g) / (1 - p) > 0
