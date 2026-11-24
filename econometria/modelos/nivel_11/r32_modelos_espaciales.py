"""simuladores/econometria/modelos/nivel_11/r32_modelos_espaciales.py — SAR, SEM y SDM: efectos directos e indirectos (sección XI).

Modelo general de Quintana y Mendoza (Econometría aplicada utilizando R, p. 360):
  y = ρWy + βx + θWx + ε,   ε = λWε + u
con los casos SAR (θ = λ = 0), SEM (ρ = θ = 0) y Durbin espacial, SDM (λ = 0). W es la contigüidad (torre o reina) de un tablero
de ajedrez, estandarizada por filas. El efecto de x_j sobre y_i es el elemento ij de
  S(W) = (I − ρW)⁻¹(βI + θW)
y sus medias dan el efecto directo (diagonal), el total (suma) y el indirecto (la diferencia). Se estima por MCO y, el SDM, por
máxima verosimilitud concentrada en ρ.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_SIGMA = 0.94                                  # desviación del error estimada en la obra (modelos del empleo municipal)
_MALLA = np.linspace(-0.95, 0.98, 387)


@lru_cache(maxsize=16)
def _tablero(L, tipo):
    """(W estandarizada por filas, orden de vecindad de cada casilla respecto del centro, valores propios de W)."""
    n = L * L
    f, c = np.divmod(np.arange(n), L)
    df, dc = np.abs(f[:, None] - f[None, :]), np.abs(c[:, None] - c[None, :])
    A = ((df + dc == 1) if tipo == 1 else (np.maximum(df, dc) == 1)).astype(float)
    g = A.sum(1)
    k = n // 2
    orden = df[k] + dc[k] if tipo == 1 else np.maximum(df[k], dc[k])
    w = np.linalg.eigvalsh(A / np.sqrt(g[:, None] * g[None, :]))
    return A / g[:, None], orden, w


def _efectos(W, rho, beta, theta):
    """S(W): fila i, columna j, efecto de x_j sobre y_i."""
    I = np.eye(len(W))
    return np.linalg.solve(I - rho * W, beta * I + theta * W)


def _resumen(S):
    """(directo, indirecto, total) medios de LeSage y Pace."""
    n = len(S)
    directo, total = float(np.trace(S)) / n, float(S.sum()) / n
    return directo, total - directo, total


def _simular(W, p, R, semilla):
    """x (n) fija y R vectores y."""
    rng = np.random.default_rng(semilla)
    n = len(W)
    I = np.eye(n)
    x = rng.standard_normal(n)
    u = _SIGMA * rng.standard_normal((n, R))
    e = np.linalg.solve(I - p["lam"] * W, u)
    return x, np.linalg.solve(I - p["rho"] * W, (p["beta"] * x + p["theta"] * (W @ x))[:, None] + e)


def _mv_sdm(x, y, W, w):
    """(ρ̂, β̂, θ̂) del SDM por máxima verosimilitud: lnL(ρ) = κ + ln|I − ρW| − (n/2)·ln S(ρ)."""
    n = len(x)
    Z = np.column_stack([np.ones(n), x, W @ x])
    P = np.linalg.solve(Z.T @ Z, Z.T)
    d0, dd = P @ y, P @ (W @ y)
    e0, ed = y - Z @ d0, W @ y - Z @ dd
    a, b, c = (e0 ** 2).sum(0), (e0 * ed).sum(0), (ed ** 2).sum(0)
    r = _MALLA[:, None]
    ld = np.log(1 - r * w[None, :]).sum(1)[:, None]
    L = ld - n / 2 * np.log(a - 2 * r * b + r ** 2 * c)
    i = np.clip(np.argmax(L, axis=0), 1, len(_MALLA) - 2)
    k = np.arange(y.shape[1])
    f0, f1, f2 = L[i - 1, k], L[i, k], L[i + 1, k]
    rho = _MALLA[i] + 0.5 * (f0 - f2) / (f0 - 2 * f1 + f2) * (_MALLA[1] - _MALLA[0])
    d = d0 - rho * dd
    return rho, d[1], d[2]


@lru_cache(maxsize=64)
def _montecarlo(L, tipo, rho, lam, beta, theta, R=60):
    W, _o, w = _tablero(L, tipo)
    x, y = _simular(W, dict(rho=rho, lam=lam, beta=beta, theta=theta), R, _mc.SEMILLA + 32)
    mco = (x - x.mean()) @ y / float(np.sum((x - x.mean()) ** 2))
    r, b, t = _mv_sdm(x, y, W, w)
    return tuple(float(np.mean(v)) for v in (mco, r, b, t))


def _de(p):
    L, tipo = int(round(p["lado"])), int(round(p["vecinos"]))
    W, orden, w = _tablero(L, tipo)
    return L, tipo, W, orden, w, _efectos(W, p["rho"], p["beta"], p["theta"])


def _por_orden(M, orden):
    """Suma de la columna de la casilla central sobre las regiones de cada orden de vecindad."""
    k = len(orden) // 2
    return np.array([M[orden == d, k].sum() for d in range(int(orden.max()) + 1)])


def _resultados(p):
    L, tipo, W, orden, w, S = _de(p)
    d, i, t = _resumen(S)
    m = _montecarlo(L, tipo, float(p["rho"]), float(p["lam"]), float(p["beta"]), float(p["theta"]))
    return {"efecto directo": d, "efecto indirecto": i, "efecto total": t, "efecto en todas las contiguas al centro": float(_por_orden(S, orden)[1]),
            "MCO de y en x (media)": m[0], "SDM por MV: ρ (media)": m[1], "SDM por MV: β (media)": m[2], "SDM por MV: θ (media)": m[3]}


def _curvas(p):
    L, tipo, W, orden, w, S = _de(p)
    I = np.eye(len(W))
    d = np.arange(int(orden.max()) + 1.0)
    choque = np.linalg.solve(I - p["rho"] * W, np.linalg.solve(I - p["lam"] * W, I))
    di, ind, tot = _resumen(S)
    r = _resultados(p)
    return {"lineas": {"cambio de x: modelo completo": (d, _por_orden(S, orden), config.AZUL2),
                       "cambio de x: sin rezago de x": (d, _por_orden(_efectos(W, p["rho"], p["beta"], 0.0), orden), config.VERDE),
                       "cambio de x: solo error espacial": (d, np.where(d == 0, p["beta"], 0.0), config.GRIS),
                       "choque en el error": (d, _por_orden(choque, orden), config.DORADO)},
            "anotacion": (f"directo {di:.2f}; indirecto {ind:.2f}; total {tot:.2f}\n"
                          f"MCO {r['MCO de y en x (media)']:.2f}\n"
                          f"MV: $\\rho$ = {r['SDM por MV: ρ (media)']:.2f}, $\\beta$ = {r['SDM por MV: β (media)']:.2f}, $\\theta$ = {r['SDM por MV: θ (media)']:.2f}")}


def _ecuaciones_calibradas(p):
    L, tipo, W, orden, w, S = _de(p)
    d, i, t = _resumen(S)
    return [f"y = {p['rho']:.2f}\\,Wy {p['beta']:+.2f}\\,x {p['theta']:+.2f}\\,Wx + \\varepsilon, \\quad \\varepsilon = {p['lam']:.2f}\\,W\\varepsilon + u",
            f"total = \\frac{{{p['beta']:.2f} {p['theta']:+.2f}}}{{1 {-p['rho']:+.2f}}} = {t:.3f}",
            f"directo = {d:.3f}, \\quad indirecto = {t:.3f} {-d:+.3f} = {i:.3f}"]


_P0 = {"rho": 0.65, "theta": 0.5, "beta": 1.05, "lam": 0.0, "lado": 9.0, "vecinos": 2.0}


def _v_publicados():
    """Efectos totales publicados (Quintana y Mendoza, p. 151): SAR y SDM de la convergencia entre zonas metropolitanas."""
    W, _o, _w = _tablero(9, 2)
    peor, det = 0.0, []
    for rho, b, th, tot in ((0.1163, -2.7329, 0.0, -3.093), (0.1163, 5.8542, 0.0, 6.625), (0.2142, -3.02892, 1.67052, -1.729), (0.2142, 6.45467, -3.74775, 3.445)):
        t = _resumen(_efectos(W, rho, b, th))[2]
        peor = max(peor, abs(t - tot))
        det.append(f"{t:.3f}/{tot:.3f}")
    return peor < 1.5e-3, "total calculado/publicado: " + ", ".join(det)


def _v_perturbacion():
    """S(W) contra el cambio de y al mover x en una sola región, y contra la serie de potencias βρ^νW^ν (7.4)."""
    W, _o, _w = _tablero(7, 1)
    n, k = len(W), 10
    S = _efectos(W, 0.6, 1.2, -0.4)
    x = np.random.default_rng(321).standard_normal(n)
    A = np.eye(n) - 0.6 * W
    f = lambda v: np.linalg.solve(A, 1.2 * v - 0.4 * (W @ v))                        # noqa: E731
    e = np.zeros(n)
    e[k] = 1.0
    a = float(np.abs(f(x + e) - f(x) - S[:, k]).max())
    V, P = np.zeros((n, n)), np.eye(n)
    for v in range(120):
        V += 0.6 ** v * 1.2 * P
        P = P @ W
    b = float(np.abs(V - _efectos(W, 0.6, 1.2, 0.0)).max())
    return a < 1e-12 and b < 1e-10, f"una región: {a:.1e}; serie de potencias: {b:.1e}"


def _v_verosimilitud():
    """El máximo concentrado, contra la verosimilitud completa evaluada en una malla fina con el determinante numérico."""
    W, _o, w = _tablero(7, 2)
    n = len(W)
    x, y = _simular(W, dict(rho=0.5, lam=0.0, beta=1.0, theta=0.3), 3, 322)
    r, b, t = _mv_sdm(x, y, W, w)
    Z = np.column_stack([np.ones(n), x, W @ x])
    peor = 0.0
    for k in range(3):
        mejor = (-np.inf, 0.0)
        for rho in np.arange(r[k] - 0.02, r[k] + 0.02, 0.0005):
            A = np.eye(n) - rho * W
            d = np.linalg.lstsq(Z, A @ y[:, k], rcond=None)[0]
            e = A @ y[:, k] - Z @ d
            L = np.linalg.slogdet(A)[1] - n / 2 * math.log(e @ e)
            mejor = max(mejor, (L, rho))
        peor = max(peor, abs(mejor[1] - r[k]))
    return peor < 1.5e-3, f"tres muestras, diferencia máxima en ρ: {peor:.4f}"


def _v_error_durbin():
    """Con error espacial puro, el SDM halla ρ ≈ λ y θ ≈ −βλ y MCO es insesgado; con rezago espacial, MCO se desvía de β."""
    R = 300
    W, _o, w = _tablero(13, 2)
    x, y = _simular(W, dict(rho=0.0, lam=0.7, beta=1.5, theta=0.0), R, 323)
    r, b, t = (float(np.mean(v)) for v in _mv_sdm(x, y, W, w))
    xc = x - x.mean()
    mco = xc @ y / (xc @ xc)
    z = abs(mco.mean() - 1.5) / (mco.std() / math.sqrt(R))
    x2, y2 = _simular(W, dict(rho=0.7, lam=0.0, beta=1.5, theta=0.0), R, 324)
    m2 = (x2 - x2.mean()) @ y2 / float(np.sum((x2 - x2.mean()) ** 2))
    z2 = abs(m2.mean() - 1.5) / (m2.std() / math.sqrt(R))
    return abs(r - 0.7) < 0.07 and abs(t + 1.5 * 0.7) < 0.15 and abs(b - 1.5) < 0.05 and z < 4 and z2 > 4, \
        f"SDM: ρ = {r:.3f} (0,70), θ = {t:.3f} (−1,05); MCO con error espacial {mco.mean():.3f} (|z| {z:.1f}), con rezago {m2.mean():.3f} (|z| {z2:.1f})"


# La capa de texto del PDF de la obra 476 usa una codificación propia (la hoja impresa se lee bien): el pasaje se cita como sale del PDF.
_F_S = Fuente(476, "140", 160, "*QM 2bi 2bT2+B}++BƦM b2 Tm2/2 p2` [m2 H /2`Bp/ /2",
              "la matriz S(W) de efectos entre regiones")
_F_M = Fuente(476, "141", 161, "T`QK2/BQ /2 H bmK TQ` +QHmKMb /2 H Ki`Bx",
              "las medias de LeSage y Pace: directo, total e indirecto")
_F_G = Fuente(419, "360", 360, "El modelo general planteado es", "el modelo general y sus casos")

MODELO = Modelo(
    id="r32", nivel=11, nombre="Modelos espaciales: el efecto que cruza la frontera",
    xlabel="Orden de vecindad (0 = la propia región)", ylabel="Efecto sumado sobre las regiones de ese orden",
    parametros=[
        Parametro("rho", _P0["rho"], -0.5, 0.9, 0.05, "Rezago espacial de y, ρ", grupo="modelo", unidad="—",
                  definicion="cuánto influye en una región el promedio de lo que pasa en sus vecinas"),
        Parametro("theta", _P0["theta"], -2, 2, 0.05, "Rezago espacial de x, θ", grupo="modelo", unidad="u. de y",
                  definicion="efecto directo de la x de las vecinas; con 0 queda el SAR"),
        Parametro("beta", _P0["beta"], -2, 3, 0.05, "Efecto de la propia x, β", grupo="modelo", unidad="u. de y",
                  definicion="efecto inicial de x sobre y en la misma región"),
        Parametro("lam", _P0["lam"], -0.5, 0.9, 0.05, "Dependencia espacial del error, λ", grupo="modelo", unidad="—",
                  definicion="cuánto se contagian los choques no observados; solo, es el SEM"),
        Parametro("lado", _P0["lado"], 5, 13, 2, "Lado del tablero", grupo="territorio", unidad="regiones",
                  definicion="las regiones son las casillas de un tablero cuadrado de este lado"),
        Parametro("vecinos", _P0["vecinos"], 1, 2, 1, "Vecindad: 1 torre, 2 reina", grupo="territorio", unidad="tipo",
                  definicion="torre: comparten un lado; reina: comparten un lado o un vértice"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si lo que pasa en una región depende de lo que pasa en las vecinas, ¿cuánto del efecto de una política se queda en casa y "
                 "cuánto se derrama?",
        contexto="Anselin (1988) ordenó la econometría espacial. LeSage y Pace (2009) mostraron que el coeficiente de un modelo con rezago "
                 "espacial no es su efecto: hay que resumir una matriz entera en un efecto directo y otro indirecto.",
        autores="Anselin (1988); LeSage y Pace (2009); exposición de Quintana y Mendoza, y de Croissant y Millo.",
        supuestos=["Regiones en un tablero regular; vecindad de torre o reina.", "W conocida, con filas que suman uno.",
                   "x sin dependencia espacial propia; errores u normales de varianza constante.", "La máxima verosimilitud que se muestra es la del SDM."],
        variables=[("y, S(W)", "variable explicada y matriz de efectos — endógenas"), ("\\rho, \\theta, \\beta, \\lambda", "el modelo — exógenos"),
                   ("W", "quién es vecino de quién — exógena")],
        ecuaciones=[
            Ecuacion("y = \\rho W_1y + \\beta X + \\theta W_2X + \\varepsilon, \\quad \\varepsilon = \\lambda W_3\\varepsilon + u", "modelo general",
                     "con θ = λ = 0 es el SAR; con ρ = θ = 0, el SEM; con λ = 0, el Durbin espacial", _F_G, "s. n.", relacion="literal",
                     notacion="sin el subíndice i; aquí W₁ = W₂ = W₃ = W"),
            Ecuacion("W Y = \\sum_{j=1}^N w_{ij}\\,y_j", "rezago espacial", "el promedio ponderado de los vecinos",
                     Fuente(419, "346", 346, "se puede leer como una media ponderada de los valores vecinos"), "s. n.", relacion="literal"),
            Ecuacion("S(W) = (I - \\rho W)^{-1}(\\beta I + \\theta W)", "matriz de efectos", "la casilla ij es el efecto de x en la región j sobre y en la región i",
                     _F_S, "s. n.", relacion="literal", notacion="un solo regresor: S_r → S; V(W) sustituida"),
            Ecuacion("directo = \\frac{tr(S(W))}{n}, \\quad total = \\frac{i_n'S(W)i_n}{n}, \\quad indirecto = total - directo", "efectos medios",
                     "la diagonal es lo que se queda; el resto, lo que se derrama", _F_M, "s. n.", relacion="literal",
                     notacion="M̄(r)directo, M̄(r)total y M̄(r)indirecto → directo, total e indirecto; un solo regresor: S_r → S"),
            Ecuacion("\\ln L(\\rho) = \\kappa + \\ln|I_n - \\rho W| - \\frac{n}{2}\\ln S(\\rho), \\quad S(\\rho) = e_0'e_0 - 2\\rho e_0'e_d + \\rho^2e_d'e_d", "verosimilitud concentrada",
                     "basta buscar en un solo parámetro; lo demás sale por mínimos cuadrados",
                     Fuente(419, "365", 365, "La función de log-verosimilitud concentrada en los valores de"), "s. n.", relacion="literal"),
            Ecuacion("y = \\lambda Wy + \\beta X + \\theta WX + u, \\quad \\theta = -\\beta\\lambda", "el SEM dentro del SDM", "un error espacial se ve como un Durbin con una restricción",
                     Fuente(419, "362", 362, "De la primera ecuación despejar los errores y sustituir en la segunda"), "s. n.", relacion="literal",
                     notacion="W₃ → W; sin el subíndice i"),
        ],
        derivacion=["(I - \\rho W)\\,y = \\beta x + \\theta Wx + \\varepsilon \\Rightarrow y = (I - \\rho W)^{-1}(\\beta I + \\theta W)\\,x + (I - \\rho W)^{-1}\\varepsilon",
                    "(I - \\rho W)^{-1} = I + \\rho W + \\rho^2W^2 + \\ldots",
                    "W\\,i_n = i_n \\Rightarrow total = \\frac{\\beta + \\theta}{1 - \\rho}",
                    "\\rho = \\theta = 0 \\Rightarrow S(W) = \\beta I: \\; directo = total = \\beta, \\; indirecto = 0",
                    "\\varepsilon = (I - \\lambda W)^{-1}u \\Rightarrow \\frac{\\partial y}{\\partial u} = (I - \\rho W)^{-1}(I - \\lambda W)^{-1}"],
        intuicion="Una carretera en una región mueve su producto, eso mueve el de las vecinas, y estas devuelven parte del impulso. El coeficiente "
                  "β es solo la primera ronda. En el SEM no hay rondas de x: lo que se contagia son los choques no observados.",
        equilibrio="Con filas que suman uno, el efecto total es (β + θ)/(1 − ρ) en cualquier mapa; cómo se reparte entre directo e indirecto sí "
                   "depende del mapa.",
        limitaciones=["W se supone, no se estima: cambiar de vecindad cambia el reparto.", "Con rezago y error espacial a la vez, la verosimilitud del SDM no es la correcta.",
                      "Los efectos se miden desde la casilla central; las del borde tienen menos vecinas.",
                      "Con 81 regiones la máxima verosimilitud subestima algo ρ; el sesgo baja en un tablero mayor.",
                      "β, θ, ρ y el error están redondeados de los modelos de empleo municipal de la obra; el tablero es ilustrativo."],
        evolucion="Es la dependencia del error de r14 llevada del tiempo al mapa, y la simultaneidad de r15 entre regiones.",
        fuentes=[_F_G, _F_S, _F_M, Fuente(419, "381", 381, "Otra alternativa es modelo durbin de rezago espacial", "los coeficientes del SDM con que se calibra"),
                 Fuente(2083, "256", 277, "In fact, an omitted spatial lag renders the estimator inconsistent", "qué pasa al omitir cada dependencia")],
        graficos=[FuenteGrafica("deriva", _F_S, "s. n.", "el orden de vecindad en el horizontal y el efecto sobre y, sumado, en el vertical",
                                "la columna de la región central de S(W), sumada por orden de vecindad, con todos los parámetros, con θ = 0 (SAR) y con "
                                "ρ = θ = 0 (SEM), y la de (I − ρW)⁻¹(I − λW)⁻¹ para un choque del error", busqueda=[476, 419, 2083, 955, 425, 1635])],
    ),
    escenarios=[
        Escenario("sar", "solo rezago espacial, con los coeficientes del SAR de la obra (ρ = 0,67; β = 1,33; θ = 0)", {"rho": 0.67, "beta": 1.33, "theta": 0.0},
                  "El efecto decae suavemente con la distancia y el total triplica a β. MCO se parece al efecto directo y no dice nada del que se derrama.",
                  cadena=["↑x en una región", "↑y propia", "↑y de las vecinas", "vuelve parte del impulso", "total = β/(1 − ρ)"],
                  fuente=Fuente(419, "376", 376, "resultados del modelo muestran los siguientes resultados: el parámetro rho de")),
        Escenario("sem", "solo error espacial (λ = 0,70; β = 1,65; ρ = θ = 0)", {"rho": 0.0, "theta": 0.0, "lam": 0.7, "beta": 1.65},
                  "El efecto de x se queda en casa: no hay indirecto. Lo que se propaga es el choque del error. MCO es insesgado, y el SDM lo reconoce: ρ ≈ λ y θ ≈ −βλ.",
                  cadena=["ρ = θ = 0", "S(W) = βI", "indirecto = 0", "el choque del error sí se propaga", "θ = −βλ en el SDM"],
                  fuente=Fuente(2083, "256", 277, "omitted spatial process in the error merely results in ineﬃciency and invalid inference")),
        Escenario("derrame_negativo", "lo que gana una región se lo quita a las vecinas (θ = −1)", {"theta": -1.0},
                  "El efecto sobre las vecinas es negativo y el total casi se anula aunque β sea positivo: mirar solo β engaña.",
                  cadena=["θ < 0", "↓y de las vecinas", "indirecto < 0", "total cerca de 0"],
                  fuente=Fuente(476, "151", 171, "iB2M2 272+iQ /B`2+iQ Kmv 7pQ`#H2 T2`Q mM 272+iQ BM/B`2+iQ M2;iBpQ")),
        Escenario("oportunismo", "cada región se esfuerza menos cuando sus vecinas lo hacen más (ρ = −0,5)", {"rho": -0.5},
                  "El impulso vuelve con el signo cambiado: las vecinas reaccionan en contra y el efecto total es menor que β + θ.",
                  cadena=["ρ < 0", "↑y propia", "las vecinas se aprovechan y bajan", "total = (β + θ)/(1 − ρ) < β + θ"],
                  fuente=Fuente(2083, "253", 274, "A negative spatial lag can instead be")),
        Escenario("torre", "vecindad de torre en vez de reina", {"vecinos": 1.0},
                  "Cada región tiene menos vecinas y pesa más sobre cada una: el efecto directo sube y el indirecto baja en lo mismo. El total no cambia.",
                  cadena=["menos vecinas", "más peso cada una", "↑ directo", "total igual"],
                  fuente=Fuente(476, "141", 161, "GQb BKT+iQb /2T2M/2M /2 Hb bB;mB2Mi2b +QM/B+BQM2b")),
    ],
    verificaciones=[
        Verificacion("efectos totales publicados", _v_publicados),
        Verificacion("S(W) por perturbación y por potencias", _v_perturbacion),
        Verificacion("verosimilitud concentrada contra la completa", _v_verosimilitud),
        Verificacion("SEM dentro del SDM; sesgo de MCO", _v_error_durbin),
    ],
)
