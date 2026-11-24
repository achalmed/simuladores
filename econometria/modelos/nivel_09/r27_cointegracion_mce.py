"""simuladores/econometria/modelos/nivel_09/r27_cointegracion_mce.py — regresión espuria, cointegración y corrección de errores (sección IX).

Sistema de corrección de errores de Enders (6.9) y (6.10), con y la tasa corta y z la larga:
  Δy_t = α_S(z_{t−1} − βy_{t−1}) + ε_S      Δz_t = −α_L(z_{t−1} − βy_{t−1}) + ε_L
Con α_S = α_L = 0 son dos paseos aleatorios independientes: la regresión de z sobre y es espuria. Con algún ajuste, la
desviación z − βy es estacionaria (cointegración) y la recta de regresión es la relación de largo plazo. Se contrasta con
los residuos (Engle y Granger) y con el rango del sistema (Johansen).
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_EG, _TRAZA = -3.398, 19.96          # Enders: Engle-Granger (dos variables, T = 100) y traza (n − r = 2, constante en el vector), 5 %


def _series(n, aS, aL, beta, R, semilla):
    """(y, z) de R × (n + 1), con valores iniciales cero."""
    rng = np.random.default_rng(semilla)
    e1, e2 = rng.standard_normal((2, R, n))
    y, z = np.zeros((R, n + 1)), np.zeros((R, n + 1))
    if aS == 0 and aL == 0:
        np.cumsum(e1, axis=1, out=y[:, 1:])
        np.cumsum(e2, axis=1, out=z[:, 1:])
        return y, z
    for t in range(n):
        d = z[:, t] - beta * y[:, t]
        y[:, t + 1] = y[:, t] + aS * d + e1[:, t]
        z[:, t + 1] = z[:, t] - aL * d + e2[:, t]
    return y, z


def _regresion(y, z):
    """(b₀, b₁, residuos, R², t usual de b₁, DW) de z sobre y con constante, por réplica."""
    yc, zc = y - y.mean(axis=1, keepdims=True), z - z.mean(axis=1, keepdims=True)
    s = np.einsum("ij,ij->i", yc, yc)
    b1 = np.einsum("ij,ij->i", yc, zc) / s
    e = zc - b1[:, None] * yc
    sce, n = np.einsum("ij,ij->i", e, e), y.shape[1]
    de = np.diff(e, axis=1)
    return (z.mean(axis=1) - b1 * y.mean(axis=1), b1, e, 1 - sce / np.einsum("ij,ij->i", zc, zc),
            b1 / np.sqrt(sce / (n - 2) / s), np.einsum("ij,ij->i", de, de) / sce)


def _engle_granger(e):
    """t de a₁ en Δê_t = a₁ê_{t−1} + ε_t, sin constante (6.31)."""
    d, r = np.diff(e, axis=1), e[:, :-1]
    s = np.einsum("ij,ij->i", r, r)
    a = np.einsum("ij,ij->i", r, d) / s
    u = d - a[:, None] * r
    return a / np.sqrt(np.einsum("ij,ij->i", u, u) / (d.shape[1] - 1) / s)


def _mce(y, z, e):
    """(α_S, α_L) del modelo de corrección de errores con los residuos de la regresión de largo plazo (dos pasos)."""
    r = e[:, :-1] - e[:, :-1].mean(axis=1, keepdims=True)
    s = np.einsum("ij,ij->i", r, r)
    return np.einsum("ij,ij->i", r, np.diff(y, axis=1)) / s, -np.einsum("ij,ij->i", r, np.diff(z, axis=1)) / s


def _johansen(y, z):
    """Estadísticos de la traza y del máximo para r = 0, con la constante dentro del vector de cointegración y sin rezagos."""
    D = np.stack([np.diff(y, axis=1), np.diff(z, axis=1)], axis=1)
    X = np.stack([y[:, :-1], z[:, :-1], np.ones_like(y[:, :-1])], axis=1)
    T = D.shape[2]
    S00, S01, S11 = D @ D.transpose(0, 2, 1) / T, D @ X.transpose(0, 2, 1) / T, X @ X.transpose(0, 2, 1) / T
    M = np.linalg.solve(S00, S01 @ np.linalg.solve(S11, S01.transpose(0, 2, 1)))
    tr, de = M[:, 0, 0] + M[:, 1, 1], M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    l1 = np.minimum(0.5 * tr + np.sqrt(np.maximum(0.25 * tr ** 2 - de, 0)), 1 - 1e-12)
    return -T * np.log(np.maximum(1 - tr + de, 1e-300)), -T * np.log(1 - l1)


@lru_cache(maxsize=48)
def _simular(n, aS, aL, beta):
    R = _mc.reps(1000, n, 80_000, 400)
    y, z = _series(n, aS, aL, beta, R, _mc.SEMILLA + 27)
    b0, b1, e, r2, t, dw = _regresion(y, z)
    return {"y": y[0], "z": z[0], "b0": float(b0[0]), "b1": float(b1[0]), "r2": float(r2[0]), "t": float(t[0]), "dw": float(dw.mean()),
            "r2m": float(r2.mean()), "t%": 100 * float(np.mean(np.abs(t) > 1.96)), "eg%": 100 * float(np.mean(_engle_granger(e) < _EG)),
            "jo%": 100 * float(np.mean(_johansen(y, z)[0] > _TRAZA)), "sd": float(b1.std()), "mce": tuple(float(v.mean()) for v in _mce(y, z, e))}


def _sim(p):
    return _simular(int(round(p["n"])), float(p["aS"]), float(p["aL"]), float(p["beta"]))


def _resultados(p):
    s = _sim(p)
    return {"pendiente de esta muestra": s["b1"], "R² de esta muestra": s["r2"], "t usual de esta muestra": s["t"],
            "la t usual rechaza b₁ = 0 (%)": s["t%"], "Engle-Granger halla cointegración (%)": s["eg%"], "Johansen halla cointegración (%)": s["jo%"],
            "Durbin-Watson medio": s["dw"], "dispersión de la pendiente entre muestras": s["sd"], "α_S estimado (media)": s["mce"][0]}


def _curvas(p):
    s = _sim(p)
    y, z = s["y"], s["z"]
    r = np.array([y.min(), y.max()])
    lineas = {"recta de regresión de z sobre y": (r, s["b0"] + s["b1"] * r, config.ROJO)}
    if p["aS"] + p["aL"] > 0:
        lineas["equilibrio de largo plazo $z = \\beta y$"] = (r, p["beta"] * r, config.AZUL2)
    return {"lineas": lineas, "puntos": [(float(a), float(b), "") for a, b in zip(y, z)],
            "anotacion": (f"$b_1$ = {s['b1']:.2f},  $R^2$ = {s['r2']:.2f},  t = {s['t']:.1f}\n"
                          f"la t usual rechaza {s['t%']:.0f} % de las veces\n"
                          f"cointegración: Engle-Granger {s['eg%']:.0f} %;  Johansen {s['jo%']:.0f} %")}


def _ecuaciones_calibradas(p):
    s = _sim(p)
    return [f"\\Delta y_t = {p['aS']:.2f}\\,(z_{{t-1}} - {p['beta']:.2f}\\,y_{{t-1}}) + \\varepsilon_{{St}}",
            f"\\Delta z_t = -{p['aL']:.2f}\\,(z_{{t-1}} - {p['beta']:.2f}\\,y_{{t-1}}) + \\varepsilon_{{Lt}}",
            f"\\lambda_2 = 1 - {p['aL']:.2f} - {p['beta']:.2f} \\times {p['aS']:.2f} = {1 - p['aL'] - p['beta'] * p['aS']:.2f}",
            f"\\hat z_t = {s['b0']:.2f} + {s['b1']:.2f}\\,y_t, \\quad R^2 = {s['r2']:.2f}"]


_P0 = {"aS": 0.10, "aL": 0.20, "beta": 1.0, "n": 100.0}


def _v_espuria():
    """Granger y Newbold, según Enders: con paseos independientes se rechaza «aproximadamente el 75 %»; y crece con n."""
    r = []
    for n in (25, 50, 100, 400):
        y, z = _series(n, 0, 0, 1.0, 3000, 271)
        r.append(100 * float(np.mean(np.abs(_regresion(y[:, 1:], z[:, 1:])[4]) > 1.96)))
    return abs(r[2] - 75) < 4 and all(b > a for a, b in zip(r, r[1:])), "rechazo con n = 25, 50, 100, 400: " + ", ".join(f"{v:.0f} %" for v in r)


def _v_engle_granger():
    """Valor crítico de Enders para dos variables y T = 100: −3,398 al 5 % (error estándar del cuantil ≈ 0,015)."""
    y, z = _series(100, 0, 0, 1.0, 20000, 272)
    q = float(np.percentile(_engle_granger(_regresion(y[:, 1:], z[:, 1:])[2]), 5))
    return abs(q + 3.398) < 0.06, f"percentil 5 simulado {q:.3f} (−3,398)"


def _v_johansen():
    """Tabla E de Enders (Osterwald-Lenum): percentil 95 de la traza, 19,96, y del máximo, 15,67 (n − r = 2); y las cifras del ejemplo."""
    y, z = _series(400, 0, 0, 1.0, 6000, 273)
    q = [float(np.percentile(v, 95)) for v in _johansen(y, z)]
    L = (0.32600, 0.14032, 0.033168)
    ej = [-98 * (math.log(1 - L[1]) + math.log(1 - L[2])), -98 * math.log(1 - L[0]), -98 * math.log(1 - L[1])]
    return abs(q[0] - 19.96) < 0.6 and abs(q[1] - 15.67) < 0.6 and max(abs(a - b) for a, b in zip(ej, (18.123, 38.663, 14.817))) < 2e-2, \
        f"traza {q[0]:.2f} (19,96); máximo {q[1]:.2f} (15,67); ejemplo {ej[0]:.3f}, {ej[1]:.3f} y {ej[2]:.3f}"


def _v_desviacion():
    """La desviación z − βy es un AR(1) de coeficiente 1 − α_L − βα_S, y sus raíces son 1 y λ₂."""
    aS, aL, b = 0.15, 0.25, 1.5
    y, z = _series(400, aS, aL, b, 200, 274)
    d = z - b * y
    a, c = d[:, :-1].ravel(), d[:, 1:].ravel()
    f = float(a @ c / (a @ a))
    A = np.array([[1 - aS * b, aS], [aL * b, 1 - aL]])
    v = np.sort(np.linalg.eigvals(A).real)
    lam = 1 - aL - b * aS
    ee = math.sqrt((1 - lam ** 2) / a.size)
    return abs(v[1] - 1) < 1e-12 and abs(v[0] - lam) < 1e-12 and abs(f - lam) < 4 * ee, f"λ = ({v[0]:.3f}; {v[1]:.3f}); AR(1) estimado {f:.4f} (teórico {lam:.3f})"


def _v_superconsistencia():
    """Con cointegración, al cuadruplicar n la dispersión de b₁ se divide entre más de 3; si fuera √n, entre 2."""
    sd = []
    for n in (300, 1200):
        y, z = _series(n, 0.1, 0.2, 1.0, 800, 275)
        b = _regresion(y, z)[1] - 1
        sd.append(float(np.sqrt(np.mean(b ** 2))))
    y, z = _series(400, 0.1, 0.2, 1.0, 2000, 276)
    a = [float(v.mean()) for v in _mce(y, z, _regresion(y, z)[2])]
    return sd[0] / sd[1] > 3 and abs(a[0] - 0.1) < 0.02 and abs(a[1] - 0.2) < 0.02, \
        f"raíz del ECM de b₁: {sd[0]:.3f} y {sd[1]:.3f} (cociente {sd[0] / sd[1]:.2f}); ajustes estimados {a[0]:.3f} y {a[1]:.3f}"


_F61 = Fuente(9609, "349", 361, "The least-squares line in the scatter plot reveals this to be a strong positive", "la figura de dispersión")

MODELO = Modelo(
    id="r27", nivel=9, nombre="Regresión espuria, cointegración y corrección de errores",
    xlabel="Valores de y (tasa corta)", ylabel="Valores de z (tasa larga)",
    parametros=[
        Parametro("aS", _P0["aS"], 0.0, 0.6, 0.05, "Ajuste de la corta α_S", grupo="corrección de errores", unidad="por periodo",
                  definicion="qué parte de la desviación corrige y en el periodo siguiente"),
        Parametro("aL", _P0["aL"], 0.0, 0.6, 0.05, "Ajuste de la larga α_L", grupo="corrección de errores", unidad="por periodo",
                  definicion="qué parte de la desviación corrige z; con los dos en cero no hay relación de largo plazo"),
        Parametro("beta", _P0["beta"], 0.5, 2.0, 0.1, "Relación de largo plazo β", grupo="largo plazo", unidad="—",
                  definicion="pendiente del equilibrio z = βy"),
        Parametro("n", _P0["n"], 25, 300, 5, "Observaciones n", grupo="muestra", unidad="periodos", definicion="longitud de las series"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos series que suben y bajan sin rumbo parecen moverse juntas: ¿hay una relación de verdad o es la casualidad de que las "
                 "dos vagan, y cómo se distingue?",
        contexto="Granger y Newbold (1974) regresaron paseos aleatorios independientes y hallaron t significativas en tres de cada cuatro "
                 "casos. Engle y Granger (1987) mostraron cuándo la regresión sí vale: cuando la desviación es estacionaria. Johansen (1988) "
                 "lo extendió a sistemas.",
        autores="Granger y Newbold (1974); Engle y Granger (1987); Johansen (1988); exposición de Enders.",
        supuestos=["Choques normales independientes de varianza uno.", "Las dos series son integradas de orden uno.",
                   "Sin rezagos de las diferencias ni tendencias deterministas."],
        variables=[("y, z", "tasas corta y larga — endógenas"), ("\\alpha_S, \\alpha_L, \\beta, n", "ajustes, relación de largo plazo y muestra — exógenos"),
                   ("b_1, R^2, t", "lo que da la regresión de z sobre y")],
        ecuaciones=[
            Ecuacion("\\Delta r_{St} = \\alpha_S(r_{Lt-1} - \\beta r_{St-1}) + \\varepsilon_{St}", "ajuste de la tasa corta",
                     "sube si la larga está por encima de su equilibrio",
                     Fuente(9609, "353", 365, "simple error-correction model that could apply to the term structure of interest rates"), "(6.9)", relacion="literal",
                     notacion="r_S → y; r_L → z"),
            Ecuacion("\\Delta r_{Lt} = -\\alpha_L(r_{Lt-1} - \\beta r_{St-1}) + \\varepsilon_{Lt}", "ajuste de la tasa larga", "baja en el mismo caso",
                     Fuente(9609, "353", 365, "simple error-correction model that could apply to the term structure of interest rates"), "(6.10)", relacion="literal",
                     notacion="r_S → y; r_L → z"),
            Ecuacion("z_t - \\beta y_t = (1 - \\alpha_L - \\beta\\alpha_S)(z_{t-1} - \\beta y_{t-1}) + \\varepsilon_{Lt} - \\beta\\varepsilon_{St}", "la desviación del equilibrio",
                     "es estacionaria si el coeficiente es menor que uno en valor absoluto",
                     Fuente(9609, "353", 365, "Long-run equilibrium is attained when"), "(6.10)", relacion="algebra",
                     pasos="de (6.9) y (6.10): se resta β veces la primera a la segunda y se suma la desviación del periodo anterior"),
            Ecuacion("\\Delta\\hat e_t = a_1\\,\\hat e_{t-1} + \\varepsilon_t", "contraste de Engle y Granger", "¿tienen raíz unitaria los residuos?",
                     Fuente(9609, "361", 373, "Consider the autoregression of the residuals"), "(6.31)", relacion="literal"),
            Ecuacion("\\lambda_{trace}(r) = -T\\sum_{i=r+1}^n \\ln(1 - \\hat\\lambda_i)", "contraste de la traza de Johansen",
                     "si ninguna raíz difiere de cero, no hay cointegración",
                     Fuente(9609, "378", 390, "be conducted using the following two test statistics"), "(6.55)", relacion="literal"),
        ],
        derivacion=["d_t = z_t - \\beta y_t: \\quad \\Delta d_t = -(\\alpha_L + \\beta\\alpha_S)\\,d_{t-1} + \\varepsilon_{Lt} - \\beta\\varepsilon_{St}",
                    "\\lambda^2 - (a_{11}+a_{22})\\lambda + (a_{11}a_{22} - a_{12}a_{21}) = 0 \\Rightarrow \\lambda_1 = 1, \\quad \\lambda_2 = 1 - \\alpha_L - \\beta\\alpha_S",
                    "\\alpha_S = \\alpha_L = 0: \\quad e_t = z_t - b_1y_t \\; es \\; no \\; estacionario \\Rightarrow regresión \\; espuria",
                    "\\Delta y_t = \\alpha_1 + \\alpha_y\\,\\hat e_{t-1} + \\varepsilon_{yt}, \\quad \\Delta z_t = \\alpha_2 + \\alpha_z\\,\\hat e_{t-1} + \\varepsilon_{zt}"],
        intuicion="Dos borrachos caminando cada uno por su lado acaban, en una muestra, los dos al norte o los dos al sur: la regresión ve "
                  "relación donde solo hay vagabundeo. Si uno va atado al otro con una cuerda elástica, se alejan y vuelven: la cuerda es la "
                  "corrección de errores y la distancia entre ellos, estacionaria.",
        equilibrio="Hay cointegración si al menos una de las dos velocidades de ajuste es positiva: una raíz es 1 (la tendencia común) y la "
                   "otra, menor que uno.",
        limitaciones=["Con ajustes lentos o pocas observaciones, los dos contrastes fallan a menudo.",
                      "Engle-Granger depende de qué variable se pone a la izquierda; Johansen no.",
                      "El valor crítico de Engle-Granger es el de 100 observaciones, aunque n cambie, y el de Johansen es el de la obra para muestras grandes.",
                      "Un cambio de régimen rompe la relación (r29). Calibración ilustrativa."],
        evolucion="Parte de la raíz unitaria (r26). Un VAR en diferencias (r28) omite la corrección de errores si la hay.",
        fuentes=[_F61, Fuente(9609, "196", 208, "reject the null hypothesis a1 = 0 in approximately 75% of the cases", "la regresión espuria"),
                 Fuente(9609, "362", 374, "tion between two variables using a sample size of 100", "valor crítico de Engle y Granger"),
                 Fuente(9609, "392", 404, "is less than the 5% critical value of 19.96", "valor crítico de la traza de Johansen y el ejemplo publicado"),
                 Fuente(455, "601", 606, "Rejection frequencies for spurious and valid regressions", "el rechazo crece con n")],
        graficos=[FuenteGrafica("reproduce", _F61, "FIGURE 6.1", "y en el horizontal y z en el vertical",
                                "la nube de pares de las dos series y la recta de regresión; aquí se añade la recta de equilibrio z = βy de (6.10). Con "
                                "los ajustes en cero es el panel (b) de la hoja de trabajo 6.2 (variables no cointegradas)")],
    ),
    escenarios=[
        Escenario("espuria", "dos paseos aleatorios independientes (α_S = α_L = 0)", {"aS": 0.0, "aL": 0.0},
                  "La regresión encuentra una pendiente «significativa» en tres de cada cuatro muestras, con Durbin-Watson cerca de cero. No hay nada que encontrar: los residuos no son estacionarios.",
                  cadena=["α_S = α_L = 0", "dos tendencias estocásticas distintas", "residuos con raíz unitaria", "t y R² engañosos"],
                  fuente=Fuente(9609, "196", 208, "any relationship between the")),
        Escenario("ajuste_lento", "la cuerda es floja (α_S = 0,05; α_L = 0)", {"aS": 0.05, "aL": 0.0},
                  "Hay relación de largo plazo, pero la desviación tarda tanto en corregirse que con 100 datos los contrastes casi nunca la ven.",
                  cadena=["↓ velocidad de ajuste", "λ₂ → 1", "desviación casi no estacionaria", "↓ potencia"],
                  fuente=Fuente(9609, "354", 366, "very small values of")),
        Escenario("ajuste_fuerte", "las dos corrigen deprisa (α_S = 0,4; α_L = 0,4)", {"aS": 0.4, "aL": 0.4},
                  "Los puntos se pegan a la recta de equilibrio y los dos contrastes detectan la cointegración casi siempre.",
                  cadena=["↑ ajuste", "↓λ₂", "desviaciones cortas y breves", "↑ potencia"],
                  fuente=Fuente(9609, "354", 366, "is, the greater the response of")),
        Escenario("exogena_debil", "solo ajusta la larga (α_S = 0; α_L = 0,3)", {"aS": 0.0, "aL": 0.3},
                  "La tasa corta es un paseo aleatorio que no mira a la larga (débilmente exógena) y toda la corrección la hace la larga: basta una para que haya cointegración.",
                  cadena=["α_S = 0", "y no responde a la desviación", "z hace toda la corrección", "sigue habiendo cointegración"],
                  fuente=Fuente(9609, "357", 369, "is said to be weakly")),
    ],
    verificaciones=[
        Verificacion("regresión espuria: 75 % y creciente con n", _v_espuria),
        Verificacion("valor crítico de Engle-Granger", _v_engle_granger),
        Verificacion("valores críticos de Johansen y ejemplo publicado", _v_johansen),
        Verificacion("raíces del sistema y AR(1) de la desviación", _v_desviacion),
        Verificacion("superconsistencia y corrección de errores", _v_superconsistencia),
    ],
)
