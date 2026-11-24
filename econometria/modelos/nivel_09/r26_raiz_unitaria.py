"""simuladores/econometria/modelos/nivel_09/r26_raiz_unitaria.py — raíz unitaria: Dickey-Fuller, ADF, Phillips-Perron y KPSS (sección IX).

Serie simulada: y_t = γ₁·t + w_t, w_t = β·w_{t−1} + u_t, u_t = ρ₁·u_{t−1} + ε_t (Davidson y MacKinnon, 14.3 y 14.4).
Regresiones de contraste: Δy_t = [nada | γ₀ | γ₀ + γ₁t] + (β − 1)y_{t−1} + e_t; el estadístico τ es la t de y_{t−1}, pero con
β = 1 no se distribuye como una t ni como una normal: sus densidades (figura 14.2) se sacan por simulación. ADF añade
Δy_{t−1}; Phillips-Perron corrige τ con la varianza de largo plazo; KPSS invierte la hipótesis nula.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_CRIT = {1: -1.941, 2: -2.861, 3: -3.410}            # Davidson y MacKinnon, figura 14.2 (asintóticos, 5 %)
_KPSS = {2: 0.463, 3: 0.146}                         # Greene, tabla 21.5 (5 %)


def _series(n, beta, rho1, tend, R, semilla):
    """R series de n + 1 valores, con w₀ = 0 (los errores AR arrancan en su distribución estacionaria)."""
    rng = np.random.default_rng(semilla)
    e = rng.standard_normal((R, n))
    u = np.empty((R, n))
    ant = rng.standard_normal(R) / math.sqrt(1 - rho1 ** 2)
    for t in range(n):
        ant = rho1 * ant + e[:, t]
        u[:, t] = ant
    if beta == 1.0:
        w = np.cumsum(u, axis=1)
    else:
        w = np.empty((R, n))
        ant = np.zeros(R)
        for t in range(n):
            ant = beta * ant + u[:, t]
            w[:, t] = ant
    return np.column_stack([np.zeros(R), w]) + tend * np.arange(n + 1)


def _base(n, espec):
    """Base ortonormal de los regresores deterministas: 1 ninguno, 2 constante, 3 constante y tendencia."""
    if espec == 1:
        return None
    t = np.arange(1, n + 1, dtype=float)
    return np.linalg.qr(np.column_stack([np.ones(n), t][:espec - 1]))[0]


def _limpia(X, Q):
    return X if Q is None else X - (X @ Q) @ Q.T


def _tau(y, espec, rezago=False, pp=None):
    """τ de la regresión de contraste; con `rezago`, la ADF(1); con pp = L, la Z_τ de Phillips y Perron."""
    dy, y1 = np.diff(y, axis=1), y[:, :-1]
    extra = None
    if rezago:
        extra, dy, y1 = dy[:, :-1], dy[:, 1:], y1[:, 1:]
    n = dy.shape[1]
    Q = _base(n, espec)
    dy, y1 = _limpia(dy, Q), _limpia(y1, Q)
    k = espec
    if extra is not None:
        x = _limpia(extra, Q)
        s = np.einsum("ij,ij->i", x, x)
        dy = dy - (np.einsum("ij,ij->i", x, dy) / s)[:, None] * x
        y1 = y1 - (np.einsum("ij,ij->i", x, y1) / s)[:, None] * x
        k += 1
    s11, s10 = np.einsum("ij,ij->i", y1, y1), np.einsum("ij,ij->i", y1, dy)
    b = s10 / s11
    e = dy - b[:, None] * y1
    s2 = np.einsum("ij,ij->i", e, e) / (n - k)
    v = np.sqrt(s2 / s11)
    if pp is None:
        return b / v
    c0 = (n - k) / n * s2
    a = c0.copy()
    for j in range(1, pp + 1):
        a += 2 * (1 - j / (pp + 1)) * np.einsum("ij,ij->i", e[:, j:], e[:, :-j]) / n
    a = np.maximum(a, 1e-3 * c0)
    return np.sqrt(c0 / a) * b / v - 0.5 * (a - c0) * n * v / np.sqrt(a * s2)


def _kpss(y, espec, L):
    z = y[:, 1:]
    n = z.shape[1]
    e = _limpia(z, _base(n, espec))
    s2 = np.einsum("ij,ij->i", e, e) / n
    for j in range(1, L + 1):
        s2 = s2 + 2 * (1 - j / (L + 1)) * np.einsum("ij,ij->i", e[:, j:], e[:, :-j]) / n
    E = np.cumsum(e, axis=1)
    return np.einsum("ij,ij->i", E, E) / (n ** 2 * s2)


@lru_cache(maxsize=48)
def _simular(n, beta, rho1, tend, espec, L):
    R = _mc.reps(2500, n, 220_000)
    y = _series(n, beta, rho1, tend, R, _mc.SEMILLA + 26)
    return (tuple(_tau(y, k) for k in (1, 2, 3)), _tau(y, espec, rezago=True), _tau(y, espec, pp=L), _kpss(y, espec, L))


def _sim(p):
    e = int(round(p["espec"]))
    return e, _simular(int(round(p["n"])), float(p["beta"]), float(p["rho1"]), float(p["tend"]), e, int(round(p["L"])))


def _resultados(p):
    e, (tau, adf, pp, kp) = _sim(p)
    pc = lambda v, c: 100 * float(np.mean(v < c))                            # noqa: E731
    return {"Dickey-Fuller rechaza la raíz unitaria (%)": pc(tau[e - 1], _CRIT[e]), "ADF con un rezago rechaza (%)": pc(adf, _CRIT[e]),
            "Phillips-Perron rechaza (%)": pc(pp, _CRIT[e]), "KPSS rechaza la estacionariedad (%)": 100 * float(np.mean(kp > _KPSS[e])),
            "rechazo si se usara el valor normal −1,645 (%)": pc(tau[e - 1], -1.645),
            "percentil 5 de τ con constante": float(np.percentile(tau[1], 5)),
            "percentil 5 de τ con constante y tendencia": float(np.percentile(tau[2], 5)),
            "percentil 5 de τ sin deterministas": float(np.percentile(tau[0], 5))}


def _curvas(p):
    e, (tau, adf, pp, kp) = _sim(p)
    x = np.linspace(-6, 4, 241)
    return {"lineas": {"$\\tau_{ct}$ (constante y tendencia)": (x, _mc.densidad(tau[2], x), config.VERDE),
                       "$\\tau_c$ (constante)": (x, _mc.densidad(tau[1], x), config.AZUL2),
                       "$\\tau_{nc}$ (sin deterministas)": (x, _mc.densidad(tau[0], x), config.ROJO),
                       "$N(0,1)$": (x, _mc.normal(x), config.GRIS)},
            "puntos": [(_CRIT[3], 0.0, "−3.41"), (_CRIT[2], 0.0, "−2.86"), (_CRIT[1], 0.0, "−1.94")],
            "anotacion": (f"con {'constante' if e == 2 else 'constante y tendencia'}, rechazan al 5 %:\n"
                          f"DF {100 * np.mean(tau[e - 1] < _CRIT[e]):.0f} %;  ADF {100 * np.mean(adf < _CRIT[e]):.0f} %;"
                          f"  PP {100 * np.mean(pp < _CRIT[e]):.0f} %\n"
                          f"KPSS rechaza la estacionariedad {100 * np.mean(kp > _KPSS[e]):.0f} %")}


def _ecuaciones_calibradas(p):
    e, n = int(round(p["espec"])), int(round(p["n"]))
    det = "\\gamma_0" if e == 2 else "\\gamma_0 + \\gamma_1 t"
    return [f"w_t = {p['beta']:.2f}\\,w_{{t-1}} + u_t, \\quad u_t = {p['rho1']:.2f}\\,u_{{t-1}} + \\varepsilon_t, \\quad y_t = {p['tend']:.2f}\\,t + w_t",
            f"\\Delta y_t = {det} + (\\beta - 1)\\,y_{{t-1}} + e_t, \\quad n = {n}",
            f"\\tau < {_CRIT[e]:.3f} \\; rechaza, \\quad KPSS > {_KPSS[e]:.3f} \\; rechaza"]


_P0 = {"beta": 1.0, "rho1": 0.0, "n": 100.0, "tend": 0.0, "espec": 2.0, "L": 4.0}


def _v_tabla():
    """Greene, tabla 21.2 (Fuller): cuantiles de τ con T = 100, en los tres casos (error estándar del cuantil ≈ 0,02)."""
    y = _series(100, 1.0, 0.0, 0.0, 20000, 261)
    pub = {1: (-2.60, -1.95, -1.61, 1.64), 2: (-3.50, -2.90, -2.58, 0.26), 3: (-4.04, -3.45, -3.15, -0.62)}
    peor, det = 0.0, []
    for k in (1, 2, 3):
        q = np.percentile(_tau(y, k), [1, 5, 10, 97.5])
        peor = max(peor, float(np.max(np.abs(q - pub[k]))))
        det.append("/".join(f"{v:.2f}" for v in q))
    return peor < 0.08, "percentiles 1, 5, 10 y 97,5: " + "; ".join(det) + f"; mayor diferencia {peor:.3f}"


def _v_potencia():
    """Enders (p. 236): con T = 100, la proporción de rechazos al 5 % es 87,4 (0,80), 33,1 (0,90), 12,7 (0,95) y 5,8 (0,99)."""
    q0 = -2.89
    d = []
    for b in (0.80, 0.90, 0.95, 0.99):
        y = _series(200, b, 0.0, 0.0, 8000, 262)[:, 100:]
        d.append(100 * float(np.mean(_tau(y, 2) < q0)))
    return max(abs(a - b) for a, b in zip(d, (87.4, 33.1, 12.7, 5.8))) < 2.5, "rechazos: " + ", ".join(f"{v:.1f}" for v in d) + " % (87,4; 33,1; 12,7; 5,8)"


def _v_pp_publicado():
    """Greene (p. 957): Z_τ del PIB con T = 202 y sus estadísticos intermedios: a = 0,0000840722 y Z_τ = −2,89921."""
    T, g, s2, v2 = 202, 0.9516613, 0.00008311488, 0.00027942647
    c = [0.000081469, -0.00000351162, 0.00000688053, 0.000000597305, -0.00000128163]
    a = c[0] + 2 * sum((1 - j / 5) * c[j] for j in range(1, 5))
    v = math.sqrt(v2)
    z = math.sqrt(c[0] / a) * (g - 1) / v - 0.5 * (a - c[0]) * T * v / math.sqrt(a * s2)
    return abs(a - 0.0000840722) < 1e-9 and abs(z + 2.89921) < 2e-4, f"a = {a:.10f}; Z_τ = {z:.5f}"


def _v_regresion():
    """τ, ADF y Z_τ de una serie, contra mínimos cuadrados con matrices; con L = 0, Z_τ = τ·√(c₀/c₀)."""
    y = _series(60, 0.9, 0.4, 0.0, 3, 263)
    z, peor = y[1], 0.0
    for espec in (1, 2, 3):
        for rez in (False, True):
            dy, X = np.diff(z), [z[:-1]]
            t = np.arange(1, 61.0)
            if rez:
                X, dy, t = [z[1:-1], dy[:-1]], dy[1:], t[1:]
            X = np.column_stack(X + [np.ones(len(dy)), t][:espec - 1])
            b = np.linalg.solve(X.T @ X, X.T @ dy)
            e = dy - X @ b
            tt = b[0] / math.sqrt(e @ e / (len(dy) - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0])
            peor = max(peor, abs(tt - _tau(y, espec, rez)[1]))
        peor = max(peor, float(np.abs(_tau(y, espec, pp=0) - _tau(y, espec)).max()))
    return peor < 1e-8, f"nueve estadísticos, error máximo {peor:.1e}"


def _v_autocorrelacion():
    """Con raíz unitaria y errores AR(1) de −0,5, DF se desvía del 5 % y la ADF(1) no."""
    y = _series(200, 1.0, -0.5, 0.0, 4000, 264)
    d, a = (float(np.mean(v < _CRIT[2])) for v in (_tau(y, 2), _tau(y, 2, rezago=True)))
    return d > 0.2 and abs(a - 0.05) < 0.02, f"rechazos con H₀ cierta: DF {100 * d:.1f} %, ADF(1) {100 * a:.1f} %"


def _v_kpss():
    """KPSS: ≈ 5 % con ruido blanco (n = 250, L = 0) y casi siempre con un paseo aleatorio."""
    a = float(np.mean(_kpss(_series(250, 0.0, 0.0, 0.0, 4000, 265), 2, 0) > 0.463))
    b = float(np.mean(_kpss(_series(250, 1.0, 0.0, 0.0, 1000, 266), 2, 4) > 0.463))
    c = float(np.mean(_kpss(_series(250, 0.0, 0.0, 0.0, 4000, 267), 3, 0) > 0.146))
    return abs(a - 0.05) < 0.015 and abs(c - 0.05) < 0.015 and b > 0.9, f"ruido blanco {100 * a:.1f} % y {100 * c:.1f} % (con tendencia); paseo aleatorio {100 * b:.0f} %"


_F142 = Fuente(455, "609", 614, "The differences between it and the four Dickey-Fuller", "las densidades de los estadísticos")

MODELO = Modelo(
    id="r26", nivel=9, nombre="Raíz unitaria: por qué la t de siempre no sirve",
    xlabel="Valor del estadístico ($\\tau$)", ylabel="Densidad $f(\\tau)$",
    parametros=[
        Parametro("beta", _P0["beta"], 0.5, 1.0, 0.01, "Raíz autorregresiva β", grupo="proceso generador", unidad="—",
                  definicion="con 1 la serie tiene raíz unitaria: los choques no se olvidan"),
        Parametro("rho1", _P0["rho1"], -0.5, 0.7, 0.1, "Autocorrelación del error ρ₁", grupo="proceso generador", unidad="—",
                  definicion="los errores de la serie siguen un AR(1) con este coeficiente"),
        Parametro("tend", _P0["tend"], 0.0, 0.5, 0.05, "Tendencia por periodo γ₁", grupo="proceso generador", unidad="desviaciones del error",
                  definicion="pendiente de la tendencia lineal; con β = 1 es la deriva del paseo aleatorio"),
        Parametro("n", _P0["n"], 25, 250, 5, "Observaciones n", grupo="muestra", unidad="periodos", definicion="longitud de la serie"),
        Parametro("espec", _P0["espec"], 2, 3, 1, "Regresión de contraste", grupo="contraste", unidad="2 o 3",
                  definicion="2: con constante; 3: con constante y tendencia (solo cambia los porcentajes de rechazo; la figura muestra las tres densidades)"),
        Parametro("L", _P0["L"], 0, 10, 1, "Rezagos de la varianza de largo plazo L", grupo="contraste", unidad="rezagos",
                  definicion="cuántas autocovarianzas usan Phillips-Perron y KPSS; lo elige quien contrasta"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se sabe si una serie olvida los choques o los arrastra para siempre, y por qué la tabla t de siempre lleva a "
                 "equivocarse?",
        contexto="Nelson y Plosser (1982) mostraron que muchas series económicas no se distinguen de un paseo aleatorio. Dickey y Fuller "
                 "(1979) hallaron que el contraste tiene otra distribución. Phillips y Perron (1988) y KPSS (1992) lo ampliaron.",
        autores="Dickey y Fuller (1979); Said y Dickey (1984); Phillips y Perron (1988); Kwiatkowski, Phillips, Schmidt y Shin (1992).",
        supuestos=["Errores normales, con autocorrelación de primer orden a lo más.", "El valor inicial de la parte aleatoria es cero.",
                   "Valores críticos asintóticos al 5 % de la obra."],
        variables=[("\\tau, Z_\\tau, KPSS", "estadísticos de contraste — endógenos"),
                   ("\\beta, \\rho_1, \\gamma_1, n", "proceso generador y muestra — exógenos"), ("L, regresión", "los elige quien contrasta")],
        ecuaciones=[
            Ecuacion("y_t = \\beta y_{t-1} + \\sigma\\varepsilon_t", "el AR(1)", "con β = 1 es un paseo aleatorio: suma de choques",
                     Fuente(455, "603", 608, "The simplest and most widely-used tests for unit roots are variants of ones"), "(14.14)", relacion="literal"),
            Ecuacion("y_t = \\gamma_1 t + w_t, \\quad w_t = \\beta w_{t-1} + u_t", "serie con tendencia",
                     "la serie simulada: una recta más una parte que olvida o no los choques; con β = 1, γ₁ es la deriva",
                     Fuente(955, "949", 991, "For the second type of series, we may specify the trend stationary form"), "s. n.", relacion="literal",
                     notacion="μ → 0; β → γ₁; z → w; γ → β; ε → u, que puede ser un AR(1)"),
            Ecuacion("\\Delta y_t = \\gamma_0 + (\\beta - 1)\\,y_{t-1} + e_t", "regresión con constante", "τ es la t del coeficiente de y rezagada",
                     Fuente(455, "604", 609, "Unlike (14.15), this regression has a constant term. This suggests that we"), "(14.18)", relacion="literal"),
            Ecuacion("\\Delta y_t = \\gamma_0 + \\gamma_1 t + (\\beta - 1)\\,y_{t-1} + e_t", "regresión con constante y tendencia",
                     "para series que podrían ser estacionarias alrededor de una tendencia",
                     Fuente(455, "605", 610, "unit root hypothesis in a model where the random walk"), "(14.21)", relacion="literal"),
            Ecuacion("\\mathrm{plim}\\,\\tau_{nc} = \\frac{\\frac{1}{2}(W^2(1) - 1)}{\\left(\\int_0^1 W^2(r)\\,dr\\right)^{1/2}}", "distribución límite",
                     "un cociente de funciones de un movimiento browniano, no una normal",
                     Fuente(455, "608", 613, "A similar calculation (see Exercise 14.13) shows that"), "(14.30)", relacion="literal"),
            Ecuacion("\\Delta y_t = X_t\\gamma + \\beta' y_{t-1} + \\delta_1\\Delta y_{t-1} + e_t", "Dickey-Fuller aumentada",
                     "el rezago de la diferencia absorbe la autocorrelación; β′ = (β − 1)(1 − ρ₁)",
                     Fuente(455, "611", 616, "this regressor has caused the serially dependent error term"), "(14.32)", relacion="literal"),
            Ecuacion("Z_\\tau = \\sqrt{\\frac{c_0}{a}}\\left(\\frac{\\hat\\gamma - 1}{v}\\right) - \\frac{1}{2}(a - c_0)\\frac{Tv}{\\sqrt{a s^2}}", "Phillips-Perron",
                     "corrige τ con la varianza de largo plazo a, sin añadir regresores",
                     Fuente(955, "955", 997, "The procedure modiﬁes the two Dickey–Fuller statistics"), "s. n.", relacion="literal"),
            Ecuacion("KPSS = \\frac{\\sum_{t=1}^T E_t^2}{T^2\\hat\\sigma^2}, \\quad E_t = \\sum_{i=1}^t e_i", "KPSS",
                     "la nula es la estacionariedad: rechaza si las sumas de residuos se alejan demasiado",
                     Fuente(955, "958", 1000, "The KPSS statistic is"), "s. n.", relacion="literal"),
        ],
        derivacion=["y_t = \\beta y_{t-1} + \\sigma\\varepsilon_t \\Rightarrow \\Delta y_t = (\\beta-1)\\,y_{t-1} + \\sigma\\varepsilon_t",
                    "\\beta = 1: \\quad \\hat\\beta - 1 = \\frac{\\sum y_{t-1}\\sigma\\varepsilon_t}{\\sum y_{t-1}^2}, \\quad \\sum w_{t-1}\\varepsilon_t = \\frac{1}{2}\\left(w_n^2 - \\sum\\varepsilon_t^2\\right)",
                    "n^{-1}\\sum w_{t-1}\\varepsilon_t \\to \\frac{1}{2}(W^2(1) - 1), \\quad n^{-2}\\sum w_{t-1}^2 \\to \\int_0^1 W^2(r)\\,dr",
                    "u_t = \\rho_1u_{t-1} + e_t \\Rightarrow \\Delta y_t = X_t\\gamma + (\\beta-1)(1-\\rho_1)\\,y_{t-1} + \\beta\\rho_1\\Delta y_{t-1} + e_t"],
        intuicion="Un paseo aleatorio vuelve hacia su media muestral por construcción: siempre parece que regresa un poco. Por eso la t sale "
                  "negativa aunque la raíz sea uno, y más cuanto más se le quita (media, tendencia). Hay que exigirle mucho más que −1,645.",
        equilibrio="Con β = 1 las tres densidades no dependen de la varianza del error; con β < 1 se corren a la izquierda, y cuanto más "
                   "cerca de uno, menos se distinguen.",
        limitaciones=["Poca potencia cerca de la raíz unitaria: con β = 0,95 y 100 datos apenas rechaza.",
                      "Omitir la tendencia que existe anula la potencia; incluir una que no existe la reduce.",
                      "Un cambio estructural se confunde con una raíz unitaria (r29).",
                      "KPSS y PP dependen de L; con errores muy autocorrelacionados, KPSS rechaza de más.",
                      "Calibración ilustrativa: series simuladas con error de varianza uno."],
        evolucion="Si dos series tienen raíz unitaria, regresar una sobre otra es peligroso (r27). Continúa los modelos AR de estadística y "
                  "prepara los VAR (r28).",
        fuentes=[_F142, Fuente(9609, "236", 248, "the entire experiment is repeated for other values of", "la potencia publicada del contraste"),
                 Fuente(955, "949", 991, "Critical Values for the Dickey–Fuller DF", "los valores críticos con muestras finitas")],
        graficos=[FuenteGrafica("reproduce", _F142, "Figure 14.2", "τ en el horizontal y su densidad en el vertical",
                                "las densidades de τ sin deterministas, con constante y con constante y tendencia, la normal estándar y los tres "
                                "valores críticos al 5 %, por simulación con n finito (la obra dibuja las asintóticas); no se dibuja la cuarta, τ_ctt, "
                                "con tendencia cuadrática")],
    ),
    escenarios=[
        Escenario("casi_uno", "la serie es estacionaria con β = 0,95", {"beta": 0.95},
                  "Las densidades apenas se mueven: con 100 datos, Dickey-Fuller rechaza cerca de una de cada ocho veces. No rechazar no prueba que haya raíz unitaria.",
                  cadena=["β = 0,95", "la serie vuelve muy despacio", "τ casi igual que con β = 1", "↓ potencia"],
                  fuente=Fuente(9609, "236", 248, "the test has very low power to detect")),
        Escenario("estacionaria", "β = 0,80", {"beta": 0.8},
                  "La densidad se corre a la izquierda del valor crítico y el contraste rechaza casi nueve de cada diez veces.",
                  cadena=["↓β", "la serie vuelve rápido", "τ más negativo", "↑ potencia"],
                  fuente=Fuente(9609, "236", 248, "the test does reasonably well")),
        Escenario("errores_autocorrelacionados", "raíz unitaria con errores AR(1) de −0,5", {"rho1": -0.5},
                  "La densidad de τ se corre a la izquierda aunque la raíz sea uno: Dickey-Fuller rechaza muchas más veces que el 5 % anunciado. Con un rezago (ADF) vuelve a su sitio.",
                  cadena=["ρ₁ = −0,5", "τ cambia de distribución", "DF inválido", "ADF absorbe la autocorrelación"],
                  fuente=Fuente(455, "610", 615, "this means that the Dickey-Fuller tests we have described are no longer")),
        Escenario("tendencia_omitida", "estacionaria alrededor de una tendencia (β = 0,8; γ₁ = 0,3), contrastada solo con constante", {"beta": 0.8, "tend": 0.3},
                  "La regresión sin tendencia confunde la pendiente con una raíz unitaria y casi nunca rechaza; la densidad con tendencia sí se corre a la izquierda.",
                  cadena=["γ₁ ≠ 0 omitida", "β estimada sesgada hacia 1", "potencia → 0"],
                  fuente=Fuente(9609, "237", 249, "the power of the t-statistic test goes to zero as sample size increases")),
    ],
    verificaciones=[
        Verificacion("cuantiles de Fuller (Greene, tabla 21.2)", _v_tabla),
        Verificacion("potencia publicada por Enders", _v_potencia),
        Verificacion("Z_τ publicada del PIB", _v_pp_publicado),
        Verificacion("estadísticos contra MCO con matrices", _v_regresion),
        Verificacion("DF frente a ADF con errores autocorrelacionados", _v_autocorrelacion),
        Verificacion("tamaño y potencia de KPSS", _v_kpss),
    ],
)
