"""simuladores/estadistica/modelos/nivel_17/e199_procesos_arma.py — procesos AR, MA y ARMA: ACF y PACF (sección XVII).

El proceso ARMA(2, 1) de Enders, capítulo 2:   y_t = a₁ y_{t−1} + a₂ y_{t−2} + ε_t + β₁ ε_{t−1},  Var(ε) = σ²
  ecuaciones de Yule-Walker → autocovarianzas γ_s → ACF ρ_s = γ_s/γ₀       PACF φ_ss por la recurrencia (2.37)
Casos: AR(1) (a₂ = β₁ = 0), AR(2) (β₁ = 0), MA(1) (a₁ = a₂ = 0), ARMA(1, 1) (a₂ = 0).
Reúne los temas e196 (estacionariedad), e197 (ACF y PACF), e199, e200 (MA) y e201 (ARMA) del temario.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def autocovarianzas(a1, a2, b, n=20):
    """γ_0 … γ_n con σ² = 1: las tres primeras, por Yule-Walker; las demás, γ_s = a₁γ_{s−1} + a₂γ_{s−2}."""
    M = np.array([[1.0, -a1, -a2], [-a1, 1.0 - a2, 0.0], [-a2, -a1, 1.0]])
    g = list(np.linalg.solve(M, [1 + b * (a1 + b), b, 0.0]))
    for _ in range(3, n + 1):
        g.append(a1 * g[-1] + a2 * g[-2])
    return np.array(g[:n + 1])


def parciales(rho):
    """φ_11 … φ_nn de las autocorrelaciones rho = [ρ_1 … ρ_n] (2.35 a 2.37)."""
    sal, fila = [], np.array([])
    for s in range(1, len(rho) + 1):
        ant = rho[:s - 1]
        f = (rho[s - 1] - fila @ ant[::-1]) / (1 - fila @ ant) if s > 1 else rho[0]
        fila = np.append(fila - f * fila[::-1], f)
        sal.append(f)
    return np.array(sal)


def raices(a1, a2):
    """Raíces características de α² − a₁α − a₂ = 0."""
    d = complex(a1 * a1 + 4 * a2) ** 0.5
    return (a1 + d) / 2, (a1 - d) / 2


@lru_cache(maxsize=64)
def _serie(a1, a2, b, T, semilla):
    e = np.random.default_rng(1900 + semilla).standard_normal(T + 1).tolist()
    y, y1, y2 = [], 0.0, 0.0                                       # como la obra: y_0 = 0
    for t in range(1, T + 1):
        v = a1 * y1 + a2 * y2 + e[t] + b * (e[t - 1] if t > 1 else 0.0)
        y.append(v)
        y1, y2 = v, y1
    return np.array(y)


def acf_muestral(y, n=20):
    """r_1 … r_n (2.40)."""
    d = y - y.mean()
    return np.array([float(d[s:] @ d[:-s]) for s in range(1, n + 1)]) / float(d @ d)


def _leer(p):
    return tuple(round(p[k], 6) for k in ("a1", "a2", "b1")), int(round(p["T"])), int(round(p["semilla"])), int(round(p["vista"]))


def _todo(p):
    c, T, s, v = _leer(p)
    g = autocovarianzas(*c)
    rho = g[1:] / g[0]
    r = acf_muestral(_serie(*c, T, s))
    return c, T, v, g, rho, parciales(rho), r, parciales(r)


def _resultados(p):
    c, T, v, g, rho, phi, r, f = _todo(p)
    Q = T * (T + 2) * float((r[:8] ** 2 / (T - np.arange(1, 9))).sum())
    return {"varianza de y (en unidades de σ²)": float(g[0]), "ρ₁": float(rho[0]), "ρ₂": float(rho[1]), "φ₂₂": float(phi[1]),
            "módulo de la mayor raíz": float(max(abs(z) for z in raices(c[0], c[1]))), "r₁ de la muestra": float(r[0]),
            "dos errores estándar de r₁": 2 / math.sqrt(T), "Q de Ljung-Box con 8 retardos": Q, "valor p de Q": float(1 - D.cdf_chi2(Q, 8))}


def _columnas(nombre, val, color):
    """El contorno de una barra por retardo y la línea del cero."""
    x, y = [], []
    for s, h in enumerate(val, 1):
        x += [s - 0.3, s - 0.3, s + 0.3, s + 0.3, np.nan]
        y += [0.0, float(h), float(h), 0.0, np.nan]
    return {nombre: (np.array(x[:-1]), np.array(y[:-1]), color), "cero": (np.array([0.5, len(val) + 0.5]), np.zeros(2), config.GRIS)}


def _curvas(p):
    c, T, v, g, rho, phi, r, f = _todo(p)
    res = _resultados(p)
    if v <= 1:
        val = (rho if v == 0 else phi)[:8]
        nota = (f"$\\rho_1$ = {rho[0]:.3f},  $\\rho_2$ = {rho[1]:.3f}\n" if v == 0 else f"$\\phi_{{11}}$ = {phi[0]:.3f},  $\\phi_{{22}}$ = {phi[1]:.3f}\n")
        nota += f"mayor raíz: {res['módulo de la mayor raíz']:.2f}" if abs(c[0]) + abs(c[1]) > 0 else "sin parte autorregresiva"
        return {"lineas": _columnas("ACF teórica" if v == 0 else "PACF teórica", val, config.AZUL2 if v == 0 else config.VERDE), "anotacion": nota}
    val = r if v == 2 else f
    return {"lineas": _columnas("ACF de la muestra" if v == 2 else "PACF de la muestra", val, config.AZUL2 if v == 2 else config.VERDE),
            "anotacion": f"T = {T}:  $r_1$ = {r[0]:.2f},  $r_2$ = {r[1]:.2f}\ndos errores estándar: {res['dos errores estándar de r₁']:.2f}\nQ(8) = {res['Q de Ljung-Box con 8 retardos']:.1f}"}


def _ecuaciones_calibradas(p):
    c, T, v, g, rho, phi, r, f = _todo(p)
    z = raices(c[0], c[1])
    zt = f"{z[0].real:.3f} \\pm {abs(z[0].imag):.3f}\\,i" if abs(z[0].imag) > 1e-9 else f"{z[0].real:.3f},\\; {z[1].real:.3f}"
    return [f"y_t = {c[0]:g}\\,y_{{t-1}} {c[1]:+g}\\,y_{{t-2}} + \\varepsilon_t {c[2]:+g}\\,\\varepsilon_{{t-1}}",
            f"\\alpha = {zt}, \\qquad \\gamma_0 = {g[0]:.3f}\\,\\sigma^2",
            f"\\rho_1 = {rho[0]:.4f}, \\quad \\rho_2 = {rho[1]:.4f}, \\quad \\rho_3 = {rho[2]:.4f}",
            f"\\phi_{{11}} = {phi[0]:.4f}, \\quad \\phi_{{22}} = {phi[1]:.4f}, \\quad \\phi_{{33}} = {phi[2]:.4f}"]


_P0 = {"a1": 0.7, "a2": 0.0, "b1": 0.0, "T": 100.0, "semilla": 56.0, "vista": 0.0}


def _v_hoja():
    """La hoja de trabajo 2.2: ACF y PACF de y_t = −0,7 y_{t−1} + ε_t − 0,7 ε_{t−1}, a tres cifras."""
    g = autocovarianzas(-0.7, 0.0, -0.7)
    rho = g[1:] / g[0]
    phi = parciales(rho)
    a = np.abs(rho[:8] - [-0.8445, 0.591, -0.414, 0.290, -0.203, 0.142, -0.099, 0.070]).max()
    b = np.abs(phi[:8] - [-0.8445, -0.426, -0.262, -0.173, -0.117, -0.081, -0.056, -0.039]).max()
    return a < 1e-3 and b < 1e-3, f"ρ₁ = {rho[0]:.4f}, φ₂₂ = {phi[1]:.3f}, φ₈₈ = {phi[7]:.3f} (errores máximos {a:.4f} y {b:.4f})"


def _v_formulas():
    """Los casos con fórmula: AR(1) ρ_s = a₁^s; AR(2) ρ₁ = a₁/(1 − a₂) y su γ₀; MA(1) ρ₁ = β/(1 + β²); ARMA(1, 1) (2.34)."""
    e = 0.0
    g = autocovarianzas(0.7, 0.0, 0.0)
    e = max(e, float(np.abs(g[1:] / g[0] - 0.7 ** np.arange(1, 21)).max()), abs(g[0] - 1 / 0.51))
    g = autocovarianzas(0.7, -0.49, 0.0)
    e = max(e, abs(g[1] / g[0] - 0.7 / 1.49), abs(g[0] - (1.49 / 0.51) / ((0.7 - 0.49 - 1) * (-0.49 - 0.7 - 1))))
    g = autocovarianzas(0.0, 0.0, -0.7)
    e = max(e, abs(g[1] / g[0] + 0.7 / 1.49), float(np.abs(g[2:]).max()))
    for a, b in ((0.5, 0.4), (-0.7, -0.7), (0.9, -0.3)):
        g = autocovarianzas(a, 0.0, b)
        e = max(e, abs(g[1] / g[0] - (1 + a * b) * (a + b) / (1 + b * b + 2 * a * b)), abs(g[0] - (1 + b * b + 2 * a * b) / (1 - a * a)))
    return e < 1e-12, f"cuatro familias frente a su fórmula: error máximo {e:.0e}"


def _v_ma_infinita():
    """Con los pesos c_i (c_0 = 1, c_1 = a₁ + β₁, c_i = a₁c_{i−1} + a₂c_{i−2}): γ_s = σ² Σ c_i c_{i+s} (2.18), sin Yule-Walker."""
    peor = 0.0
    for a1, a2, b in ((0.7, -0.49, 0.5), (-0.7, 0.0, -0.7), (0.9, -0.9, 0.9), (0.9, 0.0, -0.9)):
        c = [1.0, a1 + b]
        for _ in range(2000):
            c.append(a1 * c[-1] + a2 * c[-2])
        c = np.array(c)
        g = autocovarianzas(a1, a2, b)
        peor = max(peor, max(abs(float(c[s:] @ c[:len(c) - s]) - g[s]) for s in range(0, 11)))
    w = [1.0, 2.1]
    for _ in range(4):
        w.append(1.6 * w[-1] - 0.9 * w[-2])
    return peor < 1e-9 and np.allclose(w[2:6], [2.46, 2.046, 1.06, -0.146], atol=6e-4), \
        f"autocovarianzas por la suma de pesos (error máximo {peor:.0e}); los pesos de la hoja de trabajo 2.1: {', '.join(f'{v:.3f}' for v in w)}"


def _v_regresion():
    """φ_ss es el coeficiente de y_{t−s} al regresar y_t sobre sus s retardos: se resuelve el sistema con la matriz de autocorrelaciones."""
    peor = 0.0
    for c in ((0.7, 0.0, 0.0), (0.7, -0.49, 0.0), (0.0, 0.0, -0.7), (0.6, -0.3, 0.5)):
        g = autocovarianzas(*c)
        rho, phi = g[1:] / g[0], parciales(g[1:] / g[0])
        r0 = np.append(1.0, rho)
        for s in range(1, 9):
            R = r0[np.abs(np.subtract.outer(np.arange(s), np.arange(s)))]
            peor = max(peor, abs(np.linalg.solve(R, rho[:s])[-1] - phi[s - 1]))
    corte = max(abs(parciales(autocovarianzas(0.7, -0.49, 0.0)[1:] / autocovarianzas(0.7, -0.49, 0.0)[0])[2:8]))
    return peor < 1e-10 and corte < 1e-12, f"32 regresiones: φ_ss coincide (error máximo {peor:.0e}); en un AR(2) la PACF se corta tras el retardo 2 ({corte:.0e})"


def _v_simulacion():
    """Series largas de los cinco procesos de la figura 2.2: r_s y la varianza caen sobre las teóricas."""
    peor = 0.0
    for c in ((0.7, 0.0, 0.0), (-0.7, 0.0, 0.0), (0.0, 0.0, -0.7), (0.7, -0.49, 0.0), (-0.7, 0.0, -0.7)):
        y = _serie(*c, 60000, 7)[500:]
        g = autocovarianzas(*c)
        peor = max(peor, float(np.abs(acf_muestral(y, 8) - g[1:9] / g[0]).max()), abs(y.var() / g[0] - 1))
    return peor < 0.03, f"59 500 observaciones de cada proceso: la mayor diferencia en ACF o varianza es {peor:.3f}"


def _v_muestra_obra():
    """Lo que la obra vio en sus muestras de 100 (r₁ = 0,74, r₂ = 0,58 y r₃ = 0,47 del AR(1); r₁ = 0,47, r₂ = −0,16 y φ₂₂ = −0,48 del AR(2)) cae en lo que
    dan 400 muestras; y con ruido blanco |r₁| pasa de 2T^{−1/2} cerca del 5% de las veces."""
    def lote(c, n=400):
        R = np.array([acf_muestral(_serie(*c, 100, s), 3) for s in range(1, n + 1)])
        return R, np.array([parciales(r)[1] for r in R])
    A, _f = lote((0.7, 0.0, 0.0))
    B, fb = lote((0.7, -0.49, 0.0))
    dentro = lambda v, x: np.quantile(v, 0.005) < x < np.quantile(v, 0.995)
    ok = all(dentro(A[:, j], x) for j, x in enumerate((0.74, 0.58, 0.47))) and dentro(B[:, 0], 0.47) and dentro(B[:, 1], -0.16) and dentro(fb, -0.48)
    W, _g = lote((0.0, 0.0, 0.0), 1000)
    f = float(np.mean(np.abs(W[:, 0]) > 0.2))
    return bool(ok and 0.02 < f < 0.07), f"AR(1): r₁ entre {np.quantile(A[:, 0], .005):.2f} y {np.quantile(A[:, 0], .995):.2f}; ruido blanco: |r₁| > 0,2 en el {100 * f:.1f}% de 1000 muestras"


MODELO = Modelo(
    id="e199", nivel=17, nombre="Procesos AR, MA y ARMA: la ACF y la PACF",
    xlabel="Retardo $s$", ylabel="Autocorrelación",
    parametros=[
        Parametro("a1", _P0["a1"], -0.9, 0.9, 0.1, "Coeficiente a₁", grupo="parte autorregresiva", unidad="", definicion="peso del valor anterior de la serie"),
        Parametro("a2", _P0["a2"], -0.9, 0.0, 0.01, "Coeficiente a₂", grupo="parte autorregresiva", unidad="", definicion="peso del valor de dos periodos antes"),
        Parametro("b1", _P0["b1"], -0.9, 0.9, 0.1, "Coeficiente β₁", grupo="media móvil", unidad="", definicion="peso de la perturbación anterior"),
        Parametro("T", _P0["T"], 50, 400, 10, "Observaciones T", grupo="muestra", unidad="periodos", definicion="largo de la serie simulada"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="muestra", unidad="", definicion="qué serie simulada se usa"),
        Parametro("vista", _P0["vista"], 0, 3, 1, "Gráfico (0, 1 teórica; 2, 3 muestral)", grupo="gráfico", unidad="",
                  definicion="0: ACF teórica; 1: PACF teórica; 2: ACF de la muestra; 3: PACF de la muestra"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Viendo solo una serie, ¿cómo se adivina de qué proceso viene: si recuerda sus valores pasados, sus perturbaciones pasadas o las dos cosas?",
        contexto="El método de Box y Jenkins identifica el modelo comparando las autocorrelaciones de la muestra con las teóricas de cada proceso. La ACF y la PACF de los AR y los MA "
                 "son casi imágenes en espejo.",
        autores="Box y Jenkins (1976), según la exposición de Enders (2015), capítulo 2.",
        supuestos=["ε es ruido blanco de varianza σ².", "Las raíces características están dentro del círculo unidad: la serie es estacionaria.", "La simulación parte de y₀ = 0."],
        variables=[("a₁, a₂, β₁", "coeficientes — exógenos"), ("γ_s, ρ_s", "autocovarianza y autocorrelación de retardo s — endógenas"), ("φ_ss", "autocorrelación parcial — endógena"),
                   ("r_s", "autocorrelación de la muestra"), ("T", "observaciones — exógena")],
        ecuaciones=[
            Ecuacion("y_t = a_1\\,y_{t-1} + a_2\\,y_{t-2} + \\varepsilon_t + \\beta_1\\,\\varepsilon_{t-1}", "proceso ARMA(2, 1)", "la serie recuerda sus dos valores anteriores y la perturbación anterior",
                     Fuente(9609, "55", 67, "consider the restrictions necessary to ensure that an ARMA", "proceso"), "(2.16)", relacion="literal"),
            Ecuacion("\\gamma_0 = \\frac{\\sigma^2}{1 - a_1^2}, \\qquad \\gamma_s = \\frac{\\sigma^2\\,a_1^s}{1 - a_1^2} \\quad \\Rightarrow \\quad \\rho_s = a_1^s", "AR(1)", "la memoria se apaga en progresión geométrica",
                     Fuente(9609, "60", 72, "Forming the autocorrelations by dividing each", "AR(1)"), "(2.14)", relacion="literal"),
            Ecuacion("\\rho_1 = a_1\\,\\rho_0 + a_2\\,\\rho_1, \\qquad \\rho_s = a_1\\,\\rho_{s-1} + a_2\\,\\rho_{s-2}", "AR(2)", "las autocorrelaciones cumplen la misma ecuación en diferencias que la serie",
                     Fuente(9609, "61", 73, "by solving the difference equation", "AR(2)"), "(2.29)", relacion="literal",
                     notacion="la primera igualdad es la (2.28), en la misma página"),
            Ecuacion("\\rho_1 = \\frac{\\beta}{1 + \\beta^2}, \\qquad \\rho_s = 0 \\quad (s > 1)", "MA(1)", "solo hay memoria de un periodo: la ACF se corta",
                     Fuente(9609, "62", 74, "it can be immediately seen that the ACF is simply", "MA(1)"), "s. n.", relacion="literal"),
            Ecuacion("\\rho_1 = \\frac{(1 + a_1\\beta_1)(a_1 + \\beta_1)}{1 + \\beta_1^2 + 2\\,a_1\\beta_1}, \\qquad \\rho_s = a_1\\,\\rho_{s-1} \\quad (s \\geq 2)", "ARMA(1, 1)", "arranca en un valor propio y después decae como un AR(1)",
                     Fuente(9609, "63", 75, "Form the ratio", "ARMA(1, 1)"), "(2.34)", relacion="literal"),
            Ecuacion("\\gamma_0 = a_1\\gamma_1 + a_2\\gamma_2 + \\sigma^2 + \\beta_1(a_1 + \\beta_1)\\,\\sigma^2, \\quad \\gamma_1 = a_1\\gamma_0 + a_2\\gamma_1 + \\beta_1\\sigma^2, \\quad \\gamma_2 = a_1\\gamma_1 + a_2\\gamma_0",
                     "Yule-Walker del ARMA(2, 1)", "tres ecuaciones lineales que dan las tres primeras autocovarianzas",
                     Fuente(9609, "63", 75, "Using the now-familiar procedure, we find the", "Yule-Walker"), "(2.30)", relacion="algebra",
                     pasos="se multiplica (2.16) por y_t, y_{t−1} e y_{t−2} y se toma esperanza, como en (2.24) y (2.30) a (2.32); el término a₂ añade a₂γ₂, a₂γ₁ y a₂γ₀, y E(ε_{t−1}y_t) = (a₁ + β₁)σ²"),
            Ecuacion("\\phi_{11} = \\rho_1, \\qquad \\phi_{22} = \\frac{\\rho_2 - \\rho_1^2}{1 - \\rho_1^2}, \\qquad \\phi_{ss} = \\frac{\\rho_s - \\sum_{j=1}^{s-1}\\phi_{s-1,j}\\,\\rho_{s-j}}{1 - \\sum_{j=1}^{s-1}\\phi_{s-1,j}\\,\\rho_j}",
                     "autocorrelación parcial", "la correlación con el retardo s, descontados los de en medio; los demás coeficientes son φ_sj = φ_{s−1,j} − φ_ss φ_{s−1,s−j}",
                     Fuente(9609, "65", 77, "One can form the partial autocorrelations from the", "PACF"), "(2.37)", relacion="literal",
                     notacion="las dos primeras son la (2.35) y la (2.36), en la misma página; la tercera vale desde s = 3"),
            Ecuacion("r_s = \\frac{\\sum_{t=s+1}^{T}(y_t - \\bar y)(y_{t-s} - \\bar y)}{\\sum_{t=1}^{T}(y_t - \\bar y)^2}", "autocorrelación muestral", "lo que se calcula con datos",
                     Fuente(9609, "67", 79, "The sample autocorrelation function", "autocorrelación muestral"), "(2.40)", relacion="literal"),
            Ecuacion("Q = T\\,(T+2)\\,\\sum_{k=1}^{s}\\frac{r_k^2}{T-k}", "Ljung-Box", "el contraste conjunto de que las s primeras son cero",
                     Fuente(9609, "68", 80, "Ljung and Box (1978) reported superior small sample performance", "Q"), "(2.42)", relacion="literal")],
        derivacion=["E(y_t\\,y_{t-s}) = a_1\\,E(y_{t-1}\\,y_{t-s}) + a_2\\,E(y_{t-2}\\,y_{t-s}) + E(\\varepsilon_t\\,y_{t-s})",
                    "E(\\varepsilon_t\\,y_t) = \\sigma^2, \\qquad E(\\varepsilon_t\\,y_{t-s}) = 0 \\; (s > 0)",
                    "\\gamma_1 = a_1\\,\\gamma_0 + a_2\\,\\gamma_1, \\qquad \\gamma_s = a_1\\,\\gamma_{s-1} + a_2\\,\\gamma_{s-2}",
                    "\\text{dividiendo entre } \\gamma_0: \\quad \\rho_1 = \\frac{a_1}{1 - a_2}, \\qquad \\rho_2 = \\frac{a_1^2}{1 - a_2} + a_2"],
        intuicion="En un AR cada valor arrastra a los siguientes: la ACF se apaga poco a poco, pero una vez descontado lo intermedio solo quedan tantos retardos como tiene el modelo. En un MA "
                  "la perturbación se olvida de golpe: la ACF se corta y es la PACF la que se apaga.",
        equilibrio="Con raíces dentro del círculo unidad las autocorrelaciones convergen a cero: sin cambiar de signo si son reales positivas, alternándolo si son negativas y en ondas si son complejas.",
        limitaciones=["Con cien datos la ACF de la muestra se aparta bastante de la teórica.", "Entre muchas autocorrelaciones, alguna pasa de dos errores estándar por puro azar.",
                      "Los rangos dejan fuera los procesos no estacionarios.", "El valor p de Q es el de una serie observada, sin coeficientes estimados."],
        evolucion="Si una raíz llega a uno la serie no es estacionaria y hay que diferenciarla (e202); el contraste de raíz unitaria está en econometría (r26). Con varias series, los vectores autorregresivos (r28). La "
                  "tendencia y la estación se separan antes (e193).",
        fuentes=[Fuente(9609, "54", 66, "must be less than unity in absolute value", "estacionariedad"),
                 Fuente(9609, "66", 78, "The ACF of an ARMA", "regla de la ACF"),
                 Fuente(9609, "67", 79, "the researcher might try an MA(1) model", "identificación"),
                 Fuente(9609, "71", 83, "The first step might be to compare", "Box-Jenkins")],
        graficos=[FuenteGrafica("reproduce", Fuente(9609, "61", 73, "Theoretical ACF and PACF Patterns", "ACF y PACF teóricas"),
                                "F I G U R E 2.2", "retardo en el horizontal y autocorrelación en el vertical",
                                "el contorno de una barra por retardo, del 1 al 8, con la ACF o la PACF del proceso elegido; los cinco procesos de la figura son la base y cuatro escenarios"),
                  FuenteGrafica("reproduce", Fuente(9609, "71", 83, "ACF and PACF for Two Simulated Processes", "ACF y PACF muestrales"),
                                "F I G U R E 2.3", "retardo en el horizontal y autocorrelación en el vertical",
                                "el contorno de una barra por retardo con la ACF o la PACF de una serie simulada de T observaciones (la obra dibuja también el retardo 0, que siempre vale 1)")],
    ),
    escenarios=[
        Escenario("ar1_negativo", "AR(1) con a₁ = −0,7", {"a1": -0.7},
                  "El signo se alterna: un valor alto tiende a ir seguido de uno bajo, y las autocorrelaciones oscilan apagándose.",
                  cadena=["a₁ < 0", "ρ_s = a₁^s cambia de signo", "oscila y se apaga", "la PACF solo tiene el retardo 1"],
                  fuente=Fuente(9609, "60", 72, "the autocorrelations will follow a dampened oscillatory path around zero", "AR(1) negativo")),
        Escenario("ma1", "MA(1) con β₁ = −0,7", {"a1": 0.0, "b1": -0.7},
                  "La ACF tiene una sola barra, −0,47: la perturbación se recuerda un periodo y nada más.",
                  cadena=["solo pesa ε_{t−1}", "γ₁ = βσ²", "γ_s = 0 desde s = 2", "ACF cortada"],
                  fuente=Fuente(9609, "62", 74, "The third graph on the left-hand side", "MA(1)")),
        Escenario("ma1_parcial", "la PACF del MA(1)", {"a1": 0.0, "b1": -0.7, "vista": 1.0},
                  "La PACF no se corta: decae en progresión geométrica, porque un MA(1) equivale a un AR de infinitos retardos.",
                  cadena=["MA(1) = AR(∞)", "todos los retardos pesan", "PACF que se apaga", "espejo del AR(1)"],
                  fuente=Fuente(9609, "65", 77, "the PACF coefficients exhibit a geometrically decaying pattern", "PACF del MA(1)")),
        Escenario("ar2", "AR(2) con a₁ = 0,7 y a₂ = −0,49", {"a2": -0.49},
                  "Las raíces son complejas: las autocorrelaciones hacen una onda que se apaga.",
                  cadena=["discriminante negativo", "raíces complejas de módulo 0,7", "la ACF oscila", "se apaga porque 0,7 < 1"],
                  fuente=Fuente(9609, "62", 74, "Since the discriminant", "AR(2)")),
        Escenario("arma11", "ARMA(1, 1) con a₁ = −0,7 y β₁ = −0,7", {"a1": -0.7, "b1": -0.7},
                  "Ni la ACF ni la PACF se cortan: las dos se apagan, y ρ₁ es −0,8445, más fuerte que la del AR(1) solo.",
                  cadena=["dos fuentes de memoria", "ρ₁ depende de a₁ y β₁", "después decae a razón −0,7", "ni ACF ni PACF cortadas"],
                  fuente=Fuente(9609, "63", 75, "the ACF for an ARMA(1, 1) process is such that the magnitude of", "ARMA(1, 1)")),
        Escenario("muestra", "ACF de una muestra de 100 del AR(1)", {"vista": 2.0},
                  "La muestra imita la ACF teórica con irregularidades: r₁ se aparta de 0,7 y los retardos lejanos no son cero exacto.",
                  cadena=["100 datos", "r_s estima ρ_s con error", "dos errores estándar = 0,2", "se compara el dibujo, no cada barra"],
                  fuente=Fuente(9609, "71", 83, "You should take a minute to compare the ACF and PACF to those of the", "muestra")),
    ],
    verificaciones=[
        Verificacion("la hoja de trabajo 2.2 (ARMA(1, 1))", _v_hoja),
        Verificacion("AR(1), AR(2), MA(1) y ARMA(1, 1) frente a su fórmula", _v_formulas),
        Verificacion("autocovarianzas por la forma MA infinita", _v_ma_infinita),
        Verificacion("la PACF es una regresión sobre los retardos", _v_regresion),
        Verificacion("series largas simuladas", _v_simulacion),
        Verificacion("las muestras de 100 de la obra", _v_muestra_obra),
    ],
)
