"""simuladores/estadistica/modelos/nivel_20/e226_sesgo_varianza.py — sobreajuste, sesgo y varianza (sección XX).

Los polinomios del ejemplo 9.5 de Deisenroth, Faisal y Ong: x ~ U[−5, 5], y = −sen(x/5) + cos(x) + ε, ε ~ N(0, σ²), σ = 0,2:
  RMSE de entrenamiento y de prueba según el grado M
  Err(x₀) = σ² + [f(x₀) − E f̂(x₀)]² + ‖h(x₀)‖² σ²     (mínimos cuadrados con las x fijas: ruido, sesgo al cuadrado y varianza)
  validación cruzada dejando uno fuera: CV = (1/n) Σ [(y_i − ŷ_i)/(1 − h_i)]²
Reúne los temas e143 (sobreajuste), e226 y e228 (validación cruzada) del temario.
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_XT = np.linspace(-5, 5, 200)
_G = 10                                                             # grados 0 … 9


def f(x):
    return -np.sin(x / 5) + np.cos(x)


def base_pol(x, M):
    """Polinomios de Legendre de grado 0 … M sobre [−5, 5]: el mismo espacio que 1, x, …, x^M, pero bien condicionado."""
    return np.polynomial.legendre.legvander(np.asarray(x) / 5, M)


@lru_cache(maxsize=64)
def _datos(N, sigma, semilla):
    g = np.random.default_rng(9500 + semilla)
    x = g.uniform(-5, 5, N)
    return x, f(x) + sigma * g.standard_normal(N), f(_XT) + sigma * g.standard_normal(200)


def pesos(x, xt, M):
    """(H_t, h): la matriz que lleva las y a los ajustes en xt, y el apalancamiento de cada dato."""
    Q, R = np.linalg.qr(base_pol(x, M))
    B = np.linalg.solve(R.T, base_pol(xt, M).T).T                   # base_pol(xt)·R⁻¹
    return B @ Q.T, (Q ** 2).sum(1)


@lru_cache(maxsize=64)
def _barrido(N, sigma, semilla):
    """Por grado: RMSE de entrenamiento, RMSE de prueba, √CV, sesgo² medio y varianza media en la rejilla."""
    x, y, yt = _datos(N, sigma, semilla)
    sal = np.zeros((5, _G))
    for M in range(_G):
        H, h = pesos(x, _XT, M)
        Q, _r = np.linalg.qr(base_pol(x, M))
        r = y - Q @ (Q.T @ y)
        sal[0, M] = math.sqrt(float((r ** 2).mean()))
        sal[1, M] = math.sqrt(float(((yt - H @ y) ** 2).mean()))
        sal[2, M] = math.sqrt(float(((r / np.maximum(1 - h, 1e-9)) ** 2).mean()))
        sal[3, M] = float(((f(_XT) - H @ f(x)) ** 2).mean())
        sal[4, M] = sigma ** 2 * float((H ** 2).sum(1).mean())
    return sal


def _leer(p):
    return int(round(p["M"])), (int(round(p["N"])), round(p["sigma"], 6), int(round(p["semilla"]))), int(round(p["vista"]))


def _resultados(p):
    M, k, _v = _leer(p)
    s = _barrido(*k)
    return {"RMSE de entrenamiento": float(s[0, M]), "RMSE de prueba": float(s[1, M]), "RMSE por validación cruzada": float(s[2, M]),
            "grado con menor error de prueba": float(s[1].argmin()), "grado que elige la validación cruzada": float(s[2, :9].argmin()),
            "sesgo al cuadrado medio": float(s[3, M]), "varianza media": float(s[4, M]), "error esperado": float(k[1] ** 2 + s[3, M] + s[4, M])}


def _recortar(y, tope):
    """(grados, valores) hasta donde la curva sale por arriba del gráfico, con el corte en el tope."""
    x = np.arange(len(y)).astype(float)
    alto = np.nonzero(y > tope)[0]
    if not len(alto) or alto[0] == 0:
        return x[:alto[0] if len(alto) else None], y[:alto[0] if len(alto) else None]
    j = alto[0]
    c = x[j - 1] + (tope - y[j - 1]) / (y[j] - y[j - 1])
    return np.append(x[:j], c), np.append(y[:j], tope)


def _curvas(p):
    M, k, v = _leer(p)
    s, r = _barrido(*k), _resultados(p)
    if v == 0:
        return {"lineas": {"error de entrenamiento": (*_recortar(s[0], 10.0), config.AZUL2), "error de prueba": (*_recortar(s[1], 10.0), config.DORADO)},
                "anotacion": (f"grado {M}: entrenamiento {r['RMSE de entrenamiento']:.2f}, prueba {r['RMSE de prueba']:.3g}\n"
                              f"menor error de prueba: grado {r['grado con menor error de prueba']:.0f}\n"
                              f"validación cruzada: grado {r['grado que elige la validación cruzada']:.0f}")}
    if v == 1:
        x, y, _yt = _datos(*k)
        H, _h = pesos(x, _XT, M)
        a = H @ y
        a = np.where(np.abs(a) > 4, np.nan, a)
        return {"lineas": {"ajuste de máxima verosimilitud": (_XT, a, config.AZUL2)}, "puntos": [(float(a1), float(b1), "") for a1, b1 in zip(x, y)]}
    tot = k[1] ** 2 + s[3] + s[4]
    g = np.arange(_G).astype(float)
    return {"lineas": {"sesgo al cuadrado": (*_recortar(s[3], 2.5), config.AZUL2), "varianza": (*_recortar(s[4], 2.5), config.DORADO),
                       "ruido $\\sigma^2$": (g, np.full(_G, k[1] ** 2), config.GRIS), "error esperado": (*_recortar(tot, 2.5), config.ROJO)},
            "anotacion": f"grado {M}: sesgo² {r['sesgo al cuadrado medio']:.3f}, varianza {r['varianza media']:.3g}\nerror esperado: {r['error esperado']:.3g}"}


def _ecuaciones_calibradas(p):
    M, k, _v = _leer(p)
    r = _resultados(p)
    return [f"y_n = -\\mathrm{{sen}}(x_n/5) + \\cos(x_n) + \\varepsilon_n, \\qquad \\varepsilon_n \\sim N(0,\\; {k[1]:g}^2), \\qquad N = {k[0]}",
            f"M = {M}: \\quad RMSE_{{entr}} = {r['RMSE de entrenamiento']:.4f}, \\quad RMSE_{{prueba}} = {r['RMSE de prueba']:.4g}, \\quad \\sqrt{{CV}} = {r['RMSE por validación cruzada']:.4g}",
            f"{k[1] ** 2:.4f} + {r['sesgo al cuadrado medio']:.4f} + {r['varianza media']:.4g} = {r['error esperado']:.4g}"]


_P0 = {"M": 4.0, "N": 10.0, "sigma": 0.2, "semilla": 6.0, "vista": 0.0}


def _v_figura():
    """Lo que dice la obra de su figura 9.6: el error de entrenamiento no sube nunca, el de grado 9 es cero con N = 10, y los grados muy altos generalizan mal."""
    sube, cero, mal, mejor = 0, 0.0, 0, []
    for s in range(1, 101):
        b = _barrido(10, 0.2, s)
        sube += int(np.any(np.diff(b[0]) > 1e-9))
        cero = max(cero, b[0, 9])
        mal += int(b[1, 9] > b[1, 4])
        mejor.append(int(b[1].argmin()))
    return sube == 0 and cero < 1e-6 and mal > 90 and np.median(mejor) in (4, 5), \
        f"100 muestras: el error de entrenamiento no sube en ninguna; el grado 9 es peor que el 4 en {mal}; el mejor grado mediano es {np.median(mejor):.0f}"


def _v_monte_carlo():
    """Sesgo², varianza y error esperado por (7.11) frente a 20 000 conjuntos de entrenamiento con las mismas x."""
    x, _y, _yt = _datos(15, 0.2, 3)
    g, peor, n = np.random.default_rng(226), 0.0, 20000
    Y = f(x) + 0.2 * g.standard_normal((n, 15))
    for M in (1, 4, 6):
        H, _h = pesos(x, _XT, M)
        F_ = Y @ H.T
        v, b = F_.var(0).mean(), ((F_.mean(0) - f(_XT)) ** 2).mean()
        s = _barrido(15, 0.2, 3)
        e = ((F_ + 0 - f(_XT)) ** 2).mean() + 0.04
        peor = max(peor, abs(v / s[4, M] - 1), abs(b - s[3, M]) / (s[3, M] + s[4, M]), abs(e / (0.04 + s[3, M] + s[4, M]) - 1))
    return peor < 0.03, f"grados 1, 4 y 6: sesgo², varianza y error simulados difieren de la fórmula como mucho un {100 * peor:.1f}%"


def _v_loo():
    """(5.2): el atajo de la validación cruzada frente a reajustar n veces."""
    peor = 0.0
    for N, M, s in ((20, 3, 1), (12, 5, 4), (30, 7, 2)):
        x, y, _t = _datos(N, 0.2, s)
        e = []
        for i in range(N):
            q = np.arange(N) != i
            c = np.linalg.lstsq(base_pol(x[q], M), y[q], rcond=None)[0]
            e.append(float((y[i] - base_pol(x[i:i + 1], M) @ c)[0]) ** 2)
        peor = max(peor, abs(math.sqrt(np.mean(e)) / _barrido(N, 0.2, s)[2, M] - 1))
    return peor < 1e-6, f"tres casos, 62 reajustes: el atajo coincide (diferencia relativa máxima {peor:.0e})"


def _v_varianza_media():
    """(7.12): promediada en los propios datos, la varianza del ajuste es p σ²/N; y no depende de f."""
    peor = 0.0
    for N, M in ((10, 4), (25, 7), (40, 2)):
        x, _y, _t = _datos(N, 0.3, 5)
        H, h = pesos(x, x, M)
        peor = max(peor, abs(0.09 * (H ** 2).sum(1).mean() - (M + 1) * 0.09 / N), float(np.abs(np.diag(H) - h).max()))
    return peor < 1e-9, f"varianza media en los datos = (M + 1)σ²/N en tres casos (error máximo {peor:.0e})"


def _v_compromiso():
    """Al subir el grado el sesgo² medio en los datos baja y la varianza sube, siempre."""
    ok = True
    for s in range(1, 21):
        x, _y, _t = _datos(30, 0.2, s)
        b, v = [], []
        for M in range(_G):
            H, _h = pesos(x, x, M)
            b.append(((f(x) - H @ f(x)) ** 2).mean())
            v.append((H ** 2).sum(1).mean())
        ok = ok and bool(np.all(np.diff(b) < 1e-12) and np.all(np.diff(v) > 0))
    return ok, "20 muestras y diez grados: sesgo² no creciente y varianza creciente"


MODELO = Modelo(
    id="e226", nivel=20, nombre="Sobreajuste: el compromiso entre sesgo y varianza",
    xlabel="Grado del polinomio $M$ (o $x$)", ylabel="RMSE (o $y$, o error cuadrático)",
    parametros=[
        Parametro("M", _P0["M"], 0, 8, 1, "Grado del polinomio M", grupo="modelo", unidad="", definicion="grado del polinomio que se ajusta"),
        Parametro("N", _P0["N"], 10, 60, 5, "Datos de entrenamiento N", grupo="datos", unidad="datos", definicion="observaciones con que se ajusta"),
        Parametro("sigma", _P0["sigma"], 0.05, 0.6, 0.05, "Ruido σ", grupo="datos", unidad="", definicion="desviación estándar del ruido"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué datos de entrenamiento y de prueba se usan"),
        Parametro("vista", _P0["vista"], 0, 2, 1, "Gráfico (0 RMSE, 1 ajuste, 2 sesgo)", grupo="gráfico", unidad="",
                  definicion="0: errores de entrenamiento y de prueba por grado; 1: datos y ajuste; 2: sesgo², varianza y error esperado por grado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un polinomio de grado alto pasa por todos los puntos. ¿Por qué predice peor que otro que no pasa por ninguno?",
        contexto="Lo que importa de un modelo es cómo predice datos que no ha visto. El error de prueba se descompone en un ruido que nadie puede evitar, el sesgo de un modelo demasiado "
                 "rígido y la varianza de uno demasiado flexible.",
        autores="Ejemplo de Deisenroth, Faisal y Ong (2020), sección 9.2.2; descomposición de Hastie, Tibshirani y Friedman (2008), sección 7.3; validación cruzada de James y otros (2023).",
        supuestos=["El ruido es normal, independiente y de la misma varianza.", "Para el sesgo y la varianza, las x de entrenamiento están fijas y el azar es el de las y.",
                   "La prueba se hace en 200 puntos igualmente espaciados de [−5, 5]."],
        variables=[("f(x)", "función verdadera"), ("M", "grado — exógeno"), ("RMSE", "raíz del error cuadrático medio — endógena"), ("sesgo², varianza", "partes del error esperado — endógenas"), ("σ, N", "ruido y tamaño — exógenos")],
        ecuaciones=[
            Ecuacion("y_n = -\\mathrm{sen}(x_n/5) + \\cos(x_n) + \\varepsilon, \\qquad x_n \\sim U[-5, 5], \\quad \\varepsilon \\sim N(0,\\, 0.2^2)", "de dónde salen los datos", "una curva suave más ruido",
                     Fuente(9797, "297", 303, "The dataset consists of N", "los datos"), "Example 9.5", relacion="literal"),
            Ecuacion("RMSE = \\sqrt{\\frac{1}{N}\\,\\sum_{n=1}^{N}\\left(y_n - \\phi^{T}(x_n)\\,\\theta\\right)^2}", "raíz del error cuadrático medio", "el error típico, en las unidades de y",
                     Fuente(9797, "298", 304, "we often use the root mean", "RMSE"), "(9.23)", relacion="literal"),
            Ecuacion("Err(x_0) = \\sigma_\\varepsilon^2 + [E\\hat f(x_0) - f(x_0)]^2 + E[\\hat f(x_0) - E\\hat f(x_0)]^2", "ruido + sesgo² + varianza", "las tres partes del error de predicción en un punto",
                     Fuente(9796, "223", 242, "The first term is the variance of the target around its true mean", "descomposición"), "(7.9)", relacion="literal"),
            Ecuacion("Err(x_0) = \\sigma_\\varepsilon^2 + [f(x_0) - E\\hat f_p(x_0)]^2 + \\|h(x_0)\\|^2\\,\\sigma_\\varepsilon^2, \\qquad h(x_0) = X(X^{T}X)^{-1}x_0", "en mínimos cuadrados",
                     "la varianza depende de los pesos con que cada dato entra en el ajuste",
                     Fuente(9796, "224", 243, "the N -vector of linear weights that produce", "mínimos cuadrados"), "(7.11)", relacion="literal"),
            Ecuacion("\\frac{1}{N}\\,\\sum_{i=1}^{N} Err(x_i) = \\sigma_\\varepsilon^2 + \\frac{1}{N}\\,\\sum_{i=1}^{N}[f(x_i) - E\\hat f(x_i)]^2 + \\frac{p}{N}\\,\\sigma_\\varepsilon^2", "error dentro de la muestra",
                     "cada parámetro añade σ²/N de varianza",
                     Fuente(9796, "224", 243, "model complexity is directly related to the num", "en los datos"), "(7.12)", relacion="literal"),
            Ecuacion("CV_{(n)} = \\frac{1}{n}\\,\\sum_{i=1}^{n}\\left(\\frac{y_i - \\hat y_i}{1 - h_i}\\right)^2", "validación cruzada dejando uno fuera", "estima el error de prueba sin datos de prueba y con un solo ajuste",
                     Fuente(9795, "202", 213, "an amazing shortcut makes the cost of LOOCV the same as that", "validación cruzada"), "(5.2)", relacion="literal")],
        derivacion=["E[(Y - \\hat f)^2] = E[(f + \\varepsilon - \\hat f)^2] = \\sigma_\\varepsilon^2 + E[(f - \\hat f)^2]",
                    "f - \\hat f = (f - E\\hat f) - (\\hat f - E\\hat f)",
                    "E[(f - \\hat f)^2] = (f - E\\hat f)^2 + E[(\\hat f - E\\hat f)^2]",
                    "\\hat f(x_0) = h(x_0)^{T}\\,y \\quad \\Rightarrow \\quad Var(\\hat f(x_0)) = \\sigma_\\varepsilon^2\\,\\|h(x_0)\\|^2"],
        intuicion="Un grado bajo no puede seguir la curva: se equivoca siempre igual, y eso es sesgo. Un grado alto persigue el ruido: con otros datos habría salido otra curva, y eso es "
                  "varianza. El error de entrenamiento solo ve lo primero.",
        equilibrio="El mejor grado es el que equilibra los dos. Con más datos la varianza baja y conviene un grado mayor.",
        limitaciones=["Con x fijas no se cuenta la variación que añade sortear también las x.", "La validación cruzada elige con ruido: no siempre acierta el mejor grado.",
                      "Las curvas se cortan donde salen del gráfico, como en la obra.", "La muestra se simula: la de la obra no está impresa.", "El control llega al grado 8; las curvas, al 9."],
        evolucion="Otra forma de quitar varianza es encoger los coeficientes (e229) o promediar árboles (e233). El sesgo y la varianza de un estimador están en e86; los criterios AIC y BIC, "
                  "en econometría (r09).",
        fuentes=[Fuente(9797, "299", 305, "For fourth-order", "el mejor grado"),
                 Fuente(9797, "299", 305, "these high-degree polynomials oscillate wildly", "sobreajuste"),
                 Fuente(9795, "35", 46, "Generally, more flexible", "flexibilidad"),
                 Fuente(9795, "36", 47, "This is referred to as a", "compromiso")],
        graficos=[FuenteGrafica("reproduce", Fuente(9797, "300", 306, "curve in Figure 9.6) never increases when the degree of the polynomial in", "errores por grado"),
                                "Figure 9.6", "grado del polinomio en el horizontal y RMSE en el vertical", "las dos curvas, de entrenamiento y de prueba, cortadas en 10 como el marco de la figura"),
                  FuenteGrafica("reproduce", Fuente(9797, "299", 305, "shows a number of polynomial fits determined by maximum", "ajustes"),
                                "Figure 9.5", "x en el horizontal e y en el vertical", "los datos y el ajuste del grado elegido (la figura trae los grados 0, 1, 3, 4, 6 y 9)"),
                  FuenteGrafica("deriva", Fuente(9796, "224", 243, "the N -vector of linear weights that produce", "sesgo y varianza"),
                                "(7.11)", "grado en el horizontal y error cuadrático en el vertical",
                                "sesgo², varianza, ruido y su suma, promediados en la rejilla de prueba; la figura 2.12 de James y otros dibuja las mismas cuatro curvas para funciones que no publica",
                                busqueda=[9797, 9796, 9795])],
    ),
    escenarios=[
        Escenario("grado_bajo", "una recta (grado 1)", {"M": 1.0, "vista": 1.0},
                  "La recta no puede doblarse: queda lejos de los datos y de la función verdadera. Es sesgo, y no lo arreglan más datos.",
                  cadena=["modelo rígido", "↑ sesgo", "↓ varianza", "mal ajuste y mala predicción"],
                  fuente=Fuente(9797, "299", 305, "fit the data poorly and, hence, are poor representations", "grado bajo")),
        Escenario("grado_alto", "grado 8 con diez datos", {"M": 8.0, "vista": 1.0},
                  "Pasa casi por todos los puntos y oscila entre ellos: el error de entrenamiento es casi nulo y el de prueba, enorme.",
                  cadena=["modelo muy flexible", "persigue el ruido", "↓ error de entrenamiento", "↑ error de prueba"],
                  fuente=Fuente(9797, "299", 305, "such that we suffer from overfitting", "grado alto")),
        Escenario("sesgo_y_varianza", "las partes del error esperado", {"vista": 2.0, "N": 30.0},
                  "Con treinta datos el sesgo² cae de golpe en el grado 4 y la varianza sube despacio: el mínimo del error esperado está donde se compensan.",
                  cadena=["↑ grado", "↓ sesgo²", "↑ varianza", "error en forma de U"],
                  fuente=Fuente(9795, "35", 46, "as we use more flexible methods, the variance will", "compromiso")),
    ],
    verificaciones=[
        Verificacion("lo que muestra la figura 9.6", _v_figura),
        Verificacion("sesgo² y varianza frente a simulación", _v_monte_carlo),
        Verificacion("validación cruzada: atajo y reajustes", _v_loo),
        Verificacion("la varianza media es pσ²/N", _v_varianza_media),
        Verificacion("sesgo² decreciente y varianza creciente", _v_compromiso),
    ],
)
