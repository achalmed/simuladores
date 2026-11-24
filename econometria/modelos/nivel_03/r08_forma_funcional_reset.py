"""simuladores/econometria/modelos/nivel_03/r08_forma_funcional_reset.py — forma funcional y contraste RESET (sección III).

El ejemplo de la función de costos de Gujarati y Porter: el costo verdadero es cúbico en la producción x,
  m(x) = 141,7667 + 63,4776x − 12,9615x² + 0,9396x³   (7.10.6)
y se ajusta una recta, Ŷ = λ₁ + λ₂X (13.4.6). Los residuos frente a Ŷ dibujan una curva (figura 13.2) y RESET la contrasta:
  Y = β₁ + β₂X + β₃Ŷ² + β₄Ŷ³ + u (13.4.7),  F = [(R²_nueva − R²_vieja)/2]/[(1 − R²_nueva)/(n − 4)] (8.4.18)
`k` gradúa cuánta de la curvatura se conserva (0: la verdad es una recta; 1: el costo cúbico). `om` omite además una
variable cuya media es lineal en x: RESET no la ve.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS, _NMAX = 5000, 100
# Tabla 7.4 de Gujarati y Porter (p. 211): costo total Y de producir X = 1, …, 10.
_COSTO = np.array([193, 226, 240, 244, 257, 260, 274, 297, 350, 420], float)


def _m(x):
    return 141.7667 + 63.4776 * x - 12.9615 * x ** 2 + 0.9396 * x ** 3


def _base(columnas):
    return np.linalg.qr(np.column_stack(columnas))[0]


def _diseno(n):
    """(x, parte lineal de m, curvatura que la recta no recoge, base del espacio que añade RESET: cuadrado y cubo)."""
    x = np.linspace(1.0, 10.0, n)
    Q = _base([np.ones(n), x, x ** 2, x ** 3])
    m = _m(x)
    lineal = Q[:, :2] @ (Q[:, :2].T @ m)
    return x, lineal, m - lineal, Q


def _n(p):
    return int(round(p["n"]))


def _muestra(p):
    """La muestra que se dibuja: y = recta + k·curvatura + ω·z + σ·e, con z = 0,5x + w."""
    n = _n(p)
    x, lineal, curva, _Q = _diseno(n)
    e, w = np.random.default_rng(_mc.SEMILLA + 8).standard_normal((2, _NMAX))
    return x, lineal + p["k"] * curva + p["om"] * (0.5 * x + w[:n]) + p["sigma"] * e[:n]


def _reset(x, y, q):
    """(F, R² vieja, R² nueva, ŷ, residuos, ajuste de los residuos por la regresión de RESET), con regresiones explícitas."""
    n, u = len(x), np.ones(len(x))
    X = np.column_stack([u, x])
    aj = X @ np.linalg.solve(X.T @ X, X.T @ y)
    z = (aj - aj.mean()) / (aj.std() or 1.0)                       # ŷ tipificado: mismas potencias, sin problemas de escala
    W = _base([u, x] + [z ** j for j in range(2, 2 + q)])
    an = W @ (W.T @ y)
    sst, s0, s1 = np.sum((y - y.mean()) ** 2), np.sum((y - aj) ** 2), np.sum((y - an) ** 2)
    r0, r1 = 1 - s0 / sst, 1 - s1 / sst
    return ((r1 - r0) / q) / ((1 - r1) / (n - 2 - q)), r0, r1, aj, y - aj, an - aj


@lru_cache(maxsize=32)
def _ruido(n, reps=_REPS, semilla=_mc.SEMILLA + 81):
    """Proyección de los errores sobre la base de RESET (cuadrado, cubo) y suma de cuadrados fuera de las cuatro columnas."""
    Q = _diseno(n)[3]
    E = np.random.default_rng(semilla).standard_normal((reps, n))
    c = E @ Q
    return c, np.einsum("ij,ij->i", E, E) - np.sum(c * c, axis=1)


def _rechazo(p, k, reps=_REPS, semilla=_mc.SEMILLA + 81):
    """Frecuencia con que RESET rechaza al 5 % con curvatura k (con un solo regresor, ŷ² y ŷ³ generan el mismo espacio que x² y x³)."""
    n, q = _n(p), int(round(p["q"]))
    x, _l, curva, Q = _diseno(n)
    c, resto = _ruido(n, reps, semilla)
    s = np.sqrt(p["sigma"] ** 2 + p["om"] ** 2)                    # la omitida aporta a la recta y ruido independiente
    g = k * (Q[:, 2:].T @ curva)
    a = g + s * c[:, 2:]
    red = np.sum(a[:, :q] ** 2, axis=1)
    sse = np.sum(a[:, q:] ** 2, axis=1) + s * s * resto
    return float(np.mean((red / q) / (sse / (n - 2 - q)) > _mc.f_critico(q, n - 2 - q)))


def _resultados(p):
    n, q = _n(p), int(round(p["q"]))
    x, y = _muestra(p)
    f, r0, r1, *_resto = _reset(x, y, q)
    return {"R² del modelo lineal (vieja)": r0, "R² con las potencias de ŷ (nueva)": r1, "F de RESET de la muestra": f,
            "p-valor de RESET": 1 - _mc.cdf_f(f, q, n - 2 - q), "tamaño de RESET con k = 0 (%)": 100 * _rechazo(p, 0.0),
            "potencia de RESET (%)": 100 * _rechazo(p, p["k"]),
            "curvatura / ruido": p["k"] * float(np.sqrt(np.mean(_diseno(n)[2] ** 2))) / float(np.hypot(p["sigma"], p["om"]))}


def _curvas(p):
    n, q = _n(p), int(round(p["q"]))
    x, y = _muestra(p)
    f, r0, r1, aj, e, curva = _reset(x, y, q)
    orden = np.argsort(aj)
    r = _resultados(p)
    ext = np.array([aj.min(), aj.max()])
    return {"lineas": {"residuos $\\hat u_i$": (aj[orden], e[orden], config.AZUL2),
                       "lo que añaden las potencias de $\\hat Y$": (aj[orden], curva[orden], config.ROJO),
                       "cero": (ext, np.zeros(2), config.GRIS)},
            "anotacion": (f"RESET: $F = {f:.1f}$,  p = {r['p-valor de RESET']:.3f}\n"
                          f"$R^2$: recta {r0:.4f},  con las potencias {r1:.4f}\n"
                          f"en muchas muestras rechaza {r['potencia de RESET (%)']:.0f} %  (con $k = 0$, {r['tamaño de RESET con k = 0 (%)']:.1f} %)")}


def _ecuaciones_calibradas(p):
    n, q = _n(p), int(round(p["q"]))
    x, y = _muestra(p)
    f, r0, r1, *_r = _reset(x, y, q)
    b = np.polyfit(x, y, 1)
    x0, lineal, curva, _Q = _diseno(n)
    c = np.polyfit(x0, lineal + p["k"] * curva, 3)
    return [f"m(X) = {c[3]:.2f} + {c[2]:.2f}\\,X + ({c[1]:.2f})\\,X^2 + {c[0]:.4f}\\,X^3 \\quad (k = {p['k']:.1f})",
            f"\\hat Y = {b[1]:.2f} + {b[0]:.2f}\\,X, \\quad R^2 = {r0:.4f}",
            f"F = \\frac{{({r1:.4f} - {r0:.4f})/{q}}}{{(1 - {r1:.4f})/{n - 2 - q}}} = {f:.2f}",
            f"F_{{0.05}}({q}, {n - 2 - q}) = {_mc.f_critico(q, n - 2 - q):.2f}"]


_P0 = {"n": 20.0, "k": 1.0, "sigma": 8.0, "q": 2.0, "om": 0.0}


def _v_gujarati():
    """El ejemplo resuelto: R² de 0,8409 y 0,9983 con los datos de la tabla 7.4, y F = 284,4035 (13.4.10)."""
    x = np.arange(1.0, 11.0)
    f, r0, r1, *_r = _reset(x, _COSTO, 2)
    b = np.polyfit(x, _COSTO, 1)
    cub = np.polyfit(x, _COSTO, 3)
    ok = (abs(r0 - 0.8409) < 6e-5 and abs(r1 - 0.9983) < 6e-5 and abs(f - 284.4035) < 1e-3
          and abs(b[0] - 19.933) < 6e-4 and abs(b[1] - 166.467) < 6e-4 and np.allclose(cub[::-1], [141.7667, 63.4776, -12.9615, 0.9396], atol=6e-5))
    return ok, f"recta {b[1]:.3f} + {b[0]:.3f}X, R² {r0:.4f} y {r1:.4f}, F = {f:.4f} (284,4035); cúbica {np.round(cub[::-1], 4)}"


def _v_wooldridge():
    """p-valores de los dos RESET de Wooldridge (p. 278): F(2, 82) = 4,67 → 0,012 y 2,56 → 0,084."""
    p1, p2 = 1 - _mc.cdf_f(4.67, 2, 82), 1 - _mc.cdf_f(2.56, 2, 82)
    return abs(p1 - 0.012) < 5e-4 and abs(p2 - 0.084) < 6e-4, f"p(4,67) = {p1:.4f}; p(2,56) = {p2:.4f} (0,012 y 0,084)"


def _v_explicito():
    """La frecuencia por proyecciones coincide, muestra a muestra, con las regresiones explícitas con ŷ² y ŷ³."""
    n = 20
    x, lineal, curva, Q = _diseno(n)
    E = np.random.default_rng(91).standard_normal((300, n))
    dif = 0
    for q in (1, 2):
        c = E @ Q
        resto = np.sum(E * E, axis=1) - np.sum(c * c, axis=1)
        a = 0.25 * (Q[:, 2:].T @ curva) + 8 * c[:, 2:]
        F = (np.sum(a[:, :q] ** 2, axis=1) / q) / ((np.sum(a[:, q:] ** 2, axis=1) + 64 * resto) / (n - 2 - q))
        exp = np.array([_reset(x, lineal + 0.25 * curva + 8 * E[i], q)[0] for i in range(300)])
        dif = max(dif, float(np.abs(F / exp - 1).max()))
    return dif < 1e-6, f"600 estadísticos F: diferencia relativa máxima {dif:.0e}"


def _v_tamano():
    R, det, peor = 40000, [], 0.0
    for q in (1.0, 2.0):
        for om in (0.0, 10.0):
            r = _rechazo(dict(_P0, q=q, om=om), 0.0, R, 92)
            peor = max(peor, abs(r - 0.05) / _mc.ee_prop(0.05, R))
            det.append(f"q = {q:.0f}, ω = {om:.0f}: {r:.4f}")
    return peor < 4, "; ".join(det) + f" — tamaño 5 %, con o sin la variable omitida lineal (máximo {peor:.1f} errores estándar)"


def _v_potencia():
    """Potencia simulada frente a la F no central con Λ = k²·g'g/σ²."""
    from modelos.nivel_02.r05_inferencia_t_f import _potencia_f
    R, p = 40000, dict(_P0, sigma=25.0)
    x, _l, curva, Q = _diseno(20)
    g = Q[:, 2:].T @ curva
    r, teo = _rechazo(p, 0.6, R, 93), _potencia_f(0.36 * float(g @ g) / 625, 2, 16, _mc.f_critico(2, 16))
    return abs(r - teo) < 4 * _mc.ee_prop(teo, R), f"k = 0,6 y σ = 25: simulada {r:.4f}, F no central {teo:.4f} ± {4 * _mc.ee_prop(teo, R):.4f}"


MODELO = Modelo(
    id="r08", nivel=3, nombre="Forma funcional: los residuos frente al ajuste y el contraste RESET",
    xlabel="Costo ajustado por la recta ($\\hat Y$)", ylabel="Residuos ($\\hat u_i$)",
    parametros=[
        Parametro("k", _P0["k"], 0, 1.5, 0.1, "Curvatura verdadera k", grupo="proceso generador", unidad="veces la de Gujarati",
                  definicion="parte de la curvatura del costo cúbico que conserva la verdad; con 0 es una recta"),
        Parametro("sigma", _P0["sigma"], 1, 40, 1, "Desviación del error σ", grupo="proceso generador", unidad="u. de costo",
                  definicion="desviación del error del costo"),
        Parametro("om", _P0["om"], 0, 30, 1, "Efecto de una variable omitida ω", grupo="proceso generador", unidad="u. de costo",
                  definicion="efecto de una variable que se omite y cuya media es lineal en la producción"),
        Parametro("n", _P0["n"], 10, _NMAX, 2, "Tamaño de la muestra n", grupo="contraste", unidad="observaciones",
                  definicion="niveles de producción observados, igualmente espaciados entre 1 y 10"),
        Parametro("q", _P0["q"], 1, 2, 1, "Potencias de Ŷ en RESET", grupo="contraste", unidad="restricciones",
                  definicion="1: solo Ŷ²; 2: Ŷ² y Ŷ³"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el costo verdadero se curva y se ajusta una recta, ¿lo delatan los residuos, y qué error de "
                 "especificación no delatan nunca?",
        contexto="Ramsey (1969) propuso un contraste que no exige decir cuál es la alternativa: si el modelo lineal está "
                 "bien, ninguna función no lineal de los regresores debería ayudar, y las potencias de los valores "
                 "ajustados resumen muchas a la vez. El ejemplo es la función de costos de corto plazo de Gujarati y Porter.",
        autores="Ramsey (1969).",
        supuestos=["El modelo lineal es la hipótesis nula; su error es normal, independiente y homocedástico.",
                   "Producción fija, igualmente espaciada entre 1 y 10.",
                   "La curvatura omitida es la del costo cúbico estimado en la obra, graduada por k."],
        variables=[("\\hat Y", "costo ajustado por la recta"), ("\\hat u_i", "residuos de la recta"),
                   ("R^2_{nueva}, R^2_{vieja}", "con y sin las potencias de Ŷ"),
                   ("k, \\sigma, \\omega", "curvatura, ruido y variable omitida — exógenos"), ("n, q", "muestra y contraste")],
        ecuaciones=[
            Ecuacion("\\hat Y = 141.7667 + 63.4776X - 12.9615X^2 + 0.9396X^3", "costo verdadero",
                     "la función cúbica estimada en la obra, que aquí genera los datos",
                     Fuente(865, "212", 236, "Cuando la regresión polinomial de tercer grado se ajustó a los datos de la tabla"), "(7.10.6)", relacion="literal"),
            Ecuacion("\\hat Y = 166.467 + 19.933X", "función lineal de costos", "la recta que se ajusta por error",
                     Fuente(865, "480", 504, "tenemos los siguientes resultados"), "(13.4.8)", relacion="literal"),
            Ecuacion("Y = \\beta_1 + \\beta_2X + \\beta_3\\hat Y^2 + \\beta_4\\hat Y^3 + u", "regresión de RESET",
                     "las potencias de Ŷ como regresoras adicionales",
                     Fuente(865, "480", 504, "que indica que se pueden introducir"), "(13.4.7)", relacion="literal"),
            Ecuacion("F = \\frac{(R^2_{nueva} - R^2_{vieja})/m}{(1 - R^2_{nueva})/(n - k)}", "estadístico F",
                     "m: número de regresoras nuevas; k: número de parámetros del modelo nuevo (no es la curvatura k del deslizador)",
                     Fuente(865, "480", 504, "para averiguar si el incremento en"), "(8.4.18)", relacion="literal",
                     notacion="en la obra m y k van en palabras; aquí m = q y k = 2 + q"),
        ],
        derivacion=["H_0: \\; Y = \\beta_1 + \\beta_2X + u, \\quad \\hat Y = \\hat\\beta_1 + \\hat\\beta_2X",
                    "\\hat Y^2, \\hat Y^3 \\; \\mathrm{son\\ polinomios\\ en\\ } X: \\; \\mathrm{generan\\ } X^2, X^3",
                    "F = \\frac{(SSR_{vieja} - SSR_{nueva})/q}{SSR_{nueva}/(n - 2 - q)} = \\frac{(R^2_{nueva} - R^2_{vieja})/q}{(1 - R^2_{nueva})/(n - 2 - q)}",
                    "z = 0.5\\,x + w: \\; E(z|x) \\; \\mathrm{lineal\\ en\\ } x \\;\\Rightarrow\\; \\mathrm{omitir\\ } z \\mathrm{\\ no\\ añade\\ curvatura}"],
        intuicion="Una recta mal puesta sobre una curva deja residuos con dibujo: con este costo, positivos en los extremos y "
                  "negativos en el medio. RESET pregunta si ese dibujo se explica con potencias de lo ajustado. Una variable omitida que "
                  "va en línea recta con x no deja dibujo: la recta la absorbe, y RESET no tiene nada que ver.",
        equilibrio="Con k = 0 el rechazo es exactamente 5 % con errores normales; al crecer k o n, o bajar σ, tiende a 1.",
        limitaciones=["Rechazar no dice qué forma usar: RESET no da una alternativa.",
                      "No detecta variables omitidas con media lineal en las incluidas, ni heterocedasticidad.",
                      "Con errores heterocedásticos el F pierde su tamaño y hace falta una versión robusta (r12).",
                      "El costo cúbico es el estimado por Gujarati y Porter; el error y la omitida son ilustrativos."],
        evolucion="Usa el F de r05. Elegir entre formas es selección de modelos (r09); la variable omitida está en r06.",
        fuentes=[Fuente(865, "480", 504, "Los pasos de RESET son los siguientes",
                        "el procedimiento, las ecuaciones (13.4.7) y (8.4.18) y la figura 13.2"),
                 Fuente(1208, "277", 301, "RESET adds polynomials in the OLS fitted values to equation (9.2) to detect",
                        "la idea del contraste y su F"),
                 Fuente(1208, "278", 302, "RESET has no power for detecting omitted variables whenever they have",
                        "qué no detecta; los dos p-valores publicados"),
                 Fuente(455, "643", 648, "The simplest version of RESET involves regressing yt on Xt to obtain fitted values",
                        "la versión con un solo término")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(865, "480", 504, "estimados de la función lineal de costos"), "FIGURA 13.2",
                          "Ŷ en el horizontal, residuos en el vertical",
                          "los residuos de la recta, unidos en el orden de Ŷ, y el eje cero; la roja es lo que añaden las "
                          "potencias de Ŷ según (13.4.7)"),
        ],
    ),
    escenarios=[
        Escenario("la_recta_es_correcta", "la verdad es una recta (k = 0)", {"k": 0.0},
                  "Ninguna función no lineal de x ayuda: los residuos no tienen dibujo y RESET rechaza el 5 % de "
                  "las veces.",
                  cadena=["k = 0", "E(u|x) = 0", "potencias de Ŷ inútiles", "rechazo del 5 %"],
                  fuente=Fuente(1208, "277", 301, "no nonlinear functions of the independent variables should be significant")),
        Escenario("una_potencia", "RESET solo con Ŷ² (versión simple)", {"q": 1.0},
                  "Con un solo término el contraste es el t de Ŷ²: recoge la parte cuadrática y deja en los "
                  "residuos la cúbica; F baja de 105 a 12, pero con esta curvatura aún rechaza siempre.",
                  cadena=["q de 2 a 1", "solo Ŷ²", "queda la parte cúbica", "F menor"],
                  fuente=Fuente(455, "643", 648, "The test statistic is the ordinary t statistic")),
        Escenario("variable_omitida", "la verdad es lineal, pero se omite una variable con media lineal en x (k = 0; ω = 15)", {"k": 0.0, "om": 15.0},
                  "La pendiente estimada queda sesgada (23,3 en la muestra, frente a 18,5 sin omitir nada) y RESET no se entera: "
                  "rechaza el 5 % de las veces. Solo mira la forma funcional.",
                  cadena=["se omite z", "E(z|x) lineal", "la recta absorbe su efecto", "residuos sin dibujo", "RESET sin potencia"],
                  fuente=Fuente(1208, "278", 302, "RESET has no power for detecting omitted variables whenever they have")),
    ],
    verificaciones=[
        Verificacion("ejemplo resuelto de Gujarati y Porter (costos)", _v_gujarati),
        Verificacion("p-valores publicados (Wooldridge)", _v_wooldridge),
        Verificacion("proyecciones = regresiones auxiliares explícitas", _v_explicito),
        Verificacion("tamaño exacto, también con una omitida lineal", _v_tamano),
        Verificacion("potencia = F no central", _v_potencia),
    ],
)
