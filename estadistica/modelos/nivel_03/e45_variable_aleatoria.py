"""simuladores/estadistica/modelos/nivel_03/e45_variable_aleatoria.py — la variable aleatoria (sección III).

Cuatro variables X (dos discretas y dos continuas) y su transformación lineal Y = c + dX, con masa o densidad, función
de distribución, esperanza y varianza:
  1 dado justo (1…6)   2 librería {0, 13,7, 17}   3 uniforme (0, 6)   4 exponencial de media 2
  F(y) = P(Y ≤ y);  P(a < Y ≤ b) = F(b) − F(a);  E(Y) = c + dE(X);  Var(Y) = d²Var(X)
Reúne los temas e45 (variable aleatoria), e46 (discreta), e47 (continua), e48 (distribución acumulada) y e49 (esperanza
y varianza) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_DISCRETAS = {1: (np.arange(1.0, 7.0), np.full(6, 1 / 6)),
              2: (np.array([0.0, 13.7, 17.0]), np.array([0.20, 0.55, 0.25]))}           # ingreso por alumno, en 10 dólares
_NOMBRE = {1: "dado justo", 2: "ingreso de la librería por alumno", 3: "uniforme en (0, 6)", 4: "exponencial de media 2"}
_MOMENTOS = {1: (3.5, 35 / 12), 2: (11.785, 36.593275), 3: (3.0, 3.0), 4: (2.0, 4.0)}      # E(X), Var(X)


def _leer(p):
    t = int(round(p["tipo"]))
    return t, p["c"], p["d"], min(p["a"], p["b"]), max(p["a"], p["b"])


def _cdf_x(t, x):
    """F_X(x) = P(X ≤ x), de un arreglo."""
    x = np.atleast_1d(np.asarray(x, float))
    if t in _DISCRETAS:
        v, pr = _DISCRETAS[t]
        return np.sum(pr[None, :] * (v[None, :] <= x[:, None] + 1e-12), axis=1)
    return np.clip(x / 6, 0, 1) if t == 3 else 1 - np.exp(-np.clip(x, 0, None) / 2)


def _cdf(p, y):
    t, c, d, _a, _b = _leer(p)
    return _cdf_x(t, (np.asarray(y, float) - c) / d)


def _pdf_x(t, x):
    x = np.asarray(x, float)
    return np.where((x >= 0) & (x <= 6), 1 / 6, 0.0) if t == 3 else np.where(x >= 0, 0.5 * np.exp(-np.clip(x, 0, None) / 2), 0.0)


def _mediana(p):
    """El menor y con F(y) ≥ 1/2."""
    t, c, d, _a, _b = _leer(p)
    if t in _DISCRETAS:
        v, pr = _DISCRETAS[t]
        m = float(v[np.searchsorted(np.cumsum(pr), 0.5 - 1e-12)])
    else:
        m = 3.0 if t == 3 else 2 * math.log(2)
    return c + d * m


def _masa_en(p, y):
    """P(Y = y): 0 en una variable continua."""
    t, c, d, _a, _b = _leer(p)
    if t not in _DISCRETAS:
        return 0.0
    v, pr = _DISCRETAS[t]
    return float(pr[np.abs(c + d * v - y) < 1e-9].sum())


def _resultados(p):
    t, c, d, a, b = _leer(p)
    ex, vx = _MOMENTOS[t]
    return {"esperanza E(Y)": c + d * ex,
            "varianza Var(Y)": d * d * vx,
            "desviación estándar": d * math.sqrt(vx),
            "mediana": _mediana(p),
            "F(b) = P(Y ≤ b)": float(_cdf(p, b)[0]),
            "P(a < Y ≤ b) = F(b) − F(a)": float(_cdf(p, b)[0] - _cdf(p, a)[0]),
            "P(Y = b)": _masa_en(p, b)}


def _curvas(p):
    t, c, d, a, b = _leer(p)
    r = _resultados(p)
    xs = np.linspace(-1, {1: 7.5, 2: 19.0, 3: 7.5, 4: 11.5}[t], 500)
    ys = c + d * xs
    if t in _DISCRETAS:
        v, pr = _DISCRETAS[t]
        x = np.repeat(c + d * v, 3)
        y = np.column_stack([np.zeros_like(pr), pr, np.zeros_like(pr)]).ravel()
        lineas = {"masa $P(Y=y)$": (x, y, config.ROJO)}
    else:
        lineas = {"densidad $f(y)$": (ys, _pdf_x(t, xs) / d, config.ROJO)}
    lineas["acumulada $F(y)$"] = (ys, _cdf_x(t, xs), config.AZUL2)
    lineas["esperanza"] = (np.array([r["esperanza E(Y)"]] * 2), np.array([0.0, 1.0]), config.GRIS)
    return {"lineas": lineas,
            "puntos": [(b, r["F(b) = P(Y ≤ b)"], f"F({b:g}) = {r['F(b) = P(Y ≤ b)']:.2f}")],
            "anotacion": (f"X: {_NOMBRE[t]};  Y = {c:g} + {d:g} X\n"
                          f"E(Y) = {r['esperanza E(Y)']:.2f},  desviación {r['desviación estándar']:.2f}\n"
                          f"P({a:g} < Y ≤ {b:g}) = {r['P(a < Y ≤ b) = F(b) − F(a)']:.3f}")}


def _ecuaciones_calibradas(p):
    t, c, d, a, b = _leer(p)
    ex, vx = _MOMENTOS[t]
    r = _resultados(p)
    return [f"E(Y) = {c:g} + {d:g}\\,({ex:.2f}) = {r['esperanza E(Y)']:.2f}",
            f"\\mathrm{{Var}}(Y) = {d:g}^2\\,({vx:.2f}) = {r['varianza Var(Y)']:.2f}",
            f"P({a:g} < Y \\leq {b:g}) = F({b:g}) - F({a:g}) = {r['P(a < Y ≤ b) = F(b) − F(a)']:.3f}"]


_P0 = {"tipo": 1.0, "c": 0.0, "d": 1.0, "a": 2.0, "b": 4.0}


def _v_masa_total():
    u = np.linspace(0, 80, 400001)
    integral = [float(np.sum((f[1:] + f[:-1]) / 2) * (u[1] - u[0])) for f in (_pdf_x(3, u), _pdf_x(4, u))]
    sumas = [pr.sum() for _v, pr in _DISCRETAS.values()]
    ok = max(abs(x - 1) for x in sumas) < 1e-12 and abs(integral[0] - 1) < 1e-4 and abs(integral[1] - 1) < 1e-6
    return ok, (f"las masas suman {sumas[0]:.4f} y {sumas[1]:.4f}; las densidades integran {integral[0]:.4f} y {integral[1]:.4f}: "
                "son distribuciones válidas")


def _v_momentos():
    """E(X) = ∫(1−F) y E(X²) = 2∫x(1−F) para X ≥ 0: solo con la acumulada, sin masa ni densidad."""
    peor, u = 0.0, np.linspace(0, 120, 1200001)
    for t in (1, 2, 3, 4):
        s = 1 - (_cdf_x(t, u) if t > 2 else np.concatenate([_cdf_x(t, w) for w in np.array_split(u, 12)]))
        h = u[1] - u[0]
        e1, e2 = float(np.sum(s) * h), float(np.sum(2 * u * s) * h)
        peor = max(peor, abs(e1 - _MOMENTOS[t][0]), abs(e2 - e1 ** 2 - _MOMENTOS[t][1]))
    return peor < 2e-3, f"E(X) = ∫(1−F) y Var(X) = 2∫x(1−F) − E(X)² en las cuatro variables (error máximo {peor:.1e})"


def _v_simulacion():
    """Transformada inversa: Y = c + d·F⁻¹(U) reproduce media, varianza y P(a<Y≤b)."""
    u, peor = np.random.default_rng(45).random(200000), 0.0
    for t in (1, 2, 3, 4):
        if t in _DISCRETAS:
            v, pr = _DISCRETAS[t]
            x = v[np.searchsorted(np.cumsum(pr) - 1e-12, u).clip(0, len(v) - 1)]
        else:
            x = 6 * u if t == 3 else -2 * np.log1p(-u)
        a, b = (3.0, 30.0) if t == 2 else (3.0, 7.0)
        p = dict(_P0, tipo=t, c=1.0, d=2.0, a=a, b=b)
        y, r, n = 1 + 2 * x, _resultados(p), len(u)
        f = float(np.mean((y > a) & (y <= b)))
        q = r["P(a < Y ≤ b) = F(b) − F(a)"]
        m4 = float(np.mean((y - y.mean()) ** 4))
        peor = max(peor, abs(y.mean() - r["esperanza E(Y)"]) / (y.std() / math.sqrt(n)),
                   abs(y.var() - r["varianza Var(Y)"]) / math.sqrt((m4 - y.var() ** 2) / n),
                   abs(f - q) / math.sqrt(q * (1 - q) / n))
    return peor < 4, f"200 000 sorteos por transformada inversa con Y = 1 + 2X: todo a {peor:.1f} errores estándar como mucho"


def _v_extremos():
    disc = _resultados(dict(_P0, a=2.0, b=4.0))
    cont = _resultados(dict(_P0, tipo=3.0))
    cerrado = disc["P(a < Y ≤ b) = F(b) − F(a)"] + _masa_en(_P0, 2.0)
    ok = abs(disc["P(a < Y ≤ b) = F(b) − F(a)"] - 2 / 6) < 1e-12 and abs(cerrado - 3 / 6) < 1e-12 and cont["P(Y = b)"] == 0
    return ok and abs(cont["P(a < Y ≤ b) = F(b) − F(a)"] - 2 / 6) < 1e-12, \
        ("en el dado P(2 < X ≤ 4) = 2/6 y P(2 ≤ X ≤ 4) = 3/6: incluir el extremo importa; en la uniforme, no, porque "
         "cada punto tiene probabilidad 0")


def _v_saltos():
    v, pr = _DISCRETAS[2]
    saltos = _cdf_x(2, v) - _cdf_x(2, v - 1e-6)
    pend = (_cdf_x(4, np.array([1.5 + 1e-5])) - _cdf_x(4, np.array([1.5 - 1e-5]))) / 2e-5
    return float(np.max(np.abs(saltos - pr))) < 1e-12 and abs(float(pend[0]) - float(_pdf_x(4, 1.5))) < 1e-6, \
        "los saltos de F son la masa (discreta) y su pendiente es la densidad (continua)"


MODELO = Modelo(
    id="e45", nivel=3, nombre="La variable aleatoria: masa, densidad, acumulada, esperanza y varianza",
    xlabel="Valor de $Y$", ylabel="Probabilidad o densidad",
    parametros=[
        Parametro("tipo", _P0["tipo"], 1, 4, 1, "Variable X (1 dado · 2 librería · 3 uniforme · 4 exponencial)",
                  grupo="distribución", definicion="1 y 2 son discretas (dado; 0, 137 o 170 dólares, en decenas); 3 y 4, continuas"),
        Parametro("c", _P0["c"], -3, 5, 0.5, "Traslado c", grupo="transformación",
                  definicion="constante que se suma: mueve la distribución sin cambiar su dispersión"),
        Parametro("d", _P0["d"], 0.5, 3, 0.25, "Escala d", grupo="transformación",
                  definicion="factor que multiplica a X: cambia la media en d y la varianza en d²"),
        Parametro("a", _P0["a"], -3, 20, 0.5, "Extremo a", grupo="intervalo", definicion="extremo inferior (excluido) del intervalo"),
        Parametro("b", _P0["b"], -3, 20, 0.5, "Extremo b", grupo="intervalo", definicion="extremo superior (incluido) del intervalo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué hace falta saber de una cantidad incierta para calcular cualquier probabilidad sobre ella, y qué resume su "
                 "esperanza y su varianza?",
        contexto="Una variable aleatoria asigna un número a cada resultado del experimento (e35). Se "
                 "estudia por su distribución: la masa si toma valores sueltos, la densidad si toma un continuo de valores, y la "
                 "función de distribución, que sirve para las dos.",
        autores="Los axiomas: Kolmogórov (1933), en Rincón; las definiciones de masa, densidad y acumulada: Blitzstein y Hwang.",
        supuestos=["Las cuatro variables tienen esperanza y varianza finitas.", "Y es una función lineal creciente de X (d > 0)."],
        variables=[("X, Y = c + dX", "variable aleatoria y su transformación lineal"),
                   ("P(Y = y), f(y)", "masa (discreta) y densidad (continua)"),
                   ("F(y)", "función de distribución acumulada"),
                   ("E, Var", "esperanza y varianza — endógenas")],
        ecuaciones=[
            Ecuacion("F_X(x) = P(X \\leq x)", "función de distribución",
                     "crece de 0 a 1; salta donde hay masa y sube de forma continua donde hay densidad",
                     Fuente(9802, "121", 138, "The cumulative distribution function (CDF) of an r.v. X is the function", "CDF"), "Definition 3.6.1", relacion="literal",
                     notacion="X → Y"),
            Ecuacion("P(a < X \\leq b) = F(b) - F(a) = \\int_a^b f(x)\\,dx", "probabilidad de un intervalo",
                     "en la continua, el área bajo la densidad; en la discreta, la suma de las masas",
                     Fuente(9802, "215", 232, "we simply integrate the PDF from a to b", "intervalo"), "s. n.", relacion="literal",
                     notacion="X → Y"),
            Ecuacion("E(X) = \\sum_x x f(x), \\quad E(X) = \\int_{-\\infty}^{\\infty} x f(x)\\,dx", "esperanza",
                     "promedio de los valores ponderado por su probabilidad; la segunda es la (2.12)",
                     Fuente(383, "125", 131, "suponiendo que esta suma es absolutamente convergente", "esperanza discreta"), "(2.11)", relacion="literal",
                     notacion="la segunda, la integral, es la (2.12), p. 126 (hoja 132)"),
            Ecuacion("\\mathrm{Var}(X) = E(X - EX)^2", "varianza",
                     "la distancia cuadrática media a la esperanza; con Y = c + dX es d² veces la de X",
                     Fuente(9802, "171", 188, "the variance tells us how spread out the distribution is", "varianza"), "Definition 4.6.1", relacion="literal")],
        derivacion=["E(c+dX) = \\sum_x (c+dx)\\,P(X=x) = c\\sum_x P(X=x) + d\\sum_x x\\,P(X=x) = c + dE(X)",
                    "(c+dX) - E(c+dX) = d\\,(X-\\mu)",
                    "\\mathrm{Var}(c+dX) = E[d^2 (X-\\mu)^2] = d^2\\,\\mathrm{Var}(X)",
                    "\\mathrm{Var}(X) = E(X^2 - 2\\mu X + \\mu^2) = E(X^2) - 2\\mu^2 + \\mu^2 = E(X^2) - \\mu^2"],
        intuicion="La densidad no es una probabilidad: puede pasar de 1, y la probabilidad es el área. La acumulada es el idioma "
                  "común: en la discreta sube por escalones y en la continua por una rampa. La esperanza es el centro de masa del "
                  "dibujo; el dado la tiene en 3,5, que no es una cara.",
        equilibrio="La distribución queda determinada por F; de ella salen la masa (los saltos), la densidad (la pendiente), la "
                   "mediana (donde F cruza 1/2) y todos los momentos.",
        limitaciones=["Hay variables sin esperanza (Cauchy, e64) y otras que mezclan masa y densidad.",
                      "La esperanza y la varianza no determinan la distribución: dos muy distintas pueden compartirlas.",
                      "Las cuatro distribuciones son ilustrativas."],
        evolucion="Formaliza el espacio muestral (e35) y la media ponderada (e20). Las familias con nombre vienen después: binomial "
                  "y Poisson (e50), exponencial y gamma (e55), normal (e58); la esperanza como promedio de largo plazo es la ley "
                  "de los grandes números (e64).",
        fuentes=[Fuente(9802, "121", 138, "The height of a jump in the CDF at x is equal to the value",
                        "la acumulada y su relación con la masa"),
                 Fuente(9802, "215", 232, "we simply integrate the PDF from a to b",
                        "densidad y probabilidad de un intervalo"),
                 Fuente(383, "126", 132, "un número que indica el promedio ponderado de los diferentes valores",
                        "la esperanza, discreta y continua")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "121", 138, "The height of the vertical bar P (X = 2) in the PMF",
                                           "masa y acumulada de una discreta"),
                                "FIGURE 3.8", ejes="valor x (x); masa y acumulada (y), en la obra en dos paneles",
                                como="la masa y la acumulada de la variable discreta; con la uniforme y la exponencial, la densidad y la acumulada (Figures 5.6 y 5.12); la vertical de la esperanza es su punto de equilibrio")],
    ),
    escenarios=[
        Escenario("libreria", "el ingreso de la librería por alumno (0, 137 o 170 dólares)", {"tipo": 2.0, "a": 0.0, "b": 14.0},
                  "El ingreso esperado es 117,85 dólares (11,785 decenas), una cantidad que ningún alumno gasta: es el punto de "
                  "equilibrio de la distribución, y con cien alumnos, el ingreso total esperado (11 785) entre cien.",
                  cadena=["masas 0,20, 0,55 y 0,25", "0(0,20) + 13,7(0,55) + 17(0,25)", "E = 11,785",
                          "mediana 13,7: el cero arrastra la media"],
                  fuente=Fuente(11085, "129", 129, "Probability distribution for the bookstore’s revenue from one student", "el ingreso esperado, 117,85")),
        Escenario("continua", "el mismo intervalo con una uniforme continua", {"tipo": 3.0},
                  "P(2 < X ≤ 4) vuelve a ser 2/6, pero ahora P(X = 4) = 0 y da igual incluir los extremos: la probabilidad es "
                  "un área.", cadena=["masas sueltas → densidad 1/6", "F pasa de escalones a rampa", "P(X = 4) = 0",
                                      "P(2 < X ≤ 4) = área = 2/6"],
                  fuente=Fuente(9802, "221", 238, "there are intervals of the same length that have different probabilities", "la uniforme")),
        Escenario("exponencial", "una espera (exponencial de media 2)", {"tipo": 4.0},
                  "La media (2) supera a la mediana (1,39): la mitad espera menos de 1,39, pero algunas esperas largas suben el "
                  "promedio.", cadena=["densidad decreciente", "mediana 2 ln 2 = 1,39", "media 2", "desviación 2, igual a la media"],
                  fuente=Fuente(9802, "239", 256, "Exponential r.v.s are defined to have support", "la exponencial")),
        Escenario("escala", "cambio de unidades: Y = 1 + 2X", {"c": 1.0, "d": 2.0},
                  "La media pasa de 3,5 a 8 y la desviación se duplica; sumar 1 no cambia la dispersión. La varianza se "
                  "multiplica por 4.", cadena=["d = 2, c = 1", "E(Y) = 1 + 2(3,5) = 8", "Var(Y) = 4 Var(X)",
                                               "el intervalo (2, 4] ahora contiene solo la cara 1"],
                  fuente=Fuente(9802, "128", 145, "trying to get the PMF of 2X by multiplying the PMF of X", "la distribución de 2X")),
    ],
    verificaciones=[
        Verificacion("la masa suma 1 y la densidad integra 1", _v_masa_total),
        Verificacion("esperanza y varianza a partir de la acumulada", _v_momentos),
        Verificacion("simulación por transformada inversa de Y = c + dX", _v_simulacion),
        Verificacion("los extremos del intervalo: discreta frente a continua", _v_extremos),
        Verificacion("F salta la masa y su pendiente es la densidad", _v_saltos),
    ],
)
