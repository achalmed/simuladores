"""simuladores/estadistica/modelos/nivel_10/e125_correlacion.py — correlación de Pearson y de Spearman; confusión (sección X).

  X = U + γZ,   Y = (1−c)·[ρU + √(1−ρ²)·V] + c·(U² − 1) + γZ      con U, V, Z independientes y tipificadas
`ρ` es la relación lineal, `c` la curva (c = 1: Y depende de X y no está correlacionada) y `γ` una tercera variable que mueve a
las dos. r mide la asociación lineal; r_s, la de los rangos. Con c = 0, r = (ρ + γ²)/(1 + γ²).
Reúne los temas e123 (dispersión), e125 (Pearson), e126 (Spearman), e127 (parcial), e129 y e130 (espuria y causalidad).
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config


def pearson(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    return float(np.sum(dx * dy) / math.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))


def rangos(x):
    """Rangos 1…n, promediando los empates."""
    orden = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[orden] = np.arange(1, len(x) + 1)
    _v, inv, cuenta = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cuenta)[inv]


def spearman(x, y):
    return pearson(rangos(x), rangos(y))


def parcial(x, y, z):
    """Correlación parcial de x e y dado z, de las tres simples: Gujarati y Porter (7.11.1)."""
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))


def _residuos(a, z):
    """Residuos de la regresión de a sobre z (para comprobar la parcial por otro camino)."""
    b = float(np.sum((a - a.mean()) * (z - z.mean())) / np.sum((z - z.mean()) ** 2))
    return a - a.mean() - b * (z - z.mean())


def _base(n):
    """U, V, Z centradas, tipificadas y exactamente incorreladas (Gram-Schmidt sobre normales fijas)."""
    g = np.random.default_rng(125).standard_normal((3, n))
    q = []
    for v in g:
        v = v - v.mean()
        for w in q:
            v = v - np.sum(v * w) / n * w
        q.append(v / math.sqrt(np.sum(v * v) / n))
    return q


def _datos(p):
    u, v, z = _base(int(round(p["n"])))
    lin = p["rho"] * u + math.sqrt(1 - p["rho"] ** 2) * v
    return u + p["gamma"] * z, (1 - p["c"]) * lin + p["c"] * (u * u - 1) + p["gamma"] * z, z


def _resultados(p):
    x, y, z = _datos(p)
    n, r = len(x), pearson(x, y)
    t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
    return {"correlación de Pearson r": r,
            "correlación de rangos de Spearman": spearman(x, y),
            "r² (variación explicada por la recta)": r * r,
            "correlación parcial dado Z": parcial(x, y, z),
            "pendiente de la recta": r * float(y.std() / x.std()),
            "estadístico t de H₀: ρ = 0": t,
            "valor-p bilateral": 2 * D.cdf_t(-abs(t), n - 2)}


def _curvas(p):
    x, y, _z = _datos(p)
    r = _resultados(p)
    b = r["pendiente de la recta"]
    e = np.array([x.min(), x.max()])
    return {"puntos": [(float(u), float(v), "") for u, v in zip(x, y)],          # la nube: un punto sin rótulo por observación
            "lineas": {"recta de mínimos cuadrados": (e, y.mean() + b * (e - x.mean()), config.ROJO)},
            "anotacion": (f"r = {r['correlación de Pearson r']:.3f},  Spearman = {r['correlación de rangos de Spearman']:.3f}\n"
                          f"parcial dado Z = {_cero(r['correlación parcial dado Z']):.3f}\n"
                          f"valor-p = {r['valor-p bilateral']:.4f}")}


def _cero(v):
    """Quita el ruido de redondeo (y el «−0,000»)."""
    return 0.0 if abs(v) < 1e-12 else v


def _ecuaciones_calibradas(p):
    x, y, z = _datos(p)
    r = _resultados(p)
    n = len(x)
    rxy, rxz, ryz = _cero(r["correlación de Pearson r"]), _cero(pearson(x, z)), _cero(pearson(y, z))
    sxy = float(np.sum((x - x.mean()) * (y - y.mean())) / (n - 1))
    return [f"r_{{xy}} = \\frac{{{sxy:.3f}}}{{({x.std(ddof=1):.3f})({y.std(ddof=1):.3f})}} = {rxy:.3f}",
            f"r_s = {_cero(r['correlación de rangos de Spearman']):.3f} \\text{{ (la misma fórmula con los rangos)}}",
            f"t = \\frac{{\\sqrt{{{n - 2}}}\\,({rxy:.3f})}}{{\\sqrt{{1 - ({rxy:.3f})^2}}}} = {_cero(r['estadístico t de H₀: ρ = 0']):.2f}",
            f"r_{{YX.Z}} = \\frac{{{rxy:.3f} - ({ryz:.3f})({rxz:.3f})}}{{\\sqrt{{(1 - ({ryz:.3f})^2)(1 - ({rxz:.3f})^2)}}}} = {_cero(r['correlación parcial dado Z']):.3f}"]


_P0 = {"rho": 0.5, "c": 0.0, "gamma": 0.0, "n": 150.0}


def _v_publicados():
    """Spearman de los vendedores (0,733); Pearson de tres puntos (1); temperatura y grasa de Larsen y Marx (−0,453, t = −2,156)."""
    rs = spearman(np.array([2., 4, 7, 1, 6, 3, 10, 9, 8, 5]), np.array([1., 3, 5, 6, 7, 4, 10, 8, 9, 2]))
    r1 = pearson(np.array([5., 10, 15]), np.array([10., 30, 50]))
    temp = np.array([64., 65, 65, 64, 61, 55, 39, 41, 46, 59, 56, 56, 62, 37, 37, 45, 57, 58, 60, 55])
    grasa = np.array([4.65, 4.58, 4.67, 4.60, 4.83, 4.55, 5.14, 4.71, 4.69, 4.65, 4.36, 4.82, 4.65, 4.66, 4.95, 4.60, 4.68, 4.65, 4.60, 4.46])
    r = pearson(temp, grasa)
    t = r * math.sqrt(18 / (1 - r * r))
    return abs(rs - 0.733) < 5e-4 and abs(r1 - 1) < 1e-12 and abs(r + 0.453) < 5e-4 and abs(t + 2.156) < 2e-3, \
        f"vendedores r_s = {rs:.3f} (0,733); tres puntos r = {r1:.0f}; temperatura y grasa r = {r:.3f} (−0,453), t = {t:.3f} (−2,156)"


def _v_formula():
    peor = 0.0
    for rho, g in ((0.5, 0.0), (0.0, 1.0), (-0.4, 0.7), (0.9, 2.0)):
        r = _resultados(dict(_P0, rho=rho, gamma=g))
        x, y, z = _datos(dict(_P0, rho=rho, gamma=g))
        otra = pearson(_residuos(x, z), _residuos(y, z))
        peor = max(peor, abs(r["correlación de Pearson r"] - (rho + g * g) / (1 + g * g)), abs(r["correlación parcial dado Z"] - rho),
                   abs(r["correlación parcial dado Z"] - otra))
    return peor < 1e-10, f"r = (ρ + γ²)/(1 + γ²); la parcial (7.11.1) es ρ y la correlación de los residuos tras quitar Z (error máximo {peor:.0e})"


def _v_no_lineal():
    x = np.linspace(-3, 3, 2001)
    w = D.normal(x) / D.normal(x).sum()
    cov = float(np.sum(w * x * (x ** 2 - np.sum(w * x ** 2))))
    r = _resultados(dict(_P0, c=1.0, n=300.0))
    return abs(cov) < 1e-12 and abs(r["correlación de Pearson r"]) < 0.25, \
        f"con X normal y Y = X² la covarianza es {cov:.0e}: dependientes y sin correlación (en la muestra r = {r['correlación de Pearson r']:.3f})"


def _v_invariancias():
    x, y, _z = _datos(_P0)
    r, s = pearson(x, y), spearman(x, y)
    return abs(pearson(3 * x - 2, 5 * y + 1) - r) < 1e-12 and abs(spearman(np.exp(x), y ** 3) - s) < 1e-12 and abs(pearson(np.exp(x), y) - r) > 0.02, \
        f"r no cambia al cambiar de unidades; r_s tampoco con transformaciones crecientes (exp, cubo), y r sí ({pearson(np.exp(x), y):.3f} frente a {r:.3f})"


def _v_nivel():
    g, reps, n = np.random.default_rng(126), 20000, 20
    x, y = g.standard_normal((reps, n)), g.standard_normal((reps, n))
    dx, dy = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    r = (dx * dy).sum(axis=1) / np.sqrt((dx ** 2).sum(axis=1) * (dy ** 2).sum(axis=1))
    t = r * np.sqrt((n - 2) / (1 - r * r))
    q = float(np.mean(np.abs(t) > D.cuantil_t(0.975, n - 2)))
    return abs(q - 0.05) < 4 * math.sqrt(0.0475 / reps), f"variables independientes: la prueba t al 5% rechaza el {100 * q:.2f}% de 20 000 muestras"


MODELO = Modelo(
    id="e125", nivel=10, nombre="Correlación: Pearson, Spearman y la tercera variable",
    xlabel="$X$", ylabel="$Y$",
    parametros=[
        Parametro("rho", _P0["rho"], -0.95, 0.95, 0.05, "Relación lineal ρ", grupo="relación", definicion="correlación directa entre X e Y, sin la tercera variable ni la curva"),
        Parametro("c", _P0["c"], 0, 1, 0.1, "Curvatura c", grupo="relación", definicion="peso de la parte cuadrática: con 1, Y es función de X² y no hay relación lineal"),
        Parametro("gamma", _P0["gamma"], 0, 2, 0.1, "Tercera variable γ", grupo="confusión", definicion="cuánto mueve Z a la vez a X y a Y: con ρ = 0 crea una correlación espuria"),
        Parametro("n", _P0["n"], 10, 300, 10, "Observaciones n", grupo="muestra", unidad="datos", definicion="puntos de la nube"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué mide una correlación, qué no ve, y por qué dos variables pueden moverse juntas sin que una cause la otra?",
        contexto="Larsen y Marx recuerdan a George Bernard Shaw: con estadísticas se «prueba» que llevar sombrero de copa y paraguas alarga la vida, cuando lo "
                 "que hace la diferencia es la riqueza y la alimentación de quien los lleva. Son correlaciones espurias: las crea una tercera variable.",
        autores="Los coeficientes llevan los nombres de Pearson y de Spearman. Las obras citadas: Anderson, Sweeney y Williams; Mendenhall, Beaver y Beaver; "
                "Larsen y Marx; Gujarati y Porter; y Blitzstein y Hwang.",
        supuestos=["Observaciones independientes.", "Para la prueba t de ρ = 0, X e Y normales bivariadas.", "Z es la única variable de confusión y se observa."],
        variables=[("X, Y", "variables observadas"), ("Z", "tercera variable"), ("r, r_s", "correlaciones de Pearson y de Spearman — endógenas"), ("ρ, c, γ", "relación directa, curva y confusión — exógenas"), ("U, V, Z", "variables tipificadas con que se simulan X e Y")],
        ecuaciones=[
            Ecuacion("r_{xy} = \\frac{s_{xy}}{s_x\\,s_y}", "correlación muestral",
                     "la covarianza en unidades de las dos desviaciones",
                     Fuente(896, "119", 153, "es el coeficiente de correlación", "correlación muestral"), "(3.12)", relacion="literal"),
            Ecuacion("r_s = \\frac{S_{xy}}{\\sqrt{S_{xx}\\,S_{yy}}}", "Spearman", "la fórmula de r aplicada a los rangos",
                     Fuente(723, "661", 685, "se calcula usando los rangos de las mediciones pareadas en las dos variables", "Spearman"), "s. n.", relacion="literal"),
            Ecuacion("t = \\frac{\\sqrt{n-2}\\,r}{\\sqrt{1-r^2}}", "prueba de independencia",
                     "t con n − 2 grados si X e Y son normales e independientes",
                     Fuente(542, "588", 599, "it would appear that temperature and butterfat content are not independent", "la prueba"), "s. n.", relacion="literal"),
            Ecuacion("r_{12.3} = \\frac{r_{12} - r_{13}\\,r_{23}}{\\sqrt{(1 - r_{13}^2)(1 - r_{23}^2)}}", "correlación parcial",
                     "la de dos variables, manteniendo constante la tercera: la de los residuos tras quitar Z",
                     Fuente(865, "214", 238, "Estas correlaciones parciales se obtienen con facilidad a partir de los coeficientes de correlación"), "(7.11.1)", relacion="literal",
                     notacion="1 → Y; 2 → X; 3 → Z")],
        derivacion=["\\text{diseño de la simulación: } X = U + \\gamma Z, \\quad Y = \\rho U + \\sqrt{1-\\rho^2}\\,V + \\gamma Z",
                    "\\mathrm{Cov}(X,Y) = \\rho + \\gamma^2, \\quad \\mathrm{Var}(X) = \\mathrm{Var}(Y) = 1 + \\gamma^2",
                    "r_{XY} = \\frac{s_{XY}}{s_X s_Y} = \\frac{\\rho + \\gamma^2}{1 + \\gamma^2}, \\quad r_{XZ} = r_{YZ} = \\frac{\\gamma}{\\sqrt{1+\\gamma^2}}",
                    "r_{XY.Z} = \\frac{r_{XY} - r_{XZ}\\,r_{YZ}}{\\sqrt{(1-r_{XZ}^2)(1-r_{YZ}^2)}} = \\frac{\\rho/(1+\\gamma^2)}{1/(1+\\gamma^2)} = \\rho"],
        intuicion="r pregunta si una recta resume la nube. No ve las curvas, y no sabe por qué se mueven juntas: si la riqueza da sombrero de copa y "
                  "buena salud, los dos se correlacionan y ninguno causa al otro. Quitar Z (la parcial) deja la relación directa.",
        equilibrio="−1 ≤ r ≤ 1; ±1 solo si los puntos están en una recta. Dos variables independientes no están correlacionadas, pero no al revés.",
        limitaciones=["Un dato extremo puede crear o borrar una correlación.", "La parcial corrige lo que se observa: una confusión no medida se queda.",
                      "Los datos son un diseño de simulación, no de una obra: semilla fija y U, V y Z sin correlación muestral entre sí."],
        evolucion="Lleva a la regresión (econometria/r01), donde la confusión es el sesgo por variable omitida (econometria/r06). La prueba usa la t (e61) y la lógica de e99.",
        fuentes=[Fuente(896, "121", 155, "Una correlación alta entre dos variables no significa que los cambios en", "correlación no es causalidad"),
                 Fuente(9802, "327", 344, "X and Y are uncorrelated does not mean they are independent", "sin correlación no es independencia")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "328", 345, "Draws from the joint distribution of (X, Y ) under various dependence structures",
                                           "nubes de puntos"),
                                "FIGURE 7.9", ejes="x (x) e y (y)",
                                como="la nube de puntos en los cuatro casos de la figura; se añade la recta de mínimos cuadrados, de pendiente r·s_y/s_x")],
    ),
    escenarios=[
        Escenario("negativa", "correlación negativa (ρ = −0,8)", {"rho": -0.8},
                  "La nube baja de izquierda a derecha: r = −0,80 y Spearman −0,75, porque la relación es lineal.",
                  cadena=["ρ < 0", "X alta con Y baja", "r = −0,8", "recta decreciente"],
                  fuente=Fuente(9802, "328", 345, "Draws from the joint distribution of (X, Y ) under various dependence structures", "correlación negativa")),
        Escenario("independientes", "independientes (ρ = 0)", {"rho": 0.0},
                  "Una nube redonda: r = 0 y la recta, plana.",
                  cadena=["ρ = 0", "ninguna relación", "r = 0", "valor-p = 1"],
                  fuente=Fuente(9802, "328", 345, "X and Y are independent, hence uncorrelated", "independientes")),
        Escenario("dependientes_sin_correlacion", "dependientes y sin correlación (una parábola)", {"rho": 0.0, "c": 1.0},
                  "Y = X² − 1 es función exacta de X y r ronda cero (0,08 en esta muestra): la recta no ve la parábola.",
                  cadena=["Y = X² − 1", "subidas y bajadas se compensan", "r cercana a 0", "pero conocer X da Y"],
                  fuente=Fuente(9802, "328", 345, "Y is a deterministic function of X, but X and Y are uncorrelated", "Y = X²")),
        Escenario("confusion", "una tercera variable mueve a las dos (ρ = 0, γ = 1)", {"rho": 0.0, "gamma": 1.0},
                  "Sin relación directa, la correlación sale 0,5 y muy significativa (t = 7,0); al quitar Z, cero. Es una correlación espuria.",
                  cadena=["Z mueve X e Y", "Cov = γ²", "r = 1/2", "parcial dado Z = 0"],
                  fuente=Fuente(542, "590", 601, "what really makes this difference is not the tall hat and the umbrella", "la tercera variable")),
    ],
    verificaciones=[
        Verificacion("ejemplos publicados (0,733; 1; −0,453)", _v_publicados),
        Verificacion("r con confusión y correlación parcial", _v_formula),
        Verificacion("dependientes sin correlación (Y = X²)", _v_no_lineal),
        Verificacion("qué transformaciones dejan igual r y r_s", _v_invariancias),
        Verificacion("nivel de la prueba de ρ = 0", _v_nivel),
    ],
)
