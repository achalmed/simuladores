"""simuladores/econometria/modelos/nivel_07/r20_logit_probit.py — logit, probit y modelo lineal de probabilidad (sección VII).

Ejemplo 17.3 de Greene: ¿mejoró la nota del estudiante con un método nuevo de enseñanza (PSI)? Prob(y = 1|x) = F(x′β):
  lineal F(z) = z    probit F = Φ(z)    logit F = Λ(z) = e^z/(1 + e^z)
El coeficiente no es el efecto: el efecto marginal es f(x′β)·β y, para una variable 0/1, una diferencia de probabilidades
que depende de dónde esté el estudiante. En el logit, e^β es la razón de momios, la misma para todos.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

# Greene (2011): constante, GPA, TUCE y PSI. Logit y lineal, tabla 17.1; probit, tabla 16.2 (las mismas cifras con un decimal más).
_COEF = {1: (-7.4523, 1.6258, 0.05173, 1.4263), 2: (-13.021, 2.826, 0.095, 2.379), 3: (-1.498, 0.464, 0.010, 0.379)}
_NOMBRE = {1: "probit", 2: "logit", 3: "lineal"}
# Greene (2011), tabla 14.14: GPA, TUCE y PSI de los 32 estudiantes.
_X = np.array([[2.06, 22, 1], [2.39, 19, 1], [2.63, 20, 0], [2.66, 20, 0], [2.67, 24, 1], [2.74, 19, 0], [2.75, 25, 0], [2.76, 17, 0],
               [2.83, 19, 0], [2.83, 27, 1], [2.86, 17, 0], [2.87, 21, 0], [2.89, 14, 1], [2.89, 22, 0], [2.92, 12, 0], [3.03, 25, 0],
               [3.10, 21, 1], [3.12, 23, 1], [3.16, 25, 1], [3.26, 25, 0], [3.28, 24, 0], [3.32, 23, 0], [3.39, 17, 1], [3.51, 26, 1],
               [3.53, 26, 0], [3.54, 24, 1], [3.57, 23, 0], [3.62, 28, 1], [3.65, 21, 1], [3.92, 29, 0], [4.00, 21, 0], [4.00, 23, 1]])


def _cdf(z, m):
    z = np.asarray(z, float)
    if m == 3:
        return z
    if m == 2:
        return 1 / (1 + np.exp(-z))
    return np.vectorize(_mc.cdf_normal, otypes=[float])(z)


def _pdf(z, m):
    z = np.asarray(z, float)
    if m == 3:
        return np.ones_like(z)
    if m == 2:
        F = _cdf(z, 2)
        return F * (1 - F)
    return _mc.normal(z)


def _indice(p, gpa, psi):
    b0, b1, b2, b3 = _COEF[int(round(p["modelo"]))]
    return b0 + b1 * gpa + b2 * p["tuce"] + b3 * p["fuerza"] * psi


def _resultados(p):
    m, g = int(round(p["modelo"])), p["gpa"]
    p0, p1 = (float(_cdf(_indice(p, g, s), m)) for s in (0, 1))
    b = _COEF[m]
    fd = [float(_pdf(_indice(p, g, s), m)) for s in (0, 1)]
    zi = b[0] + b[1] * _X[:, 0] + b[2] * _X[:, 1]
    efecto = float(np.mean(_cdf(zi + b[3] * p["fuerza"], m) - _cdf(zi, m)))
    return {"probabilidad sin el método": p0, "probabilidad con el método": p1, "efecto del método: diferencia": p1 - p0,
            "coeficiente del método": b[3] * p["fuerza"], "derivada f(x′β)·β sin el método": fd[0] * b[3] * p["fuerza"],
            "efecto marginal del promedio, sin el método": fd[0] * b[1], "efecto marginal del promedio, con el método": fd[1] * b[1],
            "efecto medio del método en los 32 estudiantes": efecto,
            "razón de momios del método en el logit, e^β": math.exp(_COEF[2][3] * p["fuerza"])}


def _curvas(p):
    m, g = int(round(p["modelo"])), p["gpa"]
    x = np.linspace(2.0, 4.0, 161)
    p0, p1 = (float(_cdf(_indice(p, g, s), m)) for s in (0, 1))
    return {"lineas": {"con el método (PSI = 1)": (x, _cdf(_indice(p, x, 1), m), config.AZUL2),
                       "sin el método (PSI = 0)": (x, _cdf(_indice(p, x, 0), m), config.ROJO),
                       "efecto del método": (*_mc.palitos([g], [p0], [p1]), config.DORADO)},
            "puntos": [(g, p0, f"{p0:.3f}"), (g, p1, f"{p1:.3f}")],
            "anotacion": (f"{_NOMBRE[m]}: efecto del método = {p1 - p0:.3f}\n"
                          f"coeficiente = {_COEF[m][3] * p['fuerza']:.3f}\n"
                          f"promedio previo = {g:.2f}, prueba inicial = {p['tuce']:.1f}")}


def _ecuaciones_calibradas(p):
    m = int(round(p["modelo"]))
    b0, b1, b2, b3 = _COEF[m]
    F = {1: "\\Phi", 2: "\\Lambda", 3: ""}[m]
    r = _resultados(p)
    return [f"Prob(y=1) = {F}[{b0:.3f} + {b1:.3f}\\,GPA + {b2:.3f}\\,TUCE + {b3 * p['fuerza']:.3f}\\,PSI]",
            f"x'\\beta = {float(_indice(p, p['gpa'], 0)):.3f} \\; (PSI=0), \\quad {float(_indice(p, p['gpa'], 1)):.3f} \\; (PSI=1)",
            f"{r['probabilidad con el método']:.3f} - {r['probabilidad sin el método']:.3f} = {r['efecto del método: diferencia']:.3f}"]


_P0 = {"modelo": 1.0, "gpa": 3.117, "tuce": 21.938, "fuerza": 1.0}


def _v_figura():
    """Greene (p. 689-695): 0,5702 y 0,1057 con el probit en las medias; ≈ 0,06 en GPA = 2 y ≈ 0,50 en 3,5."""
    r = _resultados(_P0)
    e = [_resultados(dict(_P0, gpa=g))["efecto del método: diferencia"] for g in (2.0, 3.5)]
    ok = abs(r["probabilidad con el método"] - 0.5702) < 6e-4 and abs(r["probabilidad sin el método"] - 0.1057) < 3e-4
    return ok and abs(e[0] - 0.06) < 0.012 and abs(e[1] - 0.50) < 0.03, \
        f"{r['probabilidad con el método']:.4f} y {r['probabilidad sin el método']:.4f}; efecto {e[0]:.3f} en 2,0 y {e[1]:.3f} en 3,5"


def _v_pendientes():
    """Tabla 17.1: las pendientes del probit y del logit en las medias de los 32 estudiantes (coeficientes con tres cifras)."""
    xm, peor, det = _X.mean(axis=0), 0.0, []
    for m, pub in ((1, (0.533, 0.017, 0.468)), (2, (0.534, 0.018, 0.450))):
        b = _COEF[m]
        f = float(_pdf(b[0] + b[1] * xm[0] + b[2] * xm[1] + b[3] * xm[2], m))
        peor = max([peor] + [abs(f * b[k + 1] - pub[k]) for k in range(3)])
        det.append(f"{_NOMBRE[m]}: f = {f:.3f}")
    return peor < 0.006, "; ".join(det) + f" (0,328 y 0,189 publicados); mayor diferencia de pendiente {peor:.4f}"


def _v_derivada():
    """f(x′β)·β contra la derivada numérica de F, en los tres modelos y tres puntos."""
    peor = 0.0
    for m in (1, 2, 3):
        for g in (2.2, 3.117, 3.9):
            p, h = dict(_P0, modelo=float(m)), 1e-5
            num = float(_cdf(_indice(p, g + h, 0), m) - _cdf(_indice(p, g - h, 0), m)) / (2 * h)
            peor = max(peor, abs(num - float(_pdf(_indice(p, g, 0), m)) * _COEF[m][1]))
    return peor < 1e-7, f"error máximo {peor:.1e}"


def _v_momios():
    """En el logit la razón de momios no depende de GPA ni de TUCE; en el probit, sí."""
    def rm(m, g, t):
        p = dict(_P0, modelo=float(m), tuce=t)
        a, b = (float(_cdf(_indice(p, g, s), m)) for s in (0, 1))
        return b / (1 - b) / (a / (1 - a))
    L = [rm(2, g, t) for g in (2.0, 3.1, 4.0) for t in (14.0, 26.0)]
    P = [rm(1, g, 21.9) for g in (2.0, 3.1, 4.0)]
    return max(abs(v - math.exp(2.379)) for v in L) < 1e-9 and max(P) - min(P) > 1, \
        f"logit: {L[0]:.4f} = e^2,379 en seis puntos; probit: de {min(P):.1f} a {max(P):.1f}"


def _v_mv():
    """El logit por máxima verosimilitud (Newton sobre Λ′): con 32 000 datos simulados recupera β dentro de 4 errores estándar."""
    rng = np.random.default_rng(_mc.SEMILLA)
    X = np.column_stack([np.ones(32000), np.tile(_X, (1000, 1))])
    b0 = np.array(_COEF[2])
    y = rng.random(len(X)) < _cdf(X @ b0, 2)
    b = np.zeros(4)
    for _ in range(25):
        F = _cdf(X @ b, 2)
        H = (X * (F * (1 - F))[:, None]).T @ X
        paso = np.linalg.solve(H, X.T @ (y - F))
        b = b + paso
        if np.abs(paso).max() < 1e-11:
            break
    z = (b - b0) / np.sqrt(np.diag(np.linalg.inv(H)))
    return np.abs(z).max() < 4 and np.abs(X.T @ (y - _cdf(X @ b, 2))).max() < 1e-6, \
        "β̂ = " + ", ".join(f"{v:.3f}" for v in b) + f"; mayor |z| = {np.abs(z).max():.2f}; ecuaciones (17-18) en cero"


_F172 = Fuente(955, "696", 738, "Current practice has many applications based, instead, on", "la figura del efecto de PSI")

MODELO = Modelo(
    id="r20", nivel=7, nombre="Logit y probit: el coeficiente no es el efecto",
    xlabel="Promedio previo del estudiante (GPA)", ylabel="Probabilidad de mejorar la nota",
    parametros=[
        Parametro("modelo", _P0["modelo"], 1, 3, 1, "Modelo (1 probit, 2 logit, 3 lineal)", grupo="modelo", unidad="1, 2 o 3",
                  definicion="la función que convierte el índice en probabilidad, con los coeficientes estimados de cada una"),
        Parametro("gpa", _P0["gpa"], 2.0, 4.0, 0.001, "Promedio previo", grupo="estudiante", unidad="puntos",
                  definicion="promedio de calificaciones con que llega el estudiante; la media de la muestra es 3,117"),
        Parametro("tuce", _P0["tuce"], 12, 29, 0.001, "Prueba inicial de economía", grupo="estudiante", unidad="puntos",
                  definicion="puntaje en la prueba de entrada; la media de la muestra es 21,938"),
        Parametro("fuerza", _P0["fuerza"], 0, 2, 0.1, "Coeficiente del método, en veces el estimado", grupo="modelo", unidad="veces",
                  definicion="multiplica el coeficiente publicado del método; con 1 es la estimación"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si lo que se explica es un sí o un no, ¿qué significa un coeficiente, y por qué un mismo programa ayuda mucho a unos "
                 "estudiantes y casi nada a otros?",
        contexto="Spector y Mazzeo (1980) estudiaron si un sistema personalizado de enseñanza (PSI) mejoraba la nota en economía "
                 "intermedia. Una recta puede dar probabilidades negativas o mayores que uno; el probit y el logit no.",
        autores="El ejemplo es de Spector y Mazzeo (1980), reestimado por Greene; la comparación de escalas, de Amemiya (1981).",
        supuestos=["Cada observación es un ensayo de Bernoulli con probabilidad F(x′β), independiente de las demás.",
                   "El índice x′β es lineal y no omite nada que se mueva con los regresores.",
                   "Los coeficientes son los estimados: el modelo no añade su incertidumbre."],
        variables=[("Prob(y = 1), efectos", "probabilidad de mejorar y sus cambios — endógenas"),
                   ("GPA, TUCE, PSI", "promedio previo, prueba inicial y participación en el método — exógenas")],
        ecuaciones=[
            Ecuacion("Prob(Y=1|x) = \\int_{-\\infty}^{x'\\beta} \\phi(t)\\,dt = \\Phi(x'\\beta)", "probit", "la distribución normal convierte el índice en probabilidad",
                     Fuente(955, "688", 730, "The normal distribution has been used in many analyses"), "(17-9)", relacion="literal"),
            Ecuacion("Prob(Y=1|x) = \\frac{\\exp(x'\\beta)}{1+\\exp(x'\\beta)} = \\Lambda(x'\\beta)", "logit",
                     "la logística hace lo mismo con colas algo más pesadas",
                     Fuente(955, "688", 730, "has also been used in many applications"), "(17-10)", relacion="literal"),
            Ecuacion("y = E[y|x] + (y - E[y|x]) = x'\\beta + \\varepsilon", "modelo lineal de probabilidad",
                     "la recta: fácil de leer, pero sale del intervalo de 0 a 1",
                     Fuente(955, "687", 729, "The linear probability model has a number of shortcomings"), "(17-6)", relacion="literal"),
            Ecuacion("\\frac{\\partial E[y|x]}{\\partial x} = \\frac{dF(x'\\beta)}{d(x'\\beta)} \\times \\beta = f(x'\\beta)\\,\\beta", "efecto marginal",
                     "el coeficiente por la pendiente de la curva en ese punto",
                     Fuente(955, "689", 731, "are not necessarily the marginal effects"), "(17-11)", relacion="literal"),
            Ecuacion("Prob[Y=1|\\bar x_{(d)}, d=1] - Prob[Y=1|\\bar x_{(d)}, d=0]", "efecto de una variable 0/1",
                     "una diferencia de probabilidades, no una derivada",
                     Fuente(955, "690", 732, "The appropriate marginal"), "(17-14)", relacion="literal"),
            Ecuacion("\\frac{p}{1-p} = \\exp(x'\\beta)", "momios en el logit",
                     "una unidad más de x los multiplica por exp(β), esté donde esté el individuo",
                     Fuente(726, "470", 494, "is called the odds ratio or relative risk"), "(14.11)", relacion="literal"),
        ],
        derivacion=["\\frac{d\\Lambda(z)}{dz} = \\frac{e^z}{(1+e^z)^2} = \\Lambda(z)[1-\\Lambda(z)]",
                    "\\frac{\\partial E[y|x]}{\\partial x_k} = f(x'\\beta)\\,\\beta_k \\leq f(0)\\,\\beta_k: \\; 0{,}399\\,\\beta_k \\; (probit), \\; 0{,}25\\,\\beta_k \\; (logit)",
                    "0{,}3989\\,\\beta_p = 0{,}25\\,\\beta_l \\Rightarrow \\beta_l = 1{,}6\\,\\beta_p",
                    "\\frac{p}{1-p} = e^{x'\\beta} \\Rightarrow \\frac{p_1/(1-p_1)}{p_0/(1-p_0)} = e^{\\beta_{PSI}}"],
        intuicion="El índice se mueve en línea recta; la probabilidad, en forma de S. Donde la S es plana (estudiantes con promedio muy "
                  "bajo), el mismo empujón apenas cambia la probabilidad; donde es empinada, cambia mucho. Por eso no hay «el» efecto: hay "
                  "uno por estudiante, y se informa el de alguien en particular o el promedio de todos.",
        equilibrio="Los coeficientes del logit y del probit no se comparan entre sí (están en escalas distintas); sus efectos marginales, sí.",
        limitaciones=["Si se omite una variable del índice, los coeficientes cambian de escala aunque no se correlacione con las demás.",
                      "La elección entre logit y probit importa en las colas, donde hay pocos datos.",
                      "Con 32 estudiantes los errores estándar son grandes: el del método es 0,595 en el probit.",
                      "Mover el coeficiente del método es un ejercicio ilustrativo; los coeficientes base son los publicados."],
        evolucion="Se estima por máxima verosimilitud (r19). Si lo latente se observa en parte, es el tobit (r21); si decide quién entra en "
                  "la muestra, Heckman (r22); con más de dos opciones, r55; y como puntaje de propensión, r34.",
        fuentes=[_F172,
                 Fuente(955, "695", 737, "The marginal effect of PSI is the difference between the two functions", "coeficientes de la tabla 17.1 y lectura de la figura"),
                 Fuente(955, "673", 715, "Probit Estimates for Grade Equation", "los coeficientes del probit con cuatro decimales"),
                 Fuente(955, "594", 636, "Estimated Latent Class Probabilities", "promedio, prueba inicial y PSI de los 32 estudiantes")],
        graficos=[FuenteGrafica("reproduce", _F172, "FIGURE 17.2", "GPA en el horizontal y Prob(GRADE = 1) en el vertical",
                                "las dos curvas del probit, con y sin PSI, con TUCE en su media, y la distancia entre ellas en GPA = 3,117; con "
                                "otro modelo, las mismas curvas con sus coeficientes de la tabla 17.1")],
    ),
    escenarios=[
        Escenario("promedio_bajo", "un estudiante con promedio 2", {"gpa": 2.0},
                  "El método sube la probabilidad apenas unos 5 puntos (la obra, sobre su figura, dice «unos 0,06»): el estudiante está en la parte plana de la curva, aunque el coeficiente es el mismo.",
                  cadena=["↓GPA", "índice muy negativo", "la curva es plana", "↓ efecto del método"],
                  fuente=Fuente(955, "695", 737, "from only about 0.06 at GPA")),
        Escenario("promedio_alto", "un estudiante con promedio 3,5", {"gpa": 3.5},
                  "El efecto llega a unos 52 puntos (unos 0,50 en la obra): el estudiante está en la parte empinada y el mismo empujón del índice cambia mucho la probabilidad.",
                  cadena=["↑GPA", "índice cerca de cero", "la curva es empinada", "↑ efecto del método"],
                  fuente=Fuente(955, "695", 737, "will increase after exposure to PSI is far greater for students")),
        Escenario("logit", "el mismo caso con el logit", {"modelo": 2.0},
                  "El coeficiente pasa de 1,43 a 2,38, pero las probabilidades casi no cambian: las escalas son distintas y los efectos, parecidos.",
                  cadena=["otra F", "coeficientes 1,7 veces mayores", "densidad menor", "efecto casi igual"],
                  fuente=Fuente(955, "694", 736, "the logit and probit models results are nearly identical")),
        Escenario("lineal", "modelo lineal para un promedio de 2", {"modelo": 3.0, "gpa": 2.0},
                  "La recta da una probabilidad negativa sin el método y el mismo efecto de 0,379 para todos los estudiantes.",
                  cadena=["F(z) = z", "efecto constante", "probabilidad fuera de 0 y 1"],
                  fuente=Fuente(955, "687", 729, "Such a model produces both nonsense probabilities")),
    ],
    verificaciones=[
        Verificacion("probabilidades y efectos publicados por Greene", _v_figura),
        Verificacion("pendientes de la tabla 17.1 en las medias", _v_pendientes),
        Verificacion("efecto marginal = derivada numérica", _v_derivada),
        Verificacion("razón de momios constante solo en el logit", _v_momios),
        Verificacion("el logit por máxima verosimilitud recupera β", _v_mv),
    ],
)
