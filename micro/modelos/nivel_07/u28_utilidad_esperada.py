"""simuladores/micro/modelos/nivel_07/u28_utilidad_esperada.py — utilidad esperada y aversión al riesgo (sección VII).

Jehle y Reny, 2.4.3: una lotería da w1 con probabilidad p y w2 con 1 − p.
  valor esperado     E(g) = p·w1 + (1−p)·w2            utilidad esperada   u(g) = p·u(w1) + (1−p)·u(w2)
  equivalente cierto CE: u(CE) = u(g)                  prima de riesgo     P = E(g) − CE
Utilidad de potencia u(w) = w^R/R, con ln w si R = 0 (Nicholson 18.43): aversa si R < 1, neutral si R = 1, propensa si R > 1.
Reúne valor esperado, loterías, utilidad esperada, aversión, neutralidad y propensión al riesgo, equivalente cierto y prima.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N = 10_000


def _u(R, w):
    w = np.asarray(w, float)
    return np.log(w) if abs(R) < 1e-9 else w ** R / R


def _inv(R, u):
    return np.exp(u) if abs(R) < 1e-9 else (R * np.asarray(u, float)) ** (1 / R)


def _loteria(p):
    """(w1, w2): lo que queda si sale mal y si sale bien."""
    return p["w0"] - p["h"], p["w0"] + p["h"]


def _calculo(p):
    """(E, u(g), CE)"""
    w1, w2 = _loteria(p)
    ug = p["p"] * _u(p["R"], w1) + (1 - p["p"]) * _u(p["R"], w2)
    return p["p"] * w1 + (1 - p["p"]) * w2, float(ug), float(_inv(p["R"], ug))


def _simula(p, n=_N, semilla=11):
    w1, w2 = _loteria(p)
    return np.where(np.random.default_rng(semilla).random(n) < p["p"], w1, w2)


def _resultados(p):
    E, _ug, CE = _calculo(p)
    g = _simula(p)
    return {"valor esperado E(g)": E, "equivalente cierto CE": CE, "prima de riesgo P": E - CE, "prima como % del valor esperado": 100 * (E - CE) / E,
            "aversión absoluta en E(g)": (1 - p["R"]) / E, "aversión relativa": 1 - p["R"],
            "media de 10 000 loterías simuladas": float(g.mean()),
            "equivalente cierto de la simulación": float(_inv(p["R"], _u(p["R"], g).mean()))}


def _curvas(p):
    w1, w2 = _loteria(p)
    E, ug, CE = _calculo(p)
    R = p["R"]
    a, b = float(_u(R, w1)), float(_u(R, w2))
    f = lambda w: (_u(R, w) - a) / (b - a)                                       # otra escala de la misma utilidad
    margen = min(0.15 * (w2 - w1), 0.5 * w1)
    w = np.linspace(w1 - margen, w2 + margen, 400)
    ue = float(f(E))
    ug = 1 - p["p"]                                                              # u(g) en la escala del gráfico
    que = "averso: prima positiva" if R < 1 - 1e-9 else ("neutral: prima cero" if R < 1 + 1e-9 else "propenso: prima negativa")
    lineas = {"utilidad $u(w)$": (w, f(w), config.AZUL2), "cuerda entre los dos resultados": (np.array([w1, w2]), np.array([0.0, 1.0]), config.ROJO)}
    if abs(E - CE) > 1e-6:
        lineas["prima de riesgo $P$"] = (np.array([min(CE, E), max(CE, E)]), np.array([ug, ug]), config.VERDE)
    puntos = [(w1, 0.0, "R"), (w2, 1.0, "S")]
    if abs(E - CE) > 1e-6:
        puntos += [(E, ue, "u(E(g))"), (CE, ug, "CE")]
    return {"lineas": lineas, "puntos": puntos, "equilibrio": (E, ug),
            "anotacion": f"{que}\n$E(g) = {E:.2f}$,  $CE = {CE:.2f}$,  $P = {E - CE:.2f}$"}


def _ecuaciones_calibradas(p):
    w1, w2 = _loteria(p)
    E, _ug, CE = _calculo(p)
    q = p["p"]
    u = "\\ln w" if abs(p["R"]) < 1e-9 else f"w^{{{p['R']:.1f}}}/({p['R']:.1f})"
    return [f"$E(g) = {q:.2f}\\cdot {w1:.1f} + {1 - q:.2f}\\cdot {w2:.1f} = {E:.2f}$", f"$u(w) = {u}$",
            f"$u(CE) = {q:.2f}\\,u({w1:.1f}) + {1 - q:.2f}\\,u({w2:.1f}) \\;\\Rightarrow\\; CE = {CE:.3f}$",
            f"$P = {E:.2f} - {CE:.3f} = {E - CE:.3f}$"]


_P0 = {"w0": 20.0, "h": 10.0, "p": 0.5, "R": 0.0}


def _v_log():
    """Ejemplo 2.5 de Jehle y Reny: con u = ln w, CE = (w0² − h²)^{1/2}."""
    peor = max(abs(_calculo(dict(_P0, w0=w0, h=h))[2] - np.sqrt(w0 ** 2 - h ** 2)) for w0 in (20.0, 35.0, 60.0) for h in (2.0, 7.0, 15.0))
    return peor < 1e-9, f"CE = √(w0² − h²) en 9 loterías (error {peor:.1e}); base: {_calculo(_P0)[2]:.3f}"


def _v_nicholson():
    """Ejemplo 18.4 de Nicholson: por no arriesgar el 10 % se renuncia al 0,5 % con R = 0 y al 1,5 % con R = −2."""
    f = [1 - _calculo({"w0": 20.0, "h": 2.0, "p": 0.5, "R": R})[2] / 20 for R in (0.0, -2.0)]
    return round(f[0], 3) == 0.005 and round(f[1], 3) == 0.015, f"f = {f[0]:.4f} con R = 0 y {f[1]:.4f} con R = −2 (0,005 y 0,015)"


def _v_actitudes():
    """P > 0, = 0, < 0 según R < 1, = 1, > 1, en 300 loterías; y el CE baja al subir la aversión."""
    rng, malos = np.random.default_rng(9), 0
    for _ in range(300):
        p = {"w0": rng.uniform(20, 60), "h": rng.uniform(1, 18), "p": rng.uniform(.05, .95)}
        ce = [_calculo(dict(p, R=R))[2] for R in (-3.0, -1.0, 0.0, 0.5, 1.0, 2.0)]
        E = _calculo(dict(p, R=1.0))[0]
        malos += not (np.all(np.diff(ce) > 0) and ce[3] < E - 1e-12 and abs(ce[4] - E) < 1e-9 and ce[5] > E)
    return malos == 0, f"el signo de la prima y el orden de los CE se cumplen en 300 loterías ({malos} fallos)"


def _v_montecarlo():
    """Monte Carlo con 400 000 loterías: la media y el CE simulados caen a menos de 4 errores estándar de los exactos."""
    g = _simula(_P0, 400_000, 12)
    E, ug, CE = _calculo(_P0)
    u = _u(0.0, g)
    za = abs(g.mean() - E) / (g.std() / np.sqrt(g.size))
    zb = abs(u.mean() - ug) / (u.std() / np.sqrt(g.size))
    return za < 4 and zb < 4, f"media {g.mean():.3f} (E = {E:.0f}), CE simulado {np.exp(u.mean()):.3f} (exacto {CE:.3f})"


def _v_dara():
    """Con la misma apuesta, más riqueza, menos prima; y la prima local se acerca a ½·Ra·varianza."""
    P = [(lambda q: q[0] - q[2])(_calculo(dict(_P0, w0=w))) for w in (20.0, 30.0, 45.0, 60.0)]
    E, _u0, CE = _calculo(dict(_P0, h=0.5))
    return np.all(np.diff(P) < 0) and abs((E - CE) - 0.5 * (1 / 20) * 0.25) < 1e-4, \
        f"primas con w0 = 20, 30, 45, 60: {', '.join(f'{v:.2f}' for v in P)}; con h pequeño P ≈ ½·Ra·σ²"


MODELO = Modelo(
    id="u28", nivel=7, nombre="Utilidad esperada, aversión al riesgo y prima de riesgo",
    xlabel="Riqueza ($w$)", ylabel="Utilidad (0 en el peor resultado, 1 en el mejor)",
    parametros=[
        Parametro("w0", _P0["w0"], 20, 60, 1, "Riqueza en el centro de la lotería", grupo="lotería", unidad="miles de $",
                  definicion="lo que se tendría sin ganar ni perder"),
        Parametro("h", _P0["h"], 1, 18, 1, "Cuánto se gana o se pierde (h)", grupo="lotería", unidad="miles de $",
                  definicion="distancia de cada resultado al centro: w₁ = w₀ − h y w₂ = w₀ + h"),
        Parametro("p", _P0["p"], 0.05, 0.95, 0.05, "Probabilidad de perder (p)", grupo="lotería", unidad="probabilidad",
                  definicion="probabilidad del resultado bajo w₁"),
        Parametro("R", _P0["R"], -3, 2, 0.5, "Exponente de la utilidad (R)", grupo="preferencias",
                  definicion="menos de 1, averso al riesgo (0 es el logaritmo); 1, neutral; más de 1, propenso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto vale para alguien una apuesta, y cuánto pagaría por no tener que jugarla?",
        contexto="Bernoulli (1738) propuso que una apuesta no se valora por su dinero esperado sino por la utilidad esperada. Von Neumann "
                 "y Morgenstern (1944) mostraron qué axiomas llevan a esa regla; Arrow y Pratt midieron la aversión al riesgo.",
        autores="Bernoulli (1738); von Neumann y Morgenstern (1944); Pratt (1964) y Arrow (1970).",
        supuestos=["Se conocen los resultados y sus probabilidades.",
                   "Las preferencias cumplen los axiomas de la utilidad esperada.",
                   "Solo importa la riqueza final.",
                   "La utilidad es de potencia, con aversión relativa constante."],
        variables=[("CE, P", "equivalente cierto y prima de riesgo — endógenas"), ("w_1, w_2, p", "resultados y probabilidad — exógenos"),
                   ("R", "gusto por el riesgo — exógeno")],
        ecuaciones=[Ecuacion("u(g) = p\\,u(w_1) + (1-p)\\,u(w_2)", "utilidad esperada",
                             "se promedian las utilidades, no las riquezas",
                             Fuente(1654, "112", 129, "Now suppose the individual is offered a choice between receiving wealth equal to"), "s. n.", relacion="literal"),
                    Ecuacion("u(CE) = u(g)", "equivalente cierto",
                             "la riqueza segura que da igual que jugar",
                             Fuente(1654, "113", 130, "The certainty equivalent of any simple gamble g over wealth levels is an amount of"), "s. n.", relacion="literal"),
                    Ecuacion("P = E(g) - CE", "prima de riesgo",
                             "lo que se pagaría por cambiar la lotería por su valor esperado",
                             Fuente(1654, "113", 130, "wealth, CE, offered with certainty, such that u(g)"), "s. n.", relacion="literal"),
                    Ecuacion("u(w) = \\frac{w^R}{R}, \\quad u(w) = \\ln w \\;\\; (R = 0)", "utilidad de potencia",
                             "cuanto menor es R, más se curva",
                             Fuente(794, "544", 562, "Según la terminología propuesta por J. W. Pratt"), "(18.43)", relacion="algebra",
                             pasos="la (18.43), que la obra usa con R < 1; con R = 1 es una recta y con R > 1 es convexa porque u'' = (R − 1)·w^{R−2}, el numerador de (18.44)",
                             notacion="W → w; U → u"),
                    Ecuacion("R_a(w) = -\\frac{u''(w)}{u'(w)} = \\frac{1 - R}{w}", "aversión absoluta al riesgo",
                             "positiva, cero o negativa según la persona sea aversa, neutral o propensa",
                             Fuente(794, "544", 562, "exhibe una aversión al riesgo absoluta decreciente"), "(18.44)", relacion="literal",
                             notacion="r(W) → R_a(w); −(R − 1)/W = (1 − R)/w")],
        derivacion=["u(CE) = p\\,u(w_1) + (1-p)\\,u(w_2)",
                    "u = \\ln w,\\; p = \\frac{1}{2}: \\quad \\ln CE = \\frac{1}{2}\\ln(w_0 + h) + \\frac{1}{2}\\ln(w_0 - h)",
                    "CE = (w_0^2 - h^2)^{1/2} < w_0 = E(g)",
                    "P = w_0 - (w_0^2 - h^2)^{1/2} > 0"],
        intuicion="Con utilidad cóncava, perder h duele más de lo que alegra ganar h. Por eso la utilidad de tener seguro el promedio está "
                  "por encima de la cuerda, que es el promedio de las utilidades. La distancia horizontal entre las dos es lo que se "
                  "pagaría por no arriesgar.",
        equilibrio="No hay equilibrio de mercado: T, el punto de la cuerda sobre E(g), da la utilidad de la lotería; a la misma altura, la "
                   "curva da el equivalente cierto.",
        limitaciones=["La escala de la utilidad es arbitraria: aquí vale 0 en el peor resultado y 1 en el mejor, y cambiarla no altera CE ni P.",
                      "La gente se aparta de la utilidad esperada de formas sistemáticas (u43).",
                      "Una sola decisión y dos resultados.",
                      "La lotería de la base (10.000 o 30.000 dólares) es la del ejemplo de Pindyck y Rubinfeld; la utilidad, la logarítmica."],
        evolucion="La prima de riesgo es lo que hace comprar un seguro (u29) y lo que encarece los incentivos (u27). Con referencia y "
                  "aversión a la pérdida es la teoría prospectiva (u43).",
        fuentes=[Fuente(1654, "113", 130, "offer 50–50 odds of winning or losing some amount of wealth,", "ejemplo 2.5"),
                 Fuente(794, "545", 563, "Por tanto, esta persona sacrificará hasta la mitad del 1% de su riqueza para", "ejemplo 18.4"),
                 Fuente(727, "186", 222, "de 30.000 con una probabilidad de 0,5 y de 10.000 con una probabilidad de 0,5", "la lotería de la base")],
        graficos=[FuenteGrafica("reproduce", Fuente(1654, "112", 129, "Risk aversion and strict concavity of the VNM utility", "la curva, la cuerda y la prima"),
                                "Figure 2.6", "riqueza en el horizontal y utilidad en el vertical",
                                "u(w), la cuerda RS, el punto T sobre E(g), el equivalente cierto a la misma altura y la prima P entre los dos")],
    ),
    escenarios=[
        Escenario("neutral", "neutral al riesgo: la utilidad es una recta", {"R": 1.0},
                  "La curva y la cuerda coinciden: la lotería vale justo su valor esperado y la prima es cero.",
                  cadena=["R = 1", "u es lineal", "u(E(g)) = u(g)", "CE = E(g)", "P = 0"],
                  fuente=Fuente(1654, "111", 128, "neutral, or risk loving over some subset of gambles if and only if his VNM")),
        Escenario("propenso", "amante del riesgo: la utilidad es convexa", {"R": 2.0},
                  "La cuerda queda por encima de la curva: prefiere la lotería a su valor esperado seguro y habría que pagarle para que no jugara.",
                  cadena=["R = 2", "u es convexa", "u(E(g)) < u(g)", "CE > E(g)", "P < 0"],
                  fuente=Fuente(1654, "111", 128, "3. risk loving at g if u(E(g)) < u(g).")),
        Escenario("mas_averso", "mucho más averso al riesgo (R = −2)", {"R": -2.0},
                  "La utilidad se curva más y el mismo riesgo pesa más: baja el equivalente cierto y sube la prima que se pagaría por evitarlo.",
                  cadena=["↓R", "↑ curvatura", "↓ CE", "↑P"],
                  fuente=Fuente(794, "545", 563, "esta persona que siente más aversión al riesgo estaría dispuesta a renunciar hasta el")),
        Escenario("mas_rico", "la misma apuesta con el triple de riqueza", {"w0": 60.0},
                  "Ganar o perder 10 pesa menos cuando se tiene más: la aversión absoluta baja con la riqueza y la prima cae.",
                  cadena=["↑w₀", "↓ aversión absoluta", "la apuesta pesa menos", "↓P"],
                  fuente=Fuente(1654, "115", 132, "restriction that the individual be less averse to taking small risks at higher levels of")),
    ],
    verificaciones=[
        Verificacion("ejemplo 2.5 de Jehle y Reny (logaritmo)", _v_log),
        Verificacion("ejemplo 18.4 de Nicholson: 0,5 % y 1,5 %", _v_nicholson),
        Verificacion("aversión, neutralidad y propensión (300 loterías)", _v_actitudes),
        Verificacion("Monte Carlo del valor esperado y del equivalente cierto", _v_montecarlo),
        Verificacion("aversión absoluta decreciente y prima local", _v_dara),
    ],
)
