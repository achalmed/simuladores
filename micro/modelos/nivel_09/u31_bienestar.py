"""simuladores/micro/modelos/nivel_09/u31_bienestar.py — frontera de posibilidades de utilidad y bienestar social (sección IX).

Nicholson, capítulo 21 (figuras 21.2 y 21.3, ejemplo 21.1): X porciones entre dos personas con U1 = a1·√x1 y U2 = a2·√x2.
  frontera          (U1/a1)² + (U2/a2)² = X
  bienestar social  W = (U1^ρ + U2^ρ)^(1/ρ), ρ ≤ 1 (Jehle y Reny, 6.13): ρ = 1 utilitarista; ρ → −∞, Rawls
  óptimo            x1/x2 = (a1/a2)^(2ρ/(2−ρ))
Reúne eficiencia, igualdad de utilidades, utilitarismo, Rawls y la función de bienestar de Bergson.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _u(p, x1):
    return p["a1"] * np.sqrt(x1), p["a2"] * np.sqrt(p["X"] - x1)


def _optimo(p):
    k = (p["a1"] / p["a2"]) ** (2 * p["rho"] / (2 - p["rho"]))
    return p["X"] * k / (1 + k)


def _media(rho, u1, u2):
    """Media de orden ρ: ordena igual que (6.13) y está definida también en ρ = 0, su límite (la media geométrica)."""
    m = max(u1, u2)
    if abs(rho) < 1e-9:
        return float(np.sqrt(u1 * u2))
    return float(m * ((u1 / m) ** rho / 2 + (u2 / m) ** rho / 2) ** (1 / rho))


def _cociente(p):
    """Bienestar del reparto actual por cada unidad del bienestar óptimo."""
    return _media(p["rho"], *_u(p, p["s"] * p["X"])) / _media(p["rho"], *_u(p, _optimo(p)))


def _resultados(p):
    x, X = _optimo(p), p["X"]
    u, d = _u(p, x), _u(p, p["s"] * X)
    igual = p["a1"] * p["a2"] * np.sqrt(X / (p["a1"] ** 2 + p["a2"] ** 2))
    r = _cociente(p)
    return {"porciones de la persona 1 en el óptimo": x, "utilidad de la persona 1 en el óptimo": float(u[0]), "utilidad de la persona 2 en el óptimo": float(u[1]),
            "suma de utilidades en el óptimo": float(u[0] + u[1]), "suma máxima posible": float(np.sqrt(X * (p["a1"] ** 2 + p["a2"] ** 2))),
            "utilidad de cada una si fueran iguales": float(igual), "utilidad de la 1 en el reparto actual": float(d[0]), "utilidad de la 2 en el reparto actual": float(d[1]),
            "porciones que, bien repartidas, dan el bienestar actual": float(r * r * X)}


def _nivel(p, u, tope):
    """Curva de indiferencia social por el punto u, recortada al cuadro."""
    v = np.linspace(tope[0] / 500, tope[0], 500)
    if abs(p["rho"]) < 1e-9:
        w = u[0] * u[1] / v
    else:
        with np.errstate(all="ignore"):
            m = max(u)
            base = (u[0] / m) ** p["rho"] + (u[1] / m) ** p["rho"] - (v / m) ** p["rho"]
            w = np.where(base > 0, m * np.maximum(base, 1e-300) ** (1 / p["rho"]), np.nan)
    w = np.where((w <= tope[1]) & (w >= 0), w, np.nan)
    return v[np.isfinite(w)], w[np.isfinite(w)]


def _curvas(p):
    X, x = p["X"], _optimo(p)
    t = np.linspace(0, 1, 301) ** 2 * X
    f1, f2 = _u(p, t)
    tope = (1.25 * p["a1"] * np.sqrt(X), 1.25 * p["a2"] * np.sqrt(X))
    u, d = tuple(map(float, _u(p, x))), tuple(map(float, _u(p, p["s"] * X)))
    r, q = _cociente(p), min(tope)
    puntos = [(d[0], d[1], "D")]
    if r < 0.999:
        puntos.append((r * u[0], r * u[1], "F"))
    g = np.linspace(0, q, 2)
    return {"lineas": {"frontera de posibilidades de utilidad": (f1, f2, config.AZUL2), "bienestar en el óptimo": (*_nivel(p, u, tope), config.VERDE),
                       "bienestar del reparto actual": (*_nivel(p, d, tope), config.ROJO), "utilidades iguales (45°)": (g, g, config.GRIS)},
            "equilibrio": u, "puntos": puntos,
            "anotacion": f"óptimo: {x:.2f} de {X:.0f} porciones para la 1\nF y D dan el mismo bienestar" if r < 0.999 else f"óptimo: {x:.2f} de {X:.0f} porciones para la 1\nel reparto actual es el óptimo"}


def _ecuaciones_calibradas(p):
    x = _optimo(p)
    u = _u(p, x)
    return [f"$\\left(\\frac{{U_1}}{{{p['a1']:.2f}}}\\right)^2 + \\left(\\frac{{U_2}}{{{p['a2']:.2f}}}\\right)^2 = {p['X']:.0f}$",
            f"$\\frac{{x_1}}{{x_2}} = \\left(\\frac{{{p['a1']:.2f}}}{{{p['a2']:.2f}}}\\right)^{{{2 * p['rho'] / (2 - p['rho']):.3f}}} \\;\\Rightarrow\\; x_1 = {x:.3f}$",
            f"$U_1 = {u[0]:.3f}, \\quad U_2 = {u[1]:.3f}, \\quad U_1 + U_2 = {u[0] + u[1]:.3f}$"]


_P0 = {"rho": -1.0, "a1": 2.0, "a2": 1.0, "X": 8.0, "s": 0.5}                         # la pizza del ejemplo 21.1 de Nicholson


def _v_pizza():
    """Los repartos del ejemplo: iguales (4 y 2), utilidades iguales (1,6; 2,53), utilitarista (6,4; 5,06; 1,26; 6,32)."""
    i, u = _u(_P0, 4.0), _resultados(dict(_P0, rho=1.0))
    e = _u(_P0, 1.6)
    ok = abs(i[0] - 4) + abs(i[1] - 2) < 1e-12 and abs(u["porciones de la persona 1 en el óptimo"] - 6.4) < 1e-12 and \
        abs(u["utilidad de la persona 1 en el óptimo"] - 5.06) < .005 and abs(u["utilidad de la persona 2 en el óptimo"] - 1.26) < .006 and \
        abs(u["suma máxima posible"] - 6.32) < .006 and abs(e[0] - e[1]) < 1e-12 and abs(u["utilidad de cada una si fueran iguales"] - 2.53) < .005
    return ok, "partes iguales 4 y 2; utilitarista 6,4, 5,06 + 1,26 = 6,32; utilidades iguales 2,53"


def _v_optimo():
    """El óptimo maximiza (6.13): búsqueda en malla para ρ de −20 a 1."""
    peor = 0.0
    for rho in (-20.0, -3.0, -1.0, -0.2, 0.0, 0.5, 1.0):
        for a1 in (0.6, 2.0, 3.0):
            p = dict(_P0, rho=rho, a1=a1)
            x = np.linspace(0.02, 7.98, 7961)
            w = [_media(rho, *map(float, _u(p, v))) for v in x]
            peor = max(peor, abs(x[int(np.argmax(w))] - _optimo(p)))
    return peor < 2e-3, f"distancia máxima entre la malla y la fórmula: {peor:.1e}"


def _v_limites():
    """ρ → −∞ lleva a utilidades iguales y ρ → 0 a partes iguales de la pizza, sea quien sea el más capaz de disfrutarla."""
    u = _u(_P0, _optimo(dict(_P0, rho=-1e6)))
    c = _optimo(dict(_P0, rho=1e-9))
    return abs(u[0] - u[1]) < 1e-4 and abs(c - 4) < 1e-6, f"Rawls: U1 − U2 = {u[0] - u[1]:.1e};  ρ → 0: x1 = {c:.4f}"


def _v_equivalente():
    """F está en la indiferencia social de D y dentro de la frontera: un reparto ineficiente tan bueno como uno eficiente."""
    peor, dentro = 0.0, True
    for s in (0.1, 0.3, 0.5, 0.9):
        p = dict(_P0, s=s)
        r, u = _cociente(p), _u(p, _optimo(p))
        peor = max(peor, abs(1 / (1 / (r * u[0]) + 1 / (r * u[1])) - 1 / (1 / _u(p, s * 8)[0] + 1 / _u(p, s * 8)[1])))
        dentro = dentro and (r * u[0] / 2) ** 2 + (r * u[1]) ** 2 < 8
    return dentro and peor < 1e-9, f"con ρ = −1, W(F) = W(D) con error {peor:.1e} y F usa menos de 8 porciones"


MODELO = Modelo(
    id="u31", nivel=9, nombre="Frontera de utilidad y funciones de bienestar social",
    xlabel="Utilidad de la persona 1 ($U_1$)", ylabel="Utilidad de la persona 2 ($U_2$)",
    parametros=[
        Parametro("rho", _P0["rho"], -50, 1, 0.5, "Forma del bienestar social (ρ)", grupo="criterio social", unidad="sin unidad",
                  definicion="1 solo mira la suma de utilidades; cuanto más negativo, más pesa quien está peor"),
        Parametro("s", _P0["s"], 0.05, 0.95, 0.05, "Parte de la persona 1 en el reparto actual", grupo="reparto actual", unidad="fracción",
                  definicion="fracción de las porciones que recibe hoy la persona 1 (punto D)"),
        Parametro("a1", _P0["a1"], 0.5, 3, 0.1, "Disfrute de la persona 1 (a₁)", grupo="personas", unidad="utilidad por raíz de porción",
                  definicion="cuánta utilidad saca la persona 1 de lo que recibe"),
        Parametro("a2", _P0["a2"], 0.5, 3, 0.1, "Disfrute de la persona 2 (a₂)", grupo="personas", unidad="utilidad por raíz de porción",
                  definicion="cuánta utilidad saca la persona 2 de lo que recibe"),
        Parametro("X", _P0["X"], 2, 20, 1, "Porciones que repartir (X)", grupo="personas", unidad="porciones",
                  definicion="cantidad total del bien"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Entre todos los repartos en que nadie puede mejorar sin que otro empeore, ¿cuál es el mejor para la sociedad?",
        contexto="Bergson (1938) propuso elegir con una función de bienestar social; Bentham había propuesto la suma de utilidades y Rawls (1971) defendió "
                 "mirar a quien está peor. La frontera de utilidad pone los tres criterios sobre el mismo dibujo.",
        autores="Bergson (1938); Rawls (1971); Harsanyi (1953, 1955); exposición de Nicholson y de Jehle y Reny.",
        supuestos=["Las utilidades de las dos personas se pueden comparar.", "Hay una cantidad fija del bien y nada se pierde al repartirlo.",
                   "Utilidad de raíz cuadrada: cada porción más da menos.", "El bienestar social trata igual a las dos personas."],
        variables=[("x₁, x₂, U₁, U₂", "reparto y utilidades — endógenas"), ("ρ", "cuánto pesa la igualdad — criterio social, exógeno"),
                   ("a₁, a₂, X, s", "disfrute, cantidad y reparto actual — exógenos")],
        ecuaciones=[Ecuacion("U_1 = a_1\\sqrt{x_1}, \\quad U_2 = a_2\\sqrt{x_2}, \\quad x_1 + x_2 = X", "utilidades y reparto",
                             "lo que cada persona saca de sus porciones",
                             Fuente(794, "614", 632, "ocho porciones. ¿Cómo debe repartirla entre sus dos"), "s. n.", relacion="algebra",
                             pasos="de (21.2) y (21.3), U₁ = 2√x₁ y U₂ = √x₂ con 8 porciones: se escriben a₁, a₂ y X en el lugar de 2, 1 y 8"),
                    Ecuacion("\\left(\\frac{U_1}{a_1}\\right)^2 + \\left(\\frac{U_2}{a_2}\\right)^2 = X", "frontera de posibilidades de utilidad",
                             "combinaciones de utilidad que deja un reparto sin desperdicio",
                             Fuente(794, "611", 629, "para construir"), "s. n.", relacion="algebra",
                             pasos="se despeja x_i = (U_i/a_i)² de cada utilidad y se suma x₁ + x₂ = X"),
                    Ecuacion("W = (U_1^{\\,\\rho} + U_2^{\\,\\rho})^{1/\\rho}", "bienestar social",
                             "ρ = 1 es la suma; con ρ muy negativo solo cuenta quien está peor",
                             Fuente(1654, "287", 304, "function must be a member of the CES family"), "(6.13)", relacion="literal", notacion="u_i → U_i; N = 2"),
                    Ecuacion("\\frac{x_1}{x_2} = \\left(\\frac{a_1}{a_2}\\right)^{\\frac{2\\rho}{2-\\rho}}", "reparto óptimo",
                             "con ρ > 0 recibe más quien más lo disfruta; con ρ < 0, quien menos",
                             Fuente(794, "613", 631, "Por lo tanto, el problema de elección social consiste en asignar"), "(21.1)", relacion="algebra",
                             pasos="en W(U₁, U₂) de (21.1) se pone la forma (6.13) de Jehle y Reny y las utilidades del ejemplo, y se iguala ∂W/∂x₁ = ∂W/∂x₂")],
        derivacion=["W^{\\rho} = a_1^{\\rho}\\, x_1^{\\rho/2} + a_2^{\\rho}\\, (X - x_1)^{\\rho/2}",
                    "a_1^{\\rho}\\, x_1^{\\rho/2 - 1} = a_2^{\\rho}\\, x_2^{\\rho/2 - 1} \\;\\Rightarrow\\; \\frac{x_1}{x_2} = \\left(\\frac{a_1}{a_2}\\right)^{\\frac{2\\rho}{2-\\rho}}",
                    "\\rho = 1: \\; \\left(\\frac{a_1}{a_2}\\right)^{2} \\mathrm{\\ (utilitarista)}, \\qquad \\rho \\to -\\infty: \\; \\left(\\frac{a_1}{a_2}\\right)^{-2} \\;\\Rightarrow\\; U_1 = U_2",
                    "W(b\\,U_1, b\\,U_2) = b\\,W(U_1, U_2): \\; \\mathrm{el\\ punto\\ F\\ está\\ en\\ el\\ rayo\\ de\\ E}"],
        intuicion="La eficiencia deja toda la frontera por elegir. El criterio social es lo que escoge un punto: si solo importa la suma, la pizza va a quien más la "
                  "disfruta; si importa quien está peor, va a quien menos partido le saca. Un reparto ineficiente puede ser mejor que uno eficiente muy desigual.",
        equilibrio="El óptimo E es la tangencia entre la frontera y la curva de bienestar social más alta que la toca. D es el reparto actual, que está en la frontera; "
                   "F, con menos porciones pero mejor repartidas, da el mismo bienestar que D.",
        limitaciones=["Comparar utilidades de dos personas es un supuesto fuerte, y sin él no hay criterio que escoger.",
                      "El modelo no dice qué ρ es el justo: eso es un juicio de valor.",
                      "Repartir no cuesta nada ni cambia lo que hay que repartir.",
                      "En ρ = 0 la fórmula (6.13) no está definida y se usa su límite, el producto de utilidades.",
                      "La pizza es la del ejemplo de la obra; ρ = −1 en la base es una calibración ilustrativa, entre los dos extremos."],
        evolucion="De dónde sale la curva de contrato que la frontera traduce a utilidades: caja de Edgeworth (u30). Cómo elige una sociedad votando, sin función de "
                  "bienestar: votante mediano (u49).",
        fuentes=[Fuente(794, "612", 630, "elegir de entre puntos sobre", "igualdad, utilitarismo y Rawls sobre la frontera"),
                 Fuente(794, "614", 632, "Una tercera alternativa senci", "el ejemplo de la pizza"),
                 Fuente(1654, "287", 304, "the social bias in favour of equality is absolute", "qué hace ρ")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "613", 631, "Una función de bienestar social utilizada para determinar el óptimo social", "E, D y F"),
                                "FIGURA 21.3", "utilidad de una persona en el horizontal y de la otra en el vertical",
                                "la frontera, dos curvas de indiferencia social (la del óptimo E y la que pasa por D y F) y los puntos E, D y F; la obra pone F algo por encima de la curva de D y aquí está justo sobre ella; se añade la recta de 45° de la figura 21.2")],
    ),
    escenarios=[
        Escenario("utilitarista", "solo importa la suma de utilidades (ρ = 1)", {"rho": 1.0},
                  "Las curvas de bienestar son rectas de pendiente −1. La persona que más disfruta cada porción recibe 6,4 de las 8: la suma llega a 6,32, "
                  "pero la otra se queda en 1,26.",
                  cadena=["ρ = 1", "cada porción va donde más utilidad da", "↑x₁", "↑ suma de utilidades", "↑ desigualdad"],
                  fuente=Fuente(794, "614", 632, "padre utilitarista que pretende maximizar la suma de las utilidades de los adolescen")),
        Escenario("rawls", "importa sobre todo quien está peor (ρ = −50)", {"rho": -50.0},
                  "Las curvas son casi ángulos rectos sobre la recta de 45°: el óptimo se acerca a las utilidades iguales y quien menos disfruta recibe más porciones.",
                  cadena=["ρ muy negativo", "pesa quien está peor", "↓x₁", "U₁ ≈ U₂", "↓ suma de utilidades"],
                  fuente=Fuente(1654, "287", 304, "approaches the Rawlsian form, where the social bias in favour of equality is absolute")),
        Escenario("reparto_muy_desigual", "el reparto actual da el 95 % a la persona 1", {"s": 0.95},
                  "D está en la frontera y es eficiente, pero unas pocas porciones bien repartidas darían el mismo bienestar: hay puntos ineficientes preferidos a D.",
                  cadena=["↑s", "D se va al extremo de la frontera", "↓ bienestar de D", "F con menos porciones lo iguala", "eficiente no es lo mismo que bueno"],
                  fuente=Fuente(794, "614", 632, "de hecho hay muchos puntos ineficientes, como el punto F, que son prefe")),
    ],
    verificaciones=[
        Verificacion("los repartos de la pizza de Nicholson", _v_pizza),
        Verificacion("el óptimo maximiza el bienestar (malla)", _v_optimo),
        Verificacion("los límites: Rawls y partes iguales", _v_limites),
        Verificacion("F y D dan el mismo bienestar", _v_equivalente),
    ],
)
