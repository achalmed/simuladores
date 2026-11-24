"""simuladores/micro/modelos/nivel_12/u43_teoria_prospectiva.py — teoría prospectiva: referencia, pérdidas y probabilidades (sección XII).

Politser, capítulo 4 (Kahneman y Tversky): los resultados se miran como ganancias o pérdidas respecto de una referencia r.
  valor   v(x) = x^α si x ≥ 0;  v(x) = −λ·(−x)^α si x < 0      (α = 0,88; λ = 2,25)
  pesos   π(p) = p^γ/[p^γ + (1 − p)^γ]^{1/γ}                    (0,5 < γ < 1: S invertida)
  valor de una apuesta   V = Σ π(p_i)·v(x_i)
Reúne aversión a las pérdidas, punto de referencia, efecto reflejo, efecto certeza, loterías y seguros, y efecto dotación.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _v(p, x):
    x = np.asarray(x, float)
    return np.where(x >= 0, np.abs(x) ** p["alfa"], -p["lam"] * np.abs(x) ** p["alfa"])


def _inv(p, V):
    return V ** (1 / p["alfa"]) if V >= 0 else -(-V / p["lam"]) ** (1 / p["alfa"])


def _pi(p, q):
    q = np.asarray(q, float)
    g = p["gam"]
    return q ** g / (q ** g + (1 - q) ** g) ** (1 / g)


def _apuesta(p):
    """(x si sale bien, x si sale mal), vistos desde la referencia."""
    return p["G"] - p["ref"], -p["L"] - p["ref"]


def _valor(p):
    a, b = _apuesta(p)
    return float(_pi(p, p["p"]) * _v(p, a) + _pi(p, 1 - p["p"]) * _v(p, b))


def _resultados(p):
    V = _valor(p)
    CE = float(_inv(p, V)) + p["ref"]
    EV = p["p"] * p["G"] - (1 - p["p"]) * p["L"]
    return {"valor de la apuesta V": V, "equivalente seguro": CE, "valor esperado": EV, "prima (valor esperado menos equivalente)": EV - CE,
            "¿la prefiere a no jugar? (1 sí)": float(V > float(_v(p, -p["ref"]))), "peso del resultado bueno π(p)": float(_pi(p, p["p"])),
            "peso del resultado malo π(1 − p)": float(_pi(p, 1 - p["p"])),
            "precio de venta entre precio de elección (dotación)": p["lam"] ** (1 / p["alfa"])}


def _curvas(p):
    a, b = _apuesta(p)
    V = _valor(p)
    M = 1.2 * max(abs(a), abs(b), 1.0)
    x = np.unique(np.r_[np.linspace(-M, M, 401), np.linspace(-M / 50, M / 50, 41), 0.0])
    res = _resultados(p)
    lineas = {"valor $v(x)$": (x, _v(p, x), config.AZUL2)}
    if p["lam"] > 1 + 1e-9:
        lineas["sin aversión a las pérdidas ($\\lambda = 1$)"] = (x[x <= 0], _v(dict(p, lam=1.0), x[x <= 0]), config.GRIS)
    puntos = [(x, float(_v(p, x)), t) for x, t in ((a, "si sale bien"), (b, "si sale mal")) if abs(x) > 1e-9]
    return {"lineas": lineas, "puntos": puntos, "equilibrio": (float(_inv(p, V)), V),
            "anotacion": (f"equivalente seguro {res['equivalente seguro']:.2f};  valor esperado {res['valor esperado']:.2f}\n"
                          f"$\\pi({p['p']:.3f}) = {res['peso del resultado bueno π(p)']:.3f}$")}


def _ecuaciones_calibradas(p):
    a, b = _apuesta(p)
    r = _resultados(p)
    return [f"$v(x) = x^{{{p['alfa']:.2f}}} \\;(x \\geq 0), \\quad v(x) = -{p['lam']:.2f}\\,(-x)^{{{p['alfa']:.2f}}} \\;(x < 0)$",
            f"$\\pi({p['p']:.3f}) = {r['peso del resultado bueno π(p)']:.4f}, \\quad \\pi({1 - p['p']:.3f}) = {r['peso del resultado malo π(1 − p)']:.4f}$",
            f"$V = {r['peso del resultado bueno π(p)']:.3f}\\cdot ({float(_v(p, a)):.2f}) + {r['peso del resultado malo π(1 − p)']:.3f}\\cdot ({float(_v(p, b)):.2f}) = {r['valor de la apuesta V']:.2f}$"]


_P0 = {"alfa": 0.88, "lam": 2.25, "gam": 0.7, "ref": 0.0, "G": 14.0, "L": 10.0, "p": 0.5}


def _v_moneda():
    """La moneda de Varian (14 contra 10): se rechaza aunque su valor esperado es positivo, y sin aversión a la pérdida se acepta."""
    a, b = _resultados(_P0), _resultados(dict(_P0, lam=1.0))
    return a["valor esperado"] == 2 and a["¿la prefiere a no jugar? (1 sí)"] == 0 and b["¿la prefiere a no jugar? (1 sí)"] == 1, \
        f"V = {a['valor de la apuesta V']:.2f} con λ = 2,25 y {b['valor de la apuesta V']:.2f} con λ = 1; valor esperado 2"


def _v_certeza():
    """Efecto certeza: se prefieren 3.000 seguros a 4.000 con 0,8, y 4.000 con 0,2 a 3.000 con 0,25; la utilidad esperada no puede dar las dos."""
    f = lambda x, q: float(_pi(_P0, q) * _v(_P0, x))
    uno, dos = 3000 ** 0.88 > f(4000, 0.8), f(4000, 0.2) > f(3000, 0.25)
    u = np.linspace(0.01, 0.99, 99)                           # u(3000)/u(4000) en la utilidad esperada: hace falta > 0,8 y < 0,8
    eu = np.any((u > 0.8) & (0.25 * u < 0.2 - 1e-15))
    return uno and dos and not eu, f"seguro: {3000 ** 0.88:.0f} > {f(4000, 0.8):.0f}; y {f(4000, 0.2):.0f} > {f(3000, 0.25):.0f}; con utilidad esperada es imposible"


def _v_loteria_seguro():
    """El visitante de Las Vegas: juega 0,001 de ganar 5.000 antes que 5 seguros, y paga 5 antes que 0,001 de perder 5.000."""
    f = lambda x, q: float(_pi(_P0, q) * _v(_P0, x))
    return f(5000, 0.001) > 5 ** 0.88 and float(_v(_P0, -5)) > f(-5000, 0.001), \
        f"lotería {f(5000, 0.001):.2f} > {5 ** 0.88:.2f}; seguro {float(_v(_P0, -5)):.2f} > {f(-5000, 0.001):.2f}"


def _v_reflejo():
    """Efecto reflejo (2.000 con 0,5 frente a 1.000 seguros): averso en ganancias, propenso en pérdidas; los equivalentes son opuestos."""
    g = _resultados(dict(_P0, G=2000.0, L=0.0))["equivalente seguro"]
    l = _resultados(dict(_P0, G=0.0, L=2000.0))["equivalente seguro"]
    return g < 1000 and l > -1000 and abs(g + l) < 1e-9, f"equivalentes {g:.1f} y {l:.1f} frente a 1000 y −1000"


def _v_pesos():
    """Con γ = 1 el peso es la probabilidad; con γ < 1, π exagera las probabilidades pequeñas, rebaja las grandes y cruza una vez."""
    q = np.linspace(0.001, 0.999, 999)
    uno = np.abs(_pi(dict(_P0, gam=1.0), q) - q).max()
    ok = uno < 1e-12
    for g in (0.55, 0.7, 0.9):
        d = _pi(dict(_P0, gam=g), q) - q
        ok = ok and d[0] > 0 and d[-1] < 0 and int(np.sum(np.diff(np.sign(d)) != 0)) <= 2 and np.all(np.diff(_pi(dict(_P0, gam=g), q)) > 0)
    cruce = q[np.argmax(_pi(_P0, q) < q)]
    return bool(ok), f"γ = 1: π(p) = p (error {uno:.1e}); γ = 0,7: cruza la diagonal en p = {cruce:.2f}"


def _v_dotacion():
    """Dotación: precio de venta m con m^α = λ·x^α (quien tiene el bien) frente a x (quien elige): se busca por bisección."""
    peor = 0.0
    for lam in (1.0, 1.5, 2.25, 3.0):
        p = dict(_P0, lam=lam)
        a, b = 0.0, 100.0
        for _ in range(100):
            m = (a + b) / 2
            a, b = (m, b) if float(_v(p, m) + _v(p, -5.0)) < 0 else (a, m)
        peor = max(peor, abs(a / 5.0 - _resultados(p)["precio de venta entre precio de elección (dotación)"]))
    return peor < 1e-9, f"razón λ^(1/α) = {2.25 ** (1 / 0.88):.2f} con λ = 2,25 (en el experimento de las tazas, 7/3,50 = 2)"


_A, _B = "preferencias", "apuesta"
MODELO = Modelo(
    id="u43", nivel=12, nombre="Teoría prospectiva: referencia, aversión a las pérdidas y probabilidades ponderadas",
    xlabel="Cambio de la riqueza respecto de la referencia, $x$", ylabel="Valor ($v$)",
    parametros=[
        Parametro("lam", _P0["lam"], 1, 4, 0.05, "Aversión a las pérdidas (λ)", grupo=_A,
                  definicion="cuántas veces más pesa perder una cantidad que ganarla; con 1 no hay aversión"),
        Parametro("alfa", _P0["alfa"], 0.5, 1, 0.02, "Exponente del valor (α)", grupo=_A,
                  definicion="con menos de 1, cada dólar más lejos de la referencia cuenta menos"),
        Parametro("gam", _P0["gam"], 0.5, 1, 0.05, "Sensibilidad a la probabilidad (γ)", grupo=_A,
                  definicion="con 1 se usan las probabilidades tal cual; con menos, se exageran las pequeñas y se rebajan las grandes"),
        Parametro("ref", _P0["ref"], -20, 20, 1, "Punto de referencia", grupo=_A, unidad="$",
                  definicion="lo que se toma como «no ganar ni perder», medido desde la riqueza actual"),
        Parametro("G", _P0["G"], 0, 5000, 1, "Ganancia si sale bien", grupo=_B, unidad="$",
                  definicion="lo que se gana si la apuesta sale bien"),
        Parametro("L", _P0["L"], 0, 5000, 1, "Pérdida si sale mal", grupo=_B, unidad="$",
                  definicion="lo que se pierde si la apuesta sale mal"),
        Parametro("p", _P0["p"], 0.001, 0.999, 0.001, "Probabilidad de que salga bien", grupo=_B, unidad="probabilidad",
                  definicion="probabilidad de la ganancia"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué alguien rechaza ganar 14 o perder 10 a cara o cruz y a la vez compra lotería y seguros?",
        contexto="Kahneman y Tversky (1979) recogieron elecciones que la utilidad esperada no puede explicar y propusieron otra regla: se miran "
                 "ganancias y pérdidas desde una referencia, las pérdidas pesan más y las probabilidades se deforman. Nobel de Economía en 2002.",
        autores="Kahneman y Tversky (1979, 1992); Thaler (1980) para el efecto dotación.",
        supuestos=["Los resultados se valoran como cambios respecto de una referencia.",
                   "La función de valor es cóncava en las ganancias, convexa en las pérdidas y más empinada en estas.",
                   "Cada resultado pesa por π(p) y no por p; aquí con la misma función para ganancias y pérdidas.",
                   "Apuestas de dos resultados."],
        variables=[("V, equivalente seguro", "valor de la apuesta y cantidad segura que da igual — endógenos"),
                   ("α, λ, γ, referencia", "preferencias — exógenas"), ("G, L, p", "apuesta — exógena")],
        ecuaciones=[Ecuacion("v(x) = x^{\\alpha} \\;(x \\geq 0), \\quad v(x) = -\\lambda\\,(-x)^{\\alpha} \\;(x < 0)", "función de valor",
                             "una pérdida pesa λ veces lo que una ganancia igual",
                             Fuente(613, "81", 96, "were described roughly by an exponential function of the form"), "s. n.", relacion="algebra",
                             pasos="la obra las trae con cifras, x^{0,88} en las ganancias y −2,25·x^{0,88} en las pérdidas, con x el tamaño de la pérdida; se escriben α y λ en el "
                                   "lugar de 0,88 y 2,25, y −x, que es positivo, en el de ese tamaño"),
                    Ecuacion("\\pi(p) = \\frac{p^{\\gamma}}{\\left[p^{\\gamma} + (1-p)^{\\gamma}\\right]^{1/\\gamma}}", "peso de una probabilidad",
                             "las probabilidades pequeñas pesan de más y las grandes de menos",
                             Fuente(613, "79", 94, "weights, Kahneman and Tversky originally suggested using a function of the form"), "s. n.", relacion="algebra",
                             pasos="la obra imprime (1 − P^γ) por (1 − P)^γ: con lo impreso el denominador vale 1 y no sale la S invertida que describe y dibuja; con (1 − P)^γ sí, y con γ = 1 es la diagonal, como dice",
                             notacion="w⁺(P) → π(p)"),
                    Ecuacion("V = \\sum_i \\pi(p_i)\\, v(x_i)", "valor de una apuesta",
                             "como la utilidad esperada, con pesos en vez de probabilidades",
                             Fuente(613, "76", 91, "values vi(xi) depend on a"), "s. n.", relacion="literal",
                             notacion="AWV → V; vᵢ → v, que tiene un tramo para las ganancias y otro para las pérdidas. Es la tabla 4-1; la p. 74 la da para apuestas de solo ganancias"),
                    Ecuacion("\\frac{m}{x} = \\lambda^{1/\\alpha}", "efecto dotación",
                             "cuánto más pide quien tiene el bien que quien elige entre el bien y el dinero",
                             Fuente(727, "209", 245, "«pérdida» mayor para los que tenían una que la «ganancia» de obtener una taza"), "s. n.", relacion="algebra",
                             pasos="quien no lo tiene elige entre dos ganancias, v(m) = v(x), y pide m = x; quien lo tiene pierde x y gana m, v(m) + v(−x) = 0, o sea m^α = λ·x^α, y se despeja m/x")],
        derivacion=["V = \\pi(p)\\,v(G - r) + \\pi(1-p)\\,v(-L - r)",
                    "p = \\frac{1}{2},\\; r = 0:\\; V = \\pi(\\tfrac{1}{2})\\,\\left(G^{\\alpha} - \\lambda\\,L^{\\alpha}\\right)",
                    "V < 0 \\;\\Longleftrightarrow\\; \\frac{G}{L} < \\lambda^{1/\\alpha}",
                    "\\lambda = 2.25,\\; \\alpha = 0.88:\\; \\lambda^{1/\\alpha} = 2.51"],
        intuicion="Perder 10 duele más de lo que alegra ganar 14, y por eso se rechaza una moneda favorable. Pero si el premio es enorme y muy "
                  "improbable, la probabilidad se exagera y se compra el billete; y por la misma razón se paga un seguro caro contra un desastre raro.",
        equilibrio="El equivalente seguro es la cantidad que, recibida sin riesgo, vale lo mismo que la apuesta; se lee sobre la curva a la altura de V.",
        limitaciones=["No dice de dónde sale el punto de referencia ni cómo cambia.",
                      "Esta versión simple puede preferir apuestas dominadas; la versión acumulada lo corrige.",
                      "Los efectos se reducen con la experiencia, como señalan Pindyck y Rubinfeld.",
                      "Varian imprime que la moneda de 14 contra 10 tiene un valor esperado de 12 euros; es 2: la mitad de 14 menos la mitad de 10.",
                      "α y λ son las estimaciones que cita la obra; γ = 0,7 es ilustrativo dentro del intervalo que da (entre 0,5 y 1)."],
        evolucion="Con λ = 1, α y γ iguales a 1 y referencia fija es el valor esperado; la utilidad esperada está en u28 y la demanda de seguro "
                  "en u29.",
        fuentes=[Fuente(613, "75", 90, "Such preferences violate the independence axiom of the EU theory", "efecto certeza"),
                 Fuente(263, "596", 622, "Si sale cara, recibiremos 14 euros y si sale cruz, perderemos 10", "la moneda de la base"),
                 Fuente(358, "20", 150, "el valor marginal de los cambios disminuye cuando aumenta la", "forma de la función de valor"),
                 Fuente(263, "597", 623, "Parece que la gente no es realmente tan aversiva al riesgo como aversiva a las", "aversión a las pérdidas")],
        graficos=[FuenteGrafica("reproduce", Fuente(358, "20", 150, "La función de valoración que es situación-dependiente.", "la función de valor"),
                                "FIGURA 3.1", "cambio en la riqueza ΔW en el horizontal y valor V en el vertical",
                                "la función de valor con su quiebre en la referencia; se añaden los dos resultados de la apuesta, su equivalente seguro y la "
                                "rama de pérdidas sin aversión")],
    ),
    escenarios=[
        Escenario("sin_aversion", "sin aversión a las pérdidas (λ = 1)", {"lam": 1.0},
                  "Si perder 10 pesara como ganar 10, la moneda se aceptaría: lo que la hacía rechazable era la mayor fuerza de las pérdidas.",
                  cadena=["λ = 1", "las dos ramas son simétricas", "pesa más ganar 14 que perder 10", "V > 0: se acepta"],
                  fuente=Fuente(613, "81", 96, "losses than they are made happy by equivalent gains.")),
        Escenario("loteria", "una probabilidad de 0,001 de ganar 5.000", {"G": 5000.0, "L": 0.0, "p": 0.001},
                  "El peso de esa probabilidad es varias veces mayor que ella: la apuesta vale bastante más que los 5 de su valor esperado y se juega.",
                  cadena=["p muy pequeña", "π(p) > p", "↑V", "equivalente seguro sobre el valor esperado", "se compra el billete"],
                  fuente=Fuente(613, "75", 90, "overweighting of low probabilities, the visitor to Las Vegas who prefers a")),
        Escenario("seguro", "una probabilidad de 0,001 de perder 5.000", {"G": 0.0, "L": 5000.0, "p": 0.999},
                  "La misma exageración hace temer de más un desastre raro: se paga por evitarlo más de los 5 que cuesta en promedio.",
                  cadena=["probabilidad de pérdida muy pequeña", "su peso es mayor que ella", "↓V", "equivalente seguro bajo el valor esperado", "se compra el seguro"],
                  fuente=Fuente(613, "75", 90, "to lose $5,000 over the loss of $5 from an insurance payment")),
        Escenario("perdida_segura", "perder 2.000 o nada, a cara o cruz", {"G": 0.0, "L": 2000.0},
                  "Entre pérdidas se prefiere arriesgar: la apuesta vale como perder unos 820 seguros, menos que los 1.000 de su valor esperado.",
                  cadena=["solo pérdidas", "v es convexa", "cada dólar perdido de más duele menos", "equivalente seguro sobre −1.000", "se prefiere el juego"],
                  fuente=Fuente(2577, "20", 20, "En la izquierda, el inversor prefiere el")),
    ],
    verificaciones=[
        Verificacion("la moneda de 14 contra 10", _v_moneda),
        Verificacion("efecto certeza, imposible con utilidad esperada", _v_certeza),
        Verificacion("lotería y seguro a la vez", _v_loteria_seguro),
        Verificacion("efecto reflejo", _v_reflejo),
        Verificacion("la función de pesos", _v_pesos),
        Verificacion("efecto dotación por bisección", _v_dotacion),
    ],
)
