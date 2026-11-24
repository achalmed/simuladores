"""simuladores/micro/modelos/nivel_13/u46_hotelling.py — recurso agotable: la regla de Hotelling (sección XIII).

Apuntes de Xabadia (tema 4): una mina con existencias S se extrae en dos periodos; demanda p = a − b·q y costo de extracción c.
  competencia   (p1 − c) = (1 + r)(p0 − c): la renta crece al ritmo del interés
                →  q0 = [r·(a − c) + b·S]/[b·(2 + r)],  q1 = S − q0
  monopolio     lo mismo con el ingreso marginal a − 2b·q en lugar del precio
Ejemplo resuelto: a = 700, b = 0,25, c = 200, r = 0,05, S = 2500  →  q0 = 1268, q1 = 1232.
La restricción es q0 + q1 ≤ S (p. 11 de los apuntes). El ejemplo del monopolio la toma con igualdad (1243,9 y 1256,1) y su renta
marginal sale negativa: sin obligarlo a agotar, el monopolista extrae 1000 en cada periodo y deja 500.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _reparto(p):
    """(q0, q1) óptimos: si el recurso no es escaso se extrae lo que dejaría la renta marginal en cero."""
    A, r, S = p["a"] - p["c"], p["r"], p["S"]
    b = p["b"] * (2 if p["mono"] >= 0.5 else 1)
    if S >= 2 * A / b:
        return A / b, A / b
    q0 = min(S, max(0.0, (r * A + b * S) / (b * (2 + r))))
    return q0, S - q0


def _renta(p, q):
    """Renta marginal: precio (o ingreso marginal) menos costo de extracción."""
    return p["a"] - p["c"] - p["b"] * (2 if p["mono"] >= 0.5 else 1) * q


def _resultados(p):
    q0, q1 = _reparto(p)
    p0, p1, r = p["a"] - p["b"] * q0, p["a"] - p["b"] * q1, p["r"]
    R0, R1 = _renta(p, q0), _renta(p, q1)
    exc = lambda q: p["b"] * q ** 2 / 2
    return {"extracción hoy q0": q0, "extracción mañana q1": q1, "precio hoy p0": p0, "precio mañana p1": p1,
            "renta marginal de hoy": R0, "renta marginal de mañana": R1, "valor presente de la renta de mañana": R1 / (1 + r),
            "crecimiento de la renta (%)": 100 * (R1 / R0 - 1) if R0 > 1e-9 else 0.0, "crecimiento del precio (%)": 100 * (p1 / p0 - 1),
            "valor presente del beneficio": (p0 - p["c"]) * q0 + (p1 - p["c"]) * q1 / (1 + r),
            "valor presente del bienestar": (p0 - p["c"]) * q0 + exc(q0) + ((p1 - p["c"]) * q1 + exc(q1)) / (1 + r)}


def _curvas(p):
    q0, q1 = _reparto(p)
    S = p["S"]
    x = np.linspace(0, S, 300)
    R0, R1 = _renta(p, x), _renta(p, S - x) / (1 + p["r"])
    ver = lambda y: np.where(y >= 0, y, np.nan)
    que = "ingreso marginal menos costo" if p["mono"] >= 0.5 else "precio menos costo"
    lineas = {"renta de hoy $R_0$": (x, ver(R0), config.AZUL2), "valor presente de la renta de mañana $R_1$": (x, ver(R1), config.ROJO)}
    if p["mono"] >= 0.5:
        c = dict(p, mono=0.0)
        lineas["$R_0$ en competencia"] = (x, ver(_renta(c, x)), config.GRIS)
        lineas["$R_1$ en competencia"] = (x, ver(_renta(c, S - x) / (1 + p["r"])), config.DORADO)
    return {"lineas": lineas, "equilibrio": (q0, _renta(p, q0)),
            "anotacion": (f"hoy {q0:.0f} a {p['a'] - p['b'] * q0:.1f};  mañana {q1:.0f} a {p['a'] - p['b'] * q1:.1f}\n"
                          f"renta: {que}" + (";  sobra recurso" if q0 + q1 < S - 1e-9 else ""))}


def _ecuaciones_calibradas(p):
    q0, q1 = _reparto(p)
    k = 2 if p["mono"] >= 0.5 else 1
    A, B = p["a"] - p["c"], p["b"] * k
    return [f"$R_0 = {A:.0f} - {B:.2f}\\,q_0, \\quad R_1 = {A:.0f} - {B:.2f}\\,q_1$",
            f"${A:.0f} - {B:.2f}\\,q_0 = \\frac{{{A:.0f} - {B:.2f}\\,q_1}}{{{1 + p['r']:.3f}}}, \\quad q_0 + q_1 = {p['S']:.0f}$",
            f"$q_0 = {q0:.1f}, \\quad q_1 = {q1:.1f}, \\quad p_0 = {p['a'] - p['b'] * q0:.1f}, \\quad p_1 = {p['a'] - p['b'] * q1:.1f}$"]


_P0 = {"a": 700.0, "b": 0.25, "c": 200.0, "r": 0.05, "S": 2500.0, "mono": 0.0}


def _v_ejemplo():
    """El ejemplo resuelto en competencia: 1268 y 1232 a 383 y 392, con renta de 183."""
    c = _resultados(_P0)
    ok = round(c["extracción hoy q0"]) == 1268 and round(c["extracción mañana q1"]) == 1232 and round(c["precio hoy p0"]) == 383 \
        and round(c["precio mañana p1"]) == 392 and round(c["renta marginal de hoy"]) == 183
    return ok, f"{c['extracción hoy q0']:.1f} y {c['extracción mañana q1']:.1f} a {c['precio hoy p0']:.1f} y {c['precio mañana p1']:.1f}"


def _v_monopolio():
    """El monopolio de los apuntes, obligado a agotar (1243,9 y 1256,1 a 389 y 386): su renta marginal es negativa y gana menos que dejando recurso."""
    p = dict(_P0, mono=1.0)
    q0 = (p["r"] * 500 + 0.5 * p["S"]) / (0.5 * (2 + p["r"]))                      # la solución con q0 + q1 = S
    q1 = p["S"] - q0
    f = lambda z: 500 * z - 0.25 * z ** 2
    libre = _resultados(p)
    ok = round(q0, 1) == 1243.9 and round(q1, 1) == 1256.1 and round(700 - .25 * q0) == 389 and round(700 - .25 * q1) == 386 \
        and 500 - 0.5 * q0 < 0 and f(q0) + f(q1) / 1.05 < libre["valor presente del beneficio"] and libre["extracción hoy q0"] == 1000
    a, b = _resultados(dict(_P0, S=1500.0)), _resultados(dict(p, S=1500.0))         # con escasez, el monopolio vende menos hoy
    return ok and b["extracción hoy q0"] < a["extracción hoy q0"] and abs(b["crecimiento de la renta (%)"] - 5) < 1e-9, \
        f"obligado a agotar: {q0:.1f} y {q1:.1f}, renta marginal {500 - 0.5 * q0:.0f}; libre: 1000 y 1000. Con S = 1500: {b['extracción hoy q0']:.0f} < {a['extracción hoy q0']:.0f}"


def _v_optimos():
    """La competencia maximiza el bienestar y el monopolio su beneficio: malla de q0 en 300 minas."""
    rng, peor = np.random.default_rng(23), 0.0
    for _ in range(300):
        p = dict(_P0, a=rng.uniform(500, 900), b=rng.uniform(.15, .5), c=rng.uniform(0, 400), r=rng.uniform(0, .3), S=rng.uniform(500, 3500))
        x = np.linspace(0, p["S"], 4001)
        y = p["S"] - x
        for mono in (0.0, 1.0):
            q = dict(p, mono=mono)
            q0, q1 = _reparto(q)
            f = (lambda z: (p["a"] - p["c"]) * z - p["b"] * z ** 2 / (1 if mono else 2))
            peor = max(peor, ((f(x) + f(y) / (1 + p["r"])).max() - (f(q0) + f(q1) / (1 + p["r"]))) / abs(f(q0) + f(q1) / (1 + p["r"])))
    return peor < 1e-9, f"ganancia relativa máxima de otro reparto: {peor:.1e}"


def _v_regla():
    """Regla de Hotelling: la renta crece justo r y el precio, menos que r si extraer cuesta."""
    peor, mal = 0.0, 0
    for r in (0.01, 0.05, 0.15):
        for c in (0.0, 100.0, 200.0):
            res = _resultados(dict(_P0, r=r, c=c, S=2000.0))
            peor = max(peor, abs(res["crecimiento de la renta (%)"] - 100 * r))
            mal += (res["crecimiento del precio (%)"] > 100 * r + 1e-9) or (c > 0 and res["crecimiento del precio (%)"] >= 100 * r)
    return peor < 1e-9 and mal == 0, f"la renta crece r (error {peor:.1e}) y el precio sin costo crece igual; con costo, menos"


def _v_arbitraje():
    """El ejemplo de los apuntes: con 120 hoy, 130 mañana y 10 % de interés, conviene extraer hoy (132 > 130; 118,18 < 120)."""
    hoy, manana = 120 * 1.1, 130 / 1.1
    return abs(hoy - 132) < 1e-9 and round(manana, 2) == 118.18 and hoy > 130, f"120·1,1 = {hoy:.0f} frente a 130; 130/1,1 = {manana:.2f} frente a 120"


MODELO = Modelo(
    id="u46", nivel=13, nombre="Recurso agotable: la regla de Hotelling",
    xlabel="Extracción de hoy, $q_0$ (la de mañana es el resto)", ylabel="Renta por unidad extraída",
    parametros=[
        Parametro("a", _P0["a"], 500, 900, 10, "Precio máximo de la demanda (a)", grupo="demanda y costo", unidad="u. m.",
                  definicion="ordenada de la demanda inversa, la misma en los dos periodos"),
        Parametro("b", _P0["b"], 0.15, 0.5, 0.01, "Pendiente de la demanda (b)", grupo="demanda y costo", unidad="u. m. por Tm",
                  definicion="cuánto baja el precio por cada tonelada más"),
        Parametro("c", _P0["c"], 0, 400, 10, "Costo de extraer (c)", grupo="demanda y costo", unidad="u. m.",
                  definicion="lo que cuesta extraer cada tonelada"),
        Parametro("r", _P0["r"], 0, 0.3, 0.01, "Tasa de interés (r)", grupo="recurso", unidad="por periodo",
                  definicion="lo que rinde el dinero de un periodo al otro"),
        Parametro("S", _P0["S"], 500, 3500, 50, "Existencias del recurso (S)", grupo="recurso", unidad="Tm",
                  definicion="lo que hay en la mina para los dos periodos"),
        Parametro("mono", _P0["mono"], 0, 1, 1, "¿Monopolio? (0 competencia, 1 monopolio)", grupo="recurso", unidad="sí/no",
                  definicion="1 si un solo dueño vende todo el recurso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si lo que se saca hoy de una mina no se podrá sacar mañana, ¿cuánto conviene extraer ahora y cómo debe moverse el precio?",
        contexto="Hotelling (1931) trató la mina como un activo: dejarla en la tierra tiene que rendir lo mismo que venderla y poner el dinero a "
                 "interés. De ahí salió la regla que lleva su nombre.",
        autores="Hotelling (1931); exposición de los apuntes de Xabadia.",
        supuestos=["Existencias conocidas, sin descubrimientos ni reciclaje.",
                   "Dos periodos con la misma demanda lineal y el mismo costo de extracción.",
                   "El dueño puede poner el dinero a la tasa r.",
                   "Sin daños ambientales por extraer o consumir."],
        variables=[("q_0, q_1, p_0, p_1", "extracción y precio de cada periodo — endógenos"), ("a, b, c", "demanda y costo — exógenos"),
                   ("r, S", "interés y existencias — exógenos")],
        ecuaciones=[Ecuacion("\\max\\; p_0 q_0 - C(q_0) + \\frac{1}{1+r}\\left(p_1 q_1 - C(q_1)\\right), \\quad q_0 + q_1 = S", "problema del dueño",
                             "repartir lo que hay entre hoy y mañana",
                             Fuente(2312, "23", 24, "Una empresa competitiva quiere maximizar sus beneficios a través de la determinación de la extracción"), "s. n.", relacion="literal"),
                    Ecuacion("(p_1 - c) = (1 + r)\\,(p_0 - c)", "regla de Hotelling",
                             "la renta tiene que crecer lo mismo que el dinero en el banco",
                             Fuente(2312, "9", 10, "Suponemos unos costes marginales de extracción"), "s. n.", relacion="literal"),
                    Ecuacion("q_0 = \\frac{r\\,(a - c) + b\\,S}{b\\,(2 + r)}, \\quad q_1 = S - q_0", "extracción óptima",
                             "con r positivo se extrae algo más hoy que mañana",
                             Fuente(2312, "23", 24, "Los técnicos han informado que los costes de extracción son constantes e iguales a"), "s. n.", relacion="algebra",
                             pasos="en 700 − 0,25q₀ − 200 = λ y 1,05⁻¹(700 − 0,25q₁ − 200) = λ se escriben a, b, c y r; se igualan con q₁ = S − q₀ y se despeja q₀"),
                    Ecuacion("a - c - 2b\\,q_0 = \\frac{a - c - 2b\\,q_1}{1 + r}", "monopolio",
                             "el dueño único iguala el valor presente de sus rentas marginales",
                             Fuente(2312, "25", 26, "¿Cuál sería la solución de monopolio?"), "s. n.", relacion="algebra",
                             pasos="500 − 0,5q₀ = 1,05⁻¹(500 − 0,5q₁) con a, b, c y r; vale mientras esa renta no sea negativa, porque la restricción es q₀ + q₁ ≤ S (p. 11): si sobra recurso, cada periodo se extrae hasta que la renta marginal es cero")],
        derivacion=["p_0 - c = \\lambda, \\qquad \\frac{p_1 - c}{1 + r} = \\lambda",
                    "(a - c) - b\\,q_0 = \\frac{(a - c) - b\\,(S - q_0)}{1 + r}",
                    "(1+r)(a-c) - (1+r)\\,b\\,q_0 = (a - c) - b\\,S + b\\,q_0",
                    "q_0 = \\frac{r\\,(a-c) + b\\,S}{b\\,(2+r)}"],
        intuicion="Cada tonelada que se saca hoy deja de sacarse mañana: además del costo de extraer, hay un costo de usuario. Si la renta creciera "
                  "menos que el interés, todos venderían hoy y el precio de hoy caería; si creciera más, todos esperarían. Se ajusta hasta que da igual.",
        equilibrio="El cruce de la renta de hoy con el valor presente de la de mañana. Si hay recurso de sobra, la renta es cero y el precio es el costo.",
        limitaciones=["Dos periodos: con más, el precio sube en cada uno hasta que se agota o aparece un sustituto.",
                      "Los apuntes señalan por qué cuesta verla en los datos: descubrimientos, sustitutos, costos distintos y mercados no competitivos.",
                      "El costo de extraer no sube al agotarse la mina.",
                      "En el ejemplo de monopolio los apuntes obligan a agotar la mina; aquí se permite dejar recurso, que es lo que más gana.",
                      "Las cifras de la base son las del ejemplo de la obra; no son datos."],
        evolucion="El recurso que se repone, y que se pierde por ser de todos, es la pesquería (u34). Repartir el consumo en el tiempo está en u09; "
                  "el monopolio de un solo periodo, en u14.",
        fuentes=[Fuente(2312, "13", 14, "La Regla de Hotelling nos indica la tasa de crecimiento de la renta de la", "la regla"),
                 Fuente(2310, "5", 6, "Los precios del “mineral” suben a una tasa menor que la tasa de interés", "resumen de resultados"),
                 Fuente(2312, "26", 27, "Resultados competencia versus monopolio", "las cifras de los dos casos")],
        graficos=[FuenteGrafica("reproduce", Fuente(2312, "24", 25, "presente de las rentas en un modelo de dos períodos es igual en el punto", "las dos rentas"),
                                "Renta (R0)", "extracción del periodo 0 en el horizontal (la del 1 se lee desde la derecha); renta en el vertical",
                                "la recta R0 y la del valor presente de R1, que se cruzan en A (1268; 183)")],
    ),
    escenarios=[
        Escenario("monopolio", "un solo dueño vende todo el recurso", {"mono": 1.0},
                  "El monopolista vende menos hoy que la competencia y el precio de hoy sube. Con tanto recurso, ni siquiera lo agota: vende 1.000 en cada "
                  "periodo y deja 500. (Los apuntes lo obligan a vender todo y obtienen 1.243,9 y 1.256,1.)",
                  cadena=["mira el ingreso marginal y no el precio", "renta marginal menor", "↓q₀ y ↓q₁", "↑p₀ y ↑p₁", "queda recurso en la mina"],
                  fuente=Fuente(2312, "26", 27, "Resultados competencia versus monopolio")),
        Escenario("interes_alto", "la tasa de interés sube a 15 %", {"r": 0.15},
                  "Esperar tiene que rendir más: se saca más hoy, baja el precio de hoy y sube el de mañana.",
                  cadena=["↑r", "↓ valor presente de la renta de mañana", "↑q₀", "↓p₀", "↓q₁, ↑p₁"],
                  fuente=Fuente(2310, "11", 12, "Aumento en los tipos de interés")),
        Escenario("mas_existencias", "la mina tiene 3.000 en vez de 2.500", {"S": 3000.0},
                  "Con más recurso se extrae más en los dos periodos, bajan los dos precios y la renta, que mide la escasez, también baja.",
                  cadena=["↑S", "↑q₀ y ↑q₁", "↓p₀ y ↓p₁", "↓ renta de escasez"],
                  fuente=Fuente(2310, "9", 10, "Aumento en el stock de recurso")),
    ],
    verificaciones=[
        Verificacion("el ejemplo resuelto: 1268 y 1232", _v_ejemplo),
        Verificacion("el monopolio de los apuntes y el que puede dejar recurso", _v_monopolio),
        Verificacion("cada reparto es el mejor (malla, 300 minas)", _v_optimos),
        Verificacion("la renta crece al ritmo del interés", _v_regla),
        Verificacion("arbitraje entre hoy y mañana", _v_arbitraje),
    ],
)
