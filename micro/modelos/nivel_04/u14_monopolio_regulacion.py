"""simuladores/micro/modelos/nivel_04/u14_monopolio_regulacion.py — monopolio, Lerner y regulación del precio (sección IV).

Ejercicio 2.1 de Church y Ware: demanda P(Q) = A − bQ y costo marginal constante c; con un costo fijo f, C(q) = f + cq
(economías de escala en todo q: monopolio natural).
  MR = A − 2bQ = c   →   Qm = (A − c)/2b,  Pm = (A + c)/2        L = (Pm − MC)/Pm = 1/ε        DWL = (Pm − c)(Qs − Qm)/2
  regulación: precio máximo entre Pm y c,  c + θ·(Pm − c);  Pc = c (θ = 0) y Pr = CMe, el precio viable más bajo
Reúne monopolio, índice de Lerner, pérdida de eficiencia, monopolio natural y regulación por costo marginal y medio.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cantidades(p):
    """(Qm, Qs con P = c, Qr con P = CMe); si ningún precio cubre los costos, la tercera es la de monopolio."""
    A, b, c, f = p["A"], p["b"], p["c"], p["f"]
    qm, disc = (A - c) / (2 * b), (A - c) ** 2 - 4 * b * f
    return qm, (A - c) / b, ((A - c + np.sqrt(disc)) / (2 * b) if disc >= 0 else qm)


def _vigente(p):
    """(Q, P) con el precio máximo."""
    P = p["c"] + p["theta"] * (p["A"] - p["c"]) / 2
    return (p["A"] - P) / p["b"], P


def _beneficio(p, Q):
    return (p["A"] - p["b"] * Q) * Q - p["f"] - p["c"] * Q


def _resultados(p):
    qm, qs, qr = _cantidades(p)
    Q, P = _vigente(p)
    return {"precio": P, "cantidad": Q, "índice de Lerner": (P - p["c"]) / P, "elasticidad de la demanda ε": P / (p["b"] * Q),
            "beneficio": _beneficio(p, Q), "excedente del consumidor": (p["A"] - P) * Q / 2,
            "pérdida irrecuperable de eficiencia": (P - p["c"]) * (qs - Q) / 2, "precio de coste medio Pr": p["A"] - p["b"] * qr,
            "pérdida de la empresa con P = CM": max(0.0, -_beneficio(p, qs))}


def _curvas(p):
    qm, qs, qr = _cantidades(p)
    Q, P = _vigente(p)
    A, b, c, f = (p[k] for k in ("A", "b", "c", "f"))
    x = np.linspace(0, min(A / b, 1.18 * qs), 300)
    im = A - 2 * b * x
    with np.errstate(all="ignore"):
        cme = np.where(x > 0, f / np.maximum(x, 1e-9) + c, np.nan)
    puntos = [(qs, c, "Pc")]
    if qr > 1.001 * qm and qs - qr > 0.02 * qs:
        puntos.append((qr, A - b * qr, "Pr"))
    if p["theta"] < 0.999:
        puntos.append((qm, (A + c) / 2, "Pm"))
    r = _resultados(p)
    return {"lineas": {"IMe (demanda)": (x, A - b * x, config.AZUL2), "IM": (x, np.where(im >= 0, im, np.nan), config.CIAN),
                       "CM": (x, np.full(x.size, c), config.ROJO), "CMe": (x, np.where(cme <= 1.1 * A, cme, np.nan), config.MORADO)},
            "equilibrio": (Q, P), "puntos": puntos,
            "anotacion": (f"Lerner $= {r['índice de Lerner']:.2f}$,  $\\varepsilon = {r['elasticidad de la demanda ε']:.2f}$\n"
                          f"beneficio: {r['beneficio']:.0f}\npérdida de eficiencia: {r['pérdida irrecuperable de eficiencia']:.0f}")}


def _ecuaciones_calibradas(p):
    Q, P = _vigente(p)
    qm = _cantidades(p)[0]
    return [f"$P = {p['A']:.0f} - {p['b']:.2f}\\,Q, \\quad MR = {p['A']:.0f} - {2 * p['b']:.2f}\\,Q$",
            f"$C = {p['f']:.0f} + {p['c']:.0f}\\,q$", f"$Q^m = {qm:.2f}, \\quad P^m = {(p['A'] + p['c']) / 2:.2f}, \\quad L^m = {(p['A'] - p['c']) / (p['A'] + p['c']):.2f}$",
            f"$\\theta = {p['theta']:.2f}: \\quad Q = {Q:.2f}, \\quad P = {P:.2f}, \\quad DWL = {(P - p['c']) * (_cantidades(p)[1] - Q) / 2:.1f}$"]


_P0 = {"theta": 1.0, "A": 100.0, "b": 1.0, "c": 20.0, "f": 1200.0}


def _azar(n, semilla=2):
    rng = np.random.default_rng(semilla)
    for _ in range(n):
        yield {"theta": rng.uniform(0, 1), "A": rng.uniform(80, 150), "b": rng.uniform(.5, 1.5), "c": rng.uniform(2, 30),
               "f": rng.uniform(0, 1500)}


def _v_formulas():
    """(2.14) a (2.21) de Church y Ware: Qm, Pm, beneficio (sin f), DWL y CS en función de A, b y c."""
    peor = 0.0
    for p in _azar(40):
        r, A, b, c = _resultados(dict(p, theta=1.0)), p["A"], p["b"], p["c"]
        peor = max(peor, abs(r["cantidad"] - (A - c) / (2 * b)), abs(r["precio"] - (A + c) / 2),
                   abs(r["beneficio"] + p["f"] - (A - c) ** 2 / (4 * b)), abs(r["pérdida irrecuperable de eficiencia"] - (A - c) ** 2 / (8 * b)),
                   abs(r["excedente del consumidor"] - (A - c) ** 2 / (8 * b)))
    return peor < 1e-8, f"error máximo {peor:.1e}; sin regular, CS = DWL y cada uno es la mitad del beneficio antes de f"


def _v_maximo():
    """La cantidad de monopolio frente a la búsqueda del beneficio máximo en una malla."""
    peor = 0.0
    for p in _azar(30):
        q = np.linspace(0, p["A"] / p["b"], 400001)
        peor = max(peor, abs(float(q[int(np.argmax(_beneficio(p, q)))]) - _cantidades(p)[0]))
    return peor < 5e-4, f"distancia máxima {peor:.1e} (malla de 7e-4)"


def _v_lerner():
    """L = 1/ε sin regular, y la regulación lo baja hasta 0 con P = CM."""
    peor, cero = 0.0, 0.0
    for p in _azar(50):
        r = _resultados(dict(p, theta=1.0))
        peor = max(peor, abs(r["índice de Lerner"] - 1 / r["elasticidad de la demanda ε"]))
        cero = max(cero, abs(_resultados(dict(p, theta=0.0))["índice de Lerner"]))
    return peor < 1e-12 and cero < 1e-12, f"|L − 1/ε| ≤ {peor:.1e}; con P = CM, L ≤ {cero:.1e}"


def _v_perdida():
    """La pérdida es la integral de demanda − CM hasta Qs, y baja siempre que se baja el precio máximo."""
    peor, ok = 0.0, True
    for p in _azar(30):
        Q, qs, m = _vigente(p)[0], _cantidades(p)[1], 2000
        x = Q + (np.arange(m) + .5) * (qs - Q) / m
        area = float(np.sum(p["A"] - p["b"] * x - p["c"])) * (qs - Q) / m
        peor = max(peor, abs(area - _resultados(p)["pérdida irrecuperable de eficiencia"]))
        w = [_resultados(dict(p, theta=t))["pérdida irrecuperable de eficiencia"] for t in np.linspace(0, 1, 11)]
        ok &= bool(np.all(np.diff(w) > 0))
    return peor < 1e-8 and ok, f"diferencia máxima {peor:.1e}; la pérdida crece con θ"


def _v_costo_medio():
    """Pr da beneficio nulo y es el precio más bajo sin pérdidas (búsqueda); con P = CM se pierde exactamente f."""
    peor, n = 0.0, 0
    for p in _azar(60):
        if (p["A"] - p["c"]) ** 2 < 4 * p["b"] * p["f"]:
            continue
        n += 1
        q = _cantidades(p)[2]
        x = np.linspace(0, p["A"] / p["b"], 200001)
        mayor = float(x[_beneficio(p, x) >= -1e-9].max())
        peor = max(peor, abs(_beneficio(p, q)) / 1000, abs(mayor - q) / 100, abs(_beneficio(p, _cantidades(p)[1]) + p["f"]) / 1000)
    base = _resultados(_P0)
    return peor < 1e-4 and n > 30 and abs(base["precio de coste medio Pr"] - 40) < 1e-9, \
        f"{n} monopolios viables, error {peor:.1e}; base: Pr = {base['precio de coste medio Pr']:.0f}"


def _v_lineas():
    """IM es la derivada de P·Q, CMe es el costo entre Q, y cada punto dibujado está donde dice la figura."""
    c = _curvas(dict(_P0, theta=0.5))
    L = {k: (np.asarray(x), np.asarray(y)) for k, (x, y, _c) in c["lineas"].items()}
    x, d = L["IMe (demanda)"]
    im, me = L["IM"][1], L["CMe"][1]
    num, v, w = np.gradient(x * d, x)[1:-1], np.isfinite(im[1:-1]), np.isfinite(me)
    (q1, p1, _a), (q2, p2, _b), (q3, p3, _e) = c["puntos"]
    e = max(np.max(np.abs(num[v] - im[1:-1][v])), np.max(np.abs((1200 + 20 * x[w]) / x[w] - me[w])),
            abs(p1 - 20), abs(1200 / q2 + 20 - p2), abs(100 - 2 * q3 - 20), abs(100 - q3 - p3))
    return e < 1e-8, f"error máximo {e:.1e}: Pc = {p1:.0f}, Pr = {p2:.0f}, Pm = {p3:.0f}"


MODELO = Modelo(
    id="u14", nivel=4, nombre="Monopolio: poder de mercado, pérdida de eficiencia y regulación",
    xlabel="Cantidad ($Q$)", ylabel="Precio y costos ($P$)",
    parametros=[
        Parametro("theta", _P0["theta"], 0, 1, 0.05, "Precio máximo, entre Pc y Pm (θ)", grupo="regulación",
                  definicion="1: sin regular (Pm); 0: precio igual al coste marginal (Pc); en medio, un precio máximo intermedio"),
        Parametro("A", _P0["A"], 80, 150, 5, "Disposición máxima a pagar A", grupo="demanda", unidad="dólares",
                  definicion="precio al que nadie compra"),
        Parametro("b", _P0["b"], 0.5, 1.5, 0.05, "Pendiente de la demanda b", grupo="demanda", unidad="dólares por unidad",
                  definicion="cuánto baja el precio por cada unidad más vendida"),
        Parametro("c", _P0["c"], 2, 30, 1, "Coste marginal c", grupo="costos", unidad="dólares", definicion="lo que cuesta cada unidad"),
        Parametro("f", _P0["f"], 0, 1500, 50, "Costo fijo f", grupo="costos", unidad="dólares",
                  definicion="lo que cuesta empezar a producir; si es positivo, el coste medio siempre decrece"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto más caro vende una empresa sin rivales, qué pierde la sociedad, y qué precio debería imponerle un regulador?",
        contexto="Lerner (1934) propuso medir el poder de mercado con el margen, y Harberger (1954) estimó la pérdida que causa. Donde más se "
                 "regulan los precios, dicen Pindyck y Rubinfeld, es en los monopolios naturales, como las compañías locales de servicios "
                 "públicos.",
        autores="Lerner (1934); Harberger (1954), según Church y Ware; la regulación, de Pindyck y Rubinfeld.",
        supuestos=["Un solo vendedor, sin entrada, que cobra un precio único.", "Demanda lineal y conocida también por el regulador.",
                   "Costo fijo f y costo marginal constante c: con f > 0 el coste medio siempre decrece.",
                   "La empresa regulada atiende toda la demanda al precio fijado."],
        variables=[("P, Q", "precio y cantidad — endógenas"), ("θ", "precio máximo — política"),
                   ("A, b, c, f", "demanda y costos — exógenas")],
        ecuaciones=[
            Ecuacion("MR(Q) = A - 2b\\,Q", "ingreso marginal", "vender una unidad más baja el precio de todas",
                     Fuente(1772, "35", 68, "we find that the marginal revenue function is"), "(2.13)", relacion="literal",
                     notacion="MR → IM; es P(Q) = A − bQ"),
            Ecuacion("Q^m = \\frac{A - c}{2b}", "cantidad de monopolio", "donde el ingreso marginal iguala al costo marginal",
                     Fuente(1772, "35", 68, "Marginal cost is c, so using (2.13) and (2.12)"), "(2.14)", relacion="literal"),
            Ecuacion("L = \\frac{P^m - MC(Q^m)}{P^m} = \\frac{1}{\\varepsilon}", "índice de Lerner",
                     "el margen es mayor cuanto menos responde la demanda",
                     Fuente(1772, "36", 69, "ratio of the firm’s profit margin P m − MC(Q m ) and its"), "(2.25)", relacion="literal"),
            Ecuacion("DWL = \\frac{(P^m - c)(Q^s - Q^m)}{2}", "pérdida de eficiencia",
                     "las ventas que valían más de lo que costaban y no se hacen",
                     Fuente(1772, "35", 68, "DWL equals the area of the dark triangle"), "(2.17)", relacion="literal",
                     notacion="con regulación, Pm y Qm son los vigentes"),
            Ecuacion("C(q) = f + c\\,q", "costo con economías de escala",
                     "el coste medio, f/q + c, cae en todo q: monopolio natural",
                     Fuente(1772, "104", 137, "is characterized by global economies of scale"), "s. n.", relacion="literal")],
        derivacion=["P(Q)\\,Q = A\\,Q - b\\,Q^2 \\quad\\Rightarrow\\quad MR = A - 2b\\,Q",
                    "A - 2b\\,Q = c \\quad\\Rightarrow\\quad Q^m = \\frac{A-c}{2b}, \\quad P^m = \\frac{A+c}{2}",
                    "P = c \\quad\\Rightarrow\\quad Q^s = \\frac{A-c}{b}, \\quad \\pi = -f",
                    "P = \\frac{f}{Q} + c \\quad (\\mathrm{precio}\\ P_r\\ \\mathrm{de\\ coste\\ medio})"],
        intuicion="El monopolista no cobra lo más que puede: cobra hasta donde perder un cliente duele más que ganar margen con los "
                  "demás. Lo que se pierde son las ventas que valían más de lo que costaban. Bajar el precio al costo marginal las "
                  "recupera, pero si hay una red cara que pagar, la empresa quiebra o hay que subsidiarla.",
        equilibrio="Sin regular, el corte del ingreso marginal con el costo marginal, con el precio leído en la demanda. El regulador se "
                   "mueve sobre la demanda: de la izquierda (monopolio) a la derecha (P = CMg), y en medio está el punto donde el "
                   "precio iguala al costo medio.",
        limitaciones=["El regulador conoce los costos y la demanda; en la práctica es difícil averiguarlos.",
                      "Sin discriminación de precios ni calidad.",
                      "Si ningún precio cubre el costo fijo, el «precio de coste medio» que se muestra es el de monopolio. "
                      "Calibración ilustrativa."],
        evolucion="u13 es el mismo mercado con entrada libre; u17 lo lleva a pocas empresas (J = 1 es este modelo); u04 muestra quién se "
                  "queda con la renta cuando se protege un mercado.",
        fuentes=[Fuente(727, "422", 458, "Si se regulara el precio para que fuera Pc, la empresa perdería dinero y quebraría",
                        "regulación de un monopolio natural"),
                 Fuente(727, "423", 459, "se halla en un punto en el que se cortan las curvas de coste medio", "precio de coste medio"),
                 Fuente(794, "405", 423, "fijación del precio en función del costo marginal implicará que la empresa opere con pérdidas",
                        "pérdida con P = CMg y costos decrecientes")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "422", 458, "La fijación del precio en Pr genera el mayor nivel posible de producción"), "FIGURA 10.12",
                                ejes="cantidad en el horizontal y precio en el vertical",
                                como="IMe (la demanda), IM, CM y CMe, con los precios Pm, Pr (P = CMe) y Pc (P = CMg)")],
    ),
    escenarios=[
        Escenario("costo_marginal", "el regulador impone P = CM (θ = 0)", {"theta": 0.0},
                  "Desaparece la pérdida de eficiencia, pero el precio no cubre el coste medio: la empresa pierde su costo fijo y quebraría.",
                  cadena=["P = Pc", "↑Q hasta la eficiente", "pérdida de eficiencia nula", "P < CMe", "beneficio = −f"],
                  fuente=Fuente(727, "422", 458, "Si se regulara el precio para que fuera Pc, la empresa perdería dinero y quebraría")),
        Escenario("coste_medio", "el precio máximo es Pr, donde P = CMe (θ = 0,5)", {"theta": 0.5},
                  "La empresa no obtiene ningún beneficio y la producción es la mayor posible sin que quiebre.",
                  cadena=["P = Pr = CMe", "beneficio nulo", "↑Q", "↓ pérdida de eficiencia"],
                  fuente=Fuente(727, "423", 459, "la empresa no obtiene ningún beneficio monopolístico y la producción es la mayor")),
        Escenario("precio_intermedio", "un precio máximo algo menor que Pm (θ = 0,75)", {"theta": 0.75},
                  "A medida que se baja el precio, la cantidad producida aumenta y la pérdida de eficiencia disminuye.",
                  cadena=["↓ precio máximo", "IM = precio hasta esa cantidad", "↑Q", "↓ pérdida de eficiencia", "↓ beneficio"],
                  fuente=Fuente(727, "421", 457, "la cantidad producida continúa aumentando y la pérdida irrecuperable de eficiencia disminuye")),
        Escenario("menos_elastica", "el coste marginal baja a 5: en el óptimo la demanda es menos elástica", {"c": 5.0},
                  "El monopolio baja el precio a un punto de la demanda menos elástico y el índice de Lerner sube: L es la inversa de la "
                  "elasticidad.",
                  cadena=["↓c", "↑Q y ↓P", "↓ε en el óptimo", "↑ Lerner"],
                  fuente=Fuente(1772, "36", 69, "The more elastic demand, the larger ε and the smaller the price distortion")),
    ],
    verificaciones=[
        Verificacion("fórmulas (2.14) a (2.21) de Church y Ware", _v_formulas),
        Verificacion("la cantidad de monopolio maximiza el beneficio (malla)", _v_maximo),
        Verificacion("Lerner = 1/ε y Lerner = 0 con P = CM", _v_lerner),
        Verificacion("pérdida de eficiencia = integral de demanda − CM", _v_perdida),
        Verificacion("precio de coste medio: beneficio nulo y mínimo viable", _v_costo_medio),
        Verificacion("las líneas y los tres precios dibujados", _v_lineas),
    ],
)
