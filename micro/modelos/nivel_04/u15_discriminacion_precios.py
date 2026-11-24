"""simuladores/micro/modelos/nivel_04/u15_discriminacion_precios.py — discriminación de precios y tarifa en dos partes (sección IV).

Ejemplos 13.4 y 13.5 de Nicholson: dos mercados con demanda q_i = A_i − b_i·P y costo marginal constante c.
  tercer grado     IMg_i = A_i/b_i − 2q_i/b_i = c  →  P_i = (A_i/b_i + c)/2
  precio único     para los dos: IMg de la demanda conjunta = c
  dos partes T(q) = a + p·q: tarifa de Oi, p = c y a = excedente del que menos gana; tarifa óptima que atiende a los dos,
                   máximo de 2a + (p − c)(q1 + q2) con a = excedente del que menos gana
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _q(p, i, P):
    return max(0.0, p[f"A{i}"] - p[f"b{i}"] * P)


def _exc(p, i, P):
    """Excedente del consumidor del mercado i al precio P."""
    return _q(p, i, P) ** 2 / (2 * p[f"b{i}"])


def _tope(p):
    return min(p["A1"] / p["b1"], p["A2"] / p["b2"])


def _benef_dos(p, P):
    a = min(_exc(p, 1, P), _exc(p, 2, P))
    return 2 * a + (P - p["c"]) * (_q(p, 1, P) + _q(p, 2, P))


def _plan(p):
    """(P1, P2, cuota fija) del plan vigente: 0 precio único, 1 tercer grado, 2 tarifa de Oi, 3 tarifa óptima en dos partes."""
    k, c, B = round(p["plan"]), p["c"], p["b1"] + p["b2"]
    if k == 1:
        return (p["A1"] / p["b1"] + c) / 2, (p["A2"] / p["b2"] + c) / 2, 0.0
    if k == 0:
        P = min(((p["A1"] + p["A2"]) / B + c) / 2, _tope(p))
        return P, P, 0.0
    if k == 2:
        return c, c, min(_exc(p, 1, c), _exc(p, 2, c))
    # tarifa óptima: π = 2a + (p − c)(q1 + q2); con L el de menos excedente, q_H − q_L = (b1 + b2)(p − c)
    cand = [c, _tope(p)]
    for h, l in ((1, 2), (2, 1)):
        cand.append((p[f"A{h}"] - p[f"A{l}"] + B * c) / (2 * p[f"b{h}"]))
    r1, r2 = np.sqrt(p["b1"]), np.sqrt(p["b2"])                       # precio en que los dos excedentes se igualan
    if abs(p["b1"] * r2 - p["b2"] * r1) > 1e-12:
        cand.append((p["A1"] * r2 - p["A2"] * r1) / (p["b1"] * r2 - p["b2"] * r1))
    P = max((min(max(x, 0.0), _tope(p)) for x in cand), key=lambda x: _benef_dos(p, x))
    return P, P, min(_exc(p, 1, P), _exc(p, 2, P))


def _beneficio(p):
    P1, P2, a = _plan(p)
    return 2 * a + (P1 - p["c"]) * _q(p, 1, P1) + (P2 - p["c"]) * _q(p, 2, P2)


def _resultados(p):
    P1, P2, a = _plan(p)
    c = p["c"]
    q1, q2 = _q(p, 1, P1), _q(p, 2, P2)
    return {"precio por unidad en el mercado 1": P1, "precio por unidad en el mercado 2": P2, "cuota fija a": a,
            "cantidad en el mercado 1": q1, "cantidad en el mercado 2": q2, "beneficio": _beneficio(p),
            "excedente de los consumidores": _exc(p, 1, P1) + _exc(p, 2, P2) - 2 * a,
            "pérdida de eficiencia": 0.5 * (P1 - c) * (_q(p, 1, c) - q1) + 0.5 * (P2 - c) * (_q(p, 2, c) - q2)}


def _curvas(p):
    P1, P2, a = _plan(p)
    q1, q2 = _q(p, 1, P1), _q(p, 2, P2)

    def lados(pend):
        xs, ys = [], []
        for i, s in ((1, -1), (2, 1)):
            q = np.linspace(0, p[f"A{i}"], 120)
            y = (p[f"A{i}"] - pend * q) / p[f"b{i}"]
            xs += [s * q, [np.nan]]
            ys += [np.where(y >= 0, y, np.nan), [np.nan]]
        return np.concatenate(xs), np.concatenate(ys)
    nombres = ["precio único", "tercer grado", "dos partes (Oi)", "dos partes (óptima)"]
    cuota = f",  cuota fija {a:.1f}" if a > 1e-9 else ""
    return {"lineas": {"demandas $D_1$ (izq.) y $D_2$ (der.)": (*lados(1.0), config.AZUL2),
                       "ingresos marginales": (*lados(2.0), config.ROJO),
                       "costo marginal": (np.array([-p["A1"], p["A2"]]), np.array([p["c"]] * 2), config.VERDE)},
            "puntos": [(-q1, P1, f"mercado 1: {q1:.1f} a {P1:.1f}"), (q2, P2, f"mercado 2: {q2:.1f} a {P2:.1f}")],
            "anotacion": f"{nombres[round(p['plan'])]}{cuota}\nbeneficio {_beneficio(p):.1f};  pérdida {_resultados(p)['pérdida de eficiencia']:.1f}"}


def _ecuaciones_calibradas(p):
    P1, P2, a = _plan(p)
    return [f"$q_1 = {p['A1']:.0f} - {p['b1']:.1f}\\,P_1, \\quad q_2 = {p['A2']:.0f} - {p['b2']:.1f}\\,P_2$",
            f"$IMg_1 = {p['A1'] / p['b1']:.1f} - {2 / p['b1']:.2f}\\,q_1, \\quad IMg_2 = {p['A2'] / p['b2']:.1f} - {2 / p['b2']:.2f}\\,q_2$",
            f"$P_1 = {P1:.2f}, \\quad P_2 = {P2:.2f}, \\quad a = {a:.2f}$", f"$\\pi = {_beneficio(p):.2f}$"]


_P0 = {"A1": 24.0, "b1": 1.0, "A2": 24.0, "b2": 2.0, "c": 6.0, "plan": 1.0}


def _v_nicholson():
    """Las cifras de los ejemplos 13.4 y 13.5: 99, 75, 72 y 81 de beneficio; pérdidas 49,5 y 37,5; tarifas 36 + 6q y 9 + 9q."""
    r = [_resultados(dict(_P0, plan=float(k))) for k in range(4)]
    b = [x["beneficio"] for x in r]
    ok = np.allclose(b, [75, 99, 72, 81]) and np.allclose([r[0]["pérdida de eficiencia"], r[1]["pérdida de eficiencia"]], [37.5, 49.5]) \
        and np.allclose([r[2]["cuota fija a"], r[3]["cuota fija a"], r[3]["precio por unidad en el mercado 1"]], [36, 9, 9])
    return ok, "beneficios " + ", ".join(f"{x:.0f}" for x in b) + " con precio único, tercer grado, Oi y tarifa óptima"


def _v_optimos():
    """Cada plan es el mejor de los suyos: búsqueda en malla de precios en 150 casos."""
    rng, peor = np.random.default_rng(16), 0.0
    for _ in range(150):
        p = dict(_P0, A1=rng.uniform(18, 40), b1=rng.uniform(.5, 3), A2=rng.uniform(18, 40), b2=rng.uniform(.5, 3), c=rng.uniform(0, 5))
        g = np.linspace(0, _tope(p), 4001)
        q = [np.maximum(0, p[f"A{i}"] - p[f"b{i}"] * g) for i in (1, 2)]
        unico = ((g - p["c"]) * (q[0] + q[1])).max()
        dos = (2 * np.minimum(q[0] ** 2 / (2 * p["b1"]), q[1] ** 2 / (2 * p["b2"])) + (g - p["c"]) * (q[0] + q[1])).max()
        tercero = 0.0
        for i in (1, 2):
            G = np.linspace(0, p[f"A{i}"] / p[f"b{i}"], 4001)
            tercero += ((G - p["c"]) * (p[f"A{i}"] - p[f"b{i}"] * G)).max()
        for k, v in ((0.0, unico), (1.0, tercero), (3.0, dos)):
            peor = max(peor, (v - _beneficio(dict(p, plan=k))) / v)
    return peor < 1e-9, f"ganancia relativa máxima de otro precio: {peor:.1e}"


def _v_elasticidad():
    """Regla de la inversa de la elasticidad (13.31): P1(1 + 1/e1) = P2(1 + 1/e2) = c; con 13.36, e1 = −15/9 y e2 = −3."""
    P1, P2, _a = _plan(_P0)
    e = [-_P0[f"b{i}"] * P / _q(_P0, i, P) for i, P in ((1, P1), (2, P2))]
    v = [P * (1 + 1 / x) for P, x in zip((P1, P2), e)]
    return np.allclose(v, 6) and np.allclose(e, [-15 / 9, -3]), f"e = {e[0]:.3f} y {e[1]:.3f}; P(1 + 1/e) = {v[0]:.2f} y {v[1]:.2f}"


def _v_cantidad():
    """Con demandas lineales la cantidad total es igual con precio único (atendiendo a los dos) y con tercer grado, y la pérdida es mayor."""
    rng, peor, mal, n = np.random.default_rng(17), 0.0, 0, 0
    while n < 100:
        p = dict(_P0, A1=rng.uniform(18, 40), b1=rng.uniform(.5, 3), A2=rng.uniform(18, 40), b2=rng.uniform(.5, 3), c=rng.uniform(0, 5))
        u, t = dict(p, plan=0.0), dict(p, plan=1.0)
        if _plan(u)[0] > _tope(p) - 1e-9:
            continue
        n += 1
        a, b = _resultados(u), _resultados(t)
        peor = max(peor, abs(a["cantidad en el mercado 1"] + a["cantidad en el mercado 2"] - b["cantidad en el mercado 1"] - b["cantidad en el mercado 2"]))
        mal += b["pérdida de eficiencia"] < a["pérdida de eficiencia"] - 1e-9
    return peor < 1e-9 and mal == 0, f"diferencia máxima de cantidad {peor:.1e}; casos con menor pérdida al discriminar: {mal} de {n}"


MODELO = Modelo(
    id="u15", nivel=4, nombre="Discriminación de precios y tarifa en dos partes",
    xlabel="Cantidad en el mercado 1 (izquierda)  |  cantidad en el mercado 2 (derecha)", ylabel="Precio ($P$)",
    parametros=[
        Parametro("plan", _P0["plan"], 0, 3, 1, "Plan: 0 único, 1 tercer grado, 2 Oi, 3 dos partes óptima", grupo="plan de precios",
                  definicion="0: un precio para los dos; 1: un precio en cada mercado; 2: cuota fija y precio igual al costo; 3: la mejor cuota y precio"),
        Parametro("A1", _P0["A1"], 18, 40, 1, "Demanda 1: cantidad a precio cero", grupo="mercado 1", unidad="unidades",
                  definicion="cantidad máxima que se demanda en el mercado 1"),
        Parametro("b1", _P0["b1"], 0.5, 3, 0.1, "Demanda 1: respuesta al precio", grupo="mercado 1", unidad="unidades por $",
                  definicion="cuánto cae la cantidad del mercado 1 por cada dólar de precio"),
        Parametro("A2", _P0["A2"], 18, 40, 1, "Demanda 2: cantidad a precio cero", grupo="mercado 2", unidad="unidades",
                  definicion="cantidad máxima que se demanda en el mercado 2"),
        Parametro("b2", _P0["b2"], 0.5, 3, 0.1, "Demanda 2: respuesta al precio", grupo="mercado 2", unidad="unidades por $",
                  definicion="cuánto cae la cantidad del mercado 2 por cada dólar de precio"),
        Parametro("c", _P0["c"], 0, 6, 0.5, "Costo marginal (c)", grupo="costos", unidad="$",
                  definicion="lo que cuesta cada unidad en cualquier mercado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si un monopolio puede cobrar precios distintos, ¿a quién le cobra más, cuánto gana y qué pierde la sociedad?",
        contexto="Pigou clasificó la discriminación de precios en tres grados. Oi (1971) estudió la tarifa en dos partes con el ejemplo de un "
                 "parque de diversiones: una entrada y un precio por cada juego.",
        autores="Pigou (1920), Robinson (1933), Oi (1971); exposición de Nicholson.",
        supuestos=["Un monopolio con costo marginal constante.",
                   "Dos mercados (o dos demandantes) con demandas lineales, sin reventa entre ellos.",
                   "En los planes de precio único y de dos partes la empresa atiende a los dos.",
                   "Con tarifa en dos partes todos pagan la misma cuota fija y el mismo precio por unidad."],
        variables=[("P_1, P_2, a", "precios y cuota fija — endógenos"), ("A_i, b_i, c", "demandas y costo — exógenos")],
        ecuaciones=[Ecuacion("q_1 = A_1 - b_1 P_1, \\quad q_2 = A_2 - b_2 P_2", "demandas",
                             "el mercado con menos respuesta al precio es el menos elástico",
                             Fuente(794, "401", 419, "Supongamos que las curvas de demanda en dos mercados separados están determinadas por"), "(13.33)", relacion="algebra",
                             pasos="la obra las trae con cifras, Q₁ = 24 − P₁ y Q₂ = 24 − 2P₂; se escriben A₁ = 24, b₁ = 1, A₂ = 24 y b₂ = 2"),
                    Ecuacion("IMg_1 = \\frac{A_1 - 2q_1}{b_1} = c = \\frac{A_2 - 2q_2}{b_2} = IMg_2", "tercer grado",
                             "en cada mercado, ingreso marginal igual al costo",
                             Fuente(794, "401", 419, "Para maximizar el beneficio en los dos mercados es necesario que"), "(13.34)", relacion="algebra",
                             pasos="la obra la trae con cifras, 24 − 2Q₁ = 6 = 12 − Q₂; con letras: de (13.33), P_i = (A_i − q_i)/b_i, y el ingreso "
                                   "marginal es la derivada de P_i·q_i, (A_i − 2q_i)/b_i"),
                    Ecuacion("P_i\\left(1 + \\frac{1}{e_i}\\right) = P_j\\left(1 + \\frac{1}{e_j}\\right)", "regla de la elasticidad",
                             "se cobra más donde la demanda es menos elástica",
                             Fuente(794, "399", 417, "el mismo en todos los mercados, esta regla da lugar a una política"), "(13.31)", relacion="literal"),
                    Ecuacion("T(q) = a + p\\,q", "tarifa en dos partes",
                             "una cuota por entrar y un precio por cada unidad",
                             Fuente(794, "402", 420, "donde a es la cuota fija y p el precio marginal que será pagado."), "(13.43)", relacion="literal"),
                    Ecuacion("\\pi = 2a + (p - c)(q_1 + q_2), \\quad a = \\frac{(A_L - b_L p)^2}{2\\,b_L}", "tarifa óptima en dos partes",
                             "a es el excedente del que menos gana (L), para que no se vaya",
                             Fuente(794, "404", 422, "debe ser igual al excedente del consumidor que obtiene la persona 2."), "(13.47)", relacion="algebra",
                             pasos="(13.47) con la demanda general: el excedente de L es ½·q_L·(A_L/b_L − p) = q_L²/(2b_L)"),
                    Ecuacion("p = \\frac{A_H - A_L + (b_1 + b_2)\\,c}{2\\,b_H}", "precio de la tarifa óptima",
                             "por encima del costo cuando H compra más que L",
                             Fuente(794, "404", 422, "debe ser igual al excedente del consumidor que obtiene la persona 2."), "(13.47)", relacion="algebra",
                             pasos="se deriva π respecto de p: −2q_L + q₁ + q₂ − (b₁ + b₂)(p − c) = 0, es decir q_H − q_L = (b₁ + b₂)(p − c), y se despeja p")],
        derivacion=["P_i = \\frac{A_i - q_i}{b_i} \\;\\Rightarrow\\; IMg_i = \\frac{A_i - 2q_i}{b_i}",
                    "IMg_i = c \\;\\Rightarrow\\; q_i = \\frac{A_i - b_i c}{2}, \\quad P_i = \\frac{1}{2}\\left(\\frac{A_i}{b_i} + c\\right)",
                    "\\pi(p) = \\frac{(A_L - b_L p)^2}{b_L} + (p - c)(q_1 + q_2)",
                    "\\pi'(p) = -2q_L + (q_1 + q_2) - (b_1 + b_2)(p - c) = 0",
                    "q_H - q_L = (b_1 + b_2)(p - c)"],
        intuicion="Separar mercados permite subir el precio a quien responde poco y bajarlo a quien responde mucho. Cuando no se puede separar, una "
                  "cuota fija saca parte del excedente sin encarecer cada unidad; pero si la cuota es la misma para todos, la limita quien menos "
                  "gana, y conviene subir algo el precio por unidad para cobrar más al que más compra.",
        equilibrio="Cada plan es el que más beneficio da entre los suyos. Con tercer grado, el punto de cada mercado está sobre su demanda, en la "
                   "cantidad en que su ingreso marginal corta al costo.",
        limitaciones=["La reventa entre mercados anularía la discriminación.",
                      "Con las cifras de la base, vender solo al mercado 1 a 15 da 81, más que el precio común de 11 (75), y una tarifa solo para el demandante 1 daría 162: aquí se supone que se atiende a los dos.",
                      "Con una cuota distinta para cada uno (primer grado) se extraería todo el excedente.",
                      "Las cifras son las de los ejemplos de la obra; no son datos."],
        evolucion="Con un solo mercado y un solo precio es el monopolio (u14).",
        fuentes=[Fuente(794, "400", 418, "Si dos mercados están separados, el monopolista puede maximizar su beneficio vendiendo su producto a", "tercer grado"),
                 Fuente(794, "403", 421, "Una tarifa Oi. Para poder aplicar una tarifa de dos partes como la sugerida por", "ejemplo 13.5"),
                 Fuente(1772, "166", 199, "The simplest second-degree price discrimination scheme is a two-part", "tarifa en dos partes")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "400", 418, "La figura 13.5 ilustra este resultado en el caso de dos mercados que el monopolio", "los dos mercados"),
                                "FIGURA 13.5", "precio en el vertical; cantidad del mercado 1 hacia la izquierda y del mercado 2 hacia la derecha",
                                "las dos demandas, sus ingresos marginales, el costo marginal y los precios de cada mercado; las cantidades del mercado 1 "
                                "van con signo negativo solo para dibujarlas a la izquierda")],
    ),
    escenarios=[
        Escenario("precio_unico", "se eliminan las barreras: un solo precio para los dos mercados", {"plan": 0.0},
                  "Con el precio común de 11 se vende lo mismo en total (15), repartido de otro modo: el mercado 1 gana y el 2 pierde. El beneficio baja a 75 y "
                  "la pérdida de eficiencia también, a 37,5.",
                  cadena=["un solo precio", "baja en el mercado 1 y sube en el 2", "misma cantidad total", "↓ beneficio", "↓ pérdida de eficiencia"],
                  fuente=Fuente(794, "402", 420, "Por tanto, para maximizar el beneficio es necesario que Q = 15, P = 11.")),
        Escenario("tarifa_oi", "entrada de 36 y cada unidad al costo", {"plan": 2.0},
                  "Se consume lo eficiente y no hay pérdida, pero la entrada la limita el demandante 2 y el beneficio, 72, es el menor de todos.",
                  cadena=["p = c", "cantidades eficientes", "cuota = excedente del que menos gana", "↓ beneficio", "pérdida cero"],
                  fuente=Fuente(794, "403", 421, "Este beneficio es menor que aquel que obtendría con todos los planes de precios")),
        Escenario("tarifa_optima", "la mejor tarifa en dos partes: 9 de entrada y 9 por unidad", {"plan": 3.0},
                  "Subir el precio por unidad sobre el costo obliga a bajar la entrada, pero se gana más con lo mucho que compra el demandante 1: el "
                  "beneficio sube a 81.",
                  cadena=["↑p sobre c", "↓ cuota fija", "el que más compra paga más", "↑ beneficio", "reaparece la pérdida"],
                  fuente=Fuente(794, "404", 422, "tanto, la tarifa óptima es T(q) = 9 + 9q.")),
    ],
    verificaciones=[
        Verificacion("las cifras de los ejemplos 13.4 y 13.5", _v_nicholson),
        Verificacion("cada plan es el mejor de los suyos (malla, 150 casos)", _v_optimos),
        Verificacion("regla de la inversa de la elasticidad", _v_elasticidad),
        Verificacion("misma cantidad total y más pérdida al discriminar", _v_cantidad),
    ],
)
