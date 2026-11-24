"""simuladores/micro/modelos/nivel_04/u19_stackelberg.py — líder y seguidor, compromiso y disuasión de entrada (sección IV).

Demanda p = A − Q y costo c por unidad; entrar cuesta f. La empresa 1 se compromete con q1; la 2 la observa y decide si
entra y cuánto produce: R2(q1) = (A − c − q1)/2, y entra solo si su beneficio (A − c − q1)²/4 supera f.
  cantidad límite:  q1^L = A − c − 2√f     acomodar: q1 = (A − c)/2     bloqueada: si (A − c)/2 ≥ q1^L
Inducción hacia atrás: se resuelve primero la segunda empresa. Reúne Stackelberg (f pequeño) y la disuasión (f mayor).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _limite(p):
    return max(0.0, p["A"] - p["c"] - 2 * np.sqrt(p["f"]))


def _entra(p, q1):
    return (max(0.0, p["A"] - p["c"] - q1) / 2) ** 2 > p["f"] + 1e-12


def _beneficio1(p, q1):
    """Beneficio de operación de la líder sabiendo lo que hará la segunda (sin su propio costo fijo, ya hundido)."""
    q2 = max(0.0, p["A"] - p["c"] - q1) / 2 if _entra(p, q1) else 0.0
    return (p["A"] - q1 - q2 - p["c"]) * q1, q2


def _solucion(p):
    """(q1, q2, conducta): 0 acomoda, 1 disuade, 2 entrada bloqueada."""
    m = p["A"] - p["c"]
    if m / 2 >= _limite(p):
        return m / 2, 0.0, 2
    if _limite(p) * (m - _limite(p)) > m ** 2 / 8:
        return _limite(p), 0.0, 1
    return m / 2, m / 4, 0


def _resultados(p):
    q1, q2, conducta = _solucion(p)
    m = p["A"] - p["c"]
    return {"cantidad de la líder": q1, "cantidad de la seguidora": q2, "precio": p["A"] - q1 - q2,
            "beneficio de la líder": (m - q1 - q2) * q1, "beneficio neto de la seguidora": ((m - q1 - q2) * q2 - p["f"]) if q2 > 0 else 0.0,
            "cantidad límite": _limite(p), "beneficio de acomodar": m ** 2 / 8,
            "conducta (0 acomoda, 1 disuade, 2 bloqueada)": float(conducta)}


def _isobeneficio(p, nivel):
    """q2 que da a la líder ese beneficio con cada q1: q2 = (A − c) − q1 − π/q1, en el tramo con q2 ≥ 0."""
    m = p["A"] - p["c"]
    raiz = np.sqrt(max(m ** 2 - 4 * nivel, 0.0))
    x = np.linspace((m - raiz) / 2, (m + raiz) / 2, 200)
    return x, np.clip(m - x - nivel / x, 0, None)


def _curvas(p):
    """Figura 13.6 de Church y Ware: R1, R2, S, la cantidad límite B y los isobeneficios de acomodar y de disuadir."""
    m = p["A"] - p["c"]
    q1, q2, _k = _solucion(p)
    L = _limite(p)
    y = np.linspace(0, m, 2)
    x = np.linspace(0, m, 2)
    lineas = {"$R_1(q_2)$": ((m - y) / 2, y, config.GRIS), "$R_2(q_1)$": (x, (m - x) / 2, config.ROJO),
              "$\\pi_1$ de acomodar (S)": (*_isobeneficio(p, m ** 2 / 8), config.AZUL2)}
    disuadir = L * (m - L)
    if 0 < L and disuadir < m ** 2 / 4 - 1e-9:
        lineas["$\\pi_1$ de disuadir"] = (*_isobeneficio(p, disuadir), config.VERDE)
    return {"lineas": lineas, "puntos": [(m / 2, m / 4, "S"), (L, (m - L) / 2, "B: cantidad límite")],
            "equilibrio": (q1, q2),
            "anotacion": f"$q_1^L = {L:.1f}$,  entrar cuesta {p['f']:.1f}\n" + ("la líder acomoda" if q2 > 0 else "la rival no entra")}


def _ecuaciones_calibradas(p):
    m = p["A"] - p["c"]
    q1, q2, _k = _solucion(p)
    L = _limite(p)
    return [f"$R_2(q_1) = \\frac{{{m:.0f} - q_1}}{{2}}$", f"$q_1^L = {m:.0f} - 2\\sqrt{{{p['f']:.1f}}} = {m - 2 * np.sqrt(p['f']):.2f}{'' if L > 0 else ' < 0'}$",
            f"$q_1^* = {q1:.2f}, \\quad q_2^* = {q2:.2f}, \\quad p^* = {p['A'] - q1 - q2:.2f}$",
            f"$\\pi_1^s = {m:.0f}^2/8 = {m ** 2 / 8:.1f}, \\quad \\pi_1^L = {L:.2f} \\cdot {m - L:.2f} = {L * (m - L):.1f}$"]


_P0 = {"A": 28.0, "c": 4.0, "f": 1.0}


def _v_tabla():
    """La tabla 13.2 de Church y Ware: A = 28, c = 4."""
    filas = []
    for f, acomodar, disuadir in ((1, 72, 44), (4, 72, 80), (9, 72, 108)):
        p = dict(_P0, f=float(f))
        filas.append(abs(24 ** 2 / 8 - acomodar) < 1e-9 and abs(_limite(p) * (24 - _limite(p)) - disuadir) < 1e-9)
    conductas = [_solucion(dict(_P0, f=float(f)))[2] for f in (1, 4, 9)]
    return all(filas) and conductas == [0, 1, 1], f"reproduce 72/44, 72/80 y 72/108, y las conductas {conductas}"


def _v_optimo():
    """La cantidad elegida es la mejor entre todas, buscando en una malla que conoce la reacción de la seguidora."""
    peor = 0.0
    for f in (0.5, 2.0, 3.5, 6.0, 20.0, 40.0):
        p = dict(_P0, f=f)
        q1, q2, _k = _solucion(p)
        malla = np.append(np.linspace(0, 24, 12001), _limite(p))
        peor = max(peor, max(_beneficio1(p, v)[0] for v in malla) - (24 - q1 - q2) * q1)
    return peor < 1e-6, f"ninguna otra cantidad da más, para seis costos de entrada (exceso máximo {peor:.1e})"


def _v_umbral():
    """El umbral entre acomodar y disuadir por bisección, frente a la raíz de 2√f(m − 2√f) = m²/8."""
    a, b = 1.0, 9.0
    for _ in range(80):
        c = (a + b) / 2
        a, b = (c, b) if _solucion(dict(_P0, f=c))[2] == 0 else (a, c)
    exacto = (24 * (1 - np.sqrt(0.5)) / 4) ** 2
    return abs(a - exacto) < 1e-6 and 2.9 < a < 3.2, f"umbral f = {a:.3f} (exacto {exacto:.3f}; el texto dice «aproximadamente 3»)"


def _v_isobeneficio():
    """Las curvas dibujadas son isobeneficios: π1 constante a lo largo de cada una, y la de S es tangente a R2."""
    peor = 0.0
    for f in (1.0, 4.0, 9.0):
        p = dict(_P0, f=f)
        for nivel in (72.0, _limite(p) * (24 - _limite(p))):
            x, y = _isobeneficio(p, nivel)
            dentro = y > 1e-9
            peor = max(peor, float(np.max(np.abs((24 - x - y) * x - nivel)[dentro])))
    x, y = _isobeneficio(_P0, 72.0)
    return peor < 1e-9 and np.max(y - (24 - x) / 2) < 1e-9, f"π1 constante (error {peor:.1e}) y la de S no cruza R2: es tangente"


def _v_ventaja():
    r, m = _resultados(dict(_P0, f=0.25)), 24.0
    ok = r["beneficio de la líder"] > m ** 2 / 9 > r["beneficio neto de la seguidora"] + 0.25
    return ok, f"líder {r['beneficio de la líder']:.0f} > Cournot {m ** 2 / 9:.0f} > seguidora {m ** 2 / 16:.0f} (antes del costo de entrar)"


MODELO = Modelo(
    id="u19", nivel=4, nombre="Stackelberg y la disuasión de la entrada",
    xlabel="Cantidad con que se compromete la líder ($q_1$)", ylabel="Cantidad de la seguidora ($q_2$)",
    parametros=[
        Parametro("f", _P0["f"], 0.25, 40, 0.25, "Costo de entrar f", grupo="entrada", unidad="S/", definicion="costo fijo que paga la seguidora solo si entra"),
        Parametro("A", _P0["A"], 20, 50, 1, "Tamaño del mercado A", grupo="demanda", unidad="S/", definicion="precio al que la cantidad demandada es cero"),
        Parametro("c", _P0["c"], 0, 10, 1, "Costo marginal c", grupo="costos", unidad="S/", definicion="costo de una unidad más, igual para las dos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuándo conviene a la empresa instalada dejar entrar a la rival y cuándo producir de más para que no entre?",
        contexto="Stackelberg (1934) dio a una empresa la ventaja de decidir primero. La teoría de la entrada usa el mismo orden: "
                 "quien se compromete antes puede hacer que entrar no rinda.",
        autores="Stackelberg (1934); Bain (1956), Sylos-Labini (1962) y Modigliani (1958) sobre el precio límite; Dixit (1980) sobre la amenaza creíble.",
        supuestos=["La cantidad de la líder es un compromiso: no puede cambiarla después de la entrada.", "Demanda lineal, costos iguales, producto homogéneo.",
                   "La seguidora observa q1 y conoce la demanda y los costos.", "El costo fijo de la líder ya está hundido: se compara el beneficio de operación."],
        variables=[("q_1, q_2, p", "cantidades y precio — endógenas"), ("A, c, f", "demanda, costo y costo de entrar — exógenas")],
        ecuaciones=[Ecuacion("R_2(q_1) = \\frac{A - c - q_1}{2}", "reacción de la seguidora",
                             "lo que produciría si entra: menos cuanto más produce la líder",
                             Fuente(1772, "471", 504, "Setting firm 2’s marginal revenue equal to its marginal cost"), "(13.7)", relacion="algebra",
                             pasos="de (13.7) con b = 1"),
                    Ecuacion("\\pi_2 = \\frac{(A - c - q_1)^2}{4} - f", "beneficio de entrar", "si es negativo, no entra",
                             Fuente(1772, "476", 509, "we will derive an expression that shows the maximum profits"), "s. n.", relacion="algebra",
                             pasos="de π₂*(q₁) = (A − b·q₁ − c)²/4b − f, la línea que sigue a (13.18), con b = 1"),
                    Ecuacion("q_1^L = A - c - 2\\sqrt{f}", "cantidad límite",
                             "la menor cantidad de la líder que hace cero el beneficio de entrar",
                             Fuente(1772, "476", 509, "To find the limit output we set"), "(13.19)", relacion="algebra",
                             pasos="de (13.19), (A − c − √(4bf))/b, con b = 1: √(4f) = 2√f"),
                    Ecuacion("\\pi_1^s = \\frac{(A-c)^2}{8}, \\quad \\pi_1^L = (A - c - 2\\sqrt{f})\\,2\\sqrt{f}", "acomodar o disuadir",
                             "lo que gana la líder en cada caso",
                             Fuente(1772, "477", 510, "The best it can do if it accommodates is to produce the Stackelberg leader output"), "s. n.", relacion="algebra",
                             pasos="de π₁ˢ = (A − c)²/8b y π^l = (A − c − √(4f))·√(4f), las dos sin número: b = 1 en la primera y √(4f) = 2√f en la segunda")],
        derivacion=["\\max_{q_2}\\;(A - q_1 - q_2 - c)\\,q_2 \\;\\Rightarrow\\; R_2(q_1) = \\frac{A-c-q_1}{2}",
                    "\\pi_2(R_2) = \\frac{(A-c-q_1)^2}{4} = f \\;\\Rightarrow\\; q_1^L = A - c - 2\\sqrt{f}",
                    "\\max_{q_1}\\;\\frac{(A-c-q_1)\\,q_1}{2} \\;\\Rightarrow\\; q_1^s = \\frac{A-c}{2}, \\quad \\pi_1^s = \\frac{(A-c)^2}{8}",
                    "\\pi_1^L > \\pi_1^s \\;\\Leftrightarrow\\; 2\\sqrt{f}\\,(A-c-2\\sqrt{f}) > \\frac{(A-c)^2}{8}"],
        intuicion="Se razona desde el final: la líder sabe qué hará la otra con cada cantidad. Producir más le quita mercado a la "
                  "entrante; si entrar cuesta bastante, basta producir algo más que el monopolio para que no rinda, y eso vale más que compartir.",
        equilibrio="Perfecto en subjuegos: la reacción de la seguidora es óptima para cualquier q1, no solo para el que se elige. Disuade si el isobeneficio de la cantidad límite queda por debajo del de S.",
        limitaciones=["La amenaza es creíble solo porque la cantidad es un compromiso (capacidad instalada); sin él, la líder querría recortar después.",
                      "Una sola entrante potencial y sin incertidumbre.", "Calibración de ejemplo (la de Church y Ware)."],
        evolucion="Sin costo de entrar y moviendo a la vez es Cournot (u17). La credibilidad de las amenazas se repite en la colusión (u20).",
        fuentes=[Fuente(1772, "477", 510, "Firm 1’s optimal choice depends on the relative profitability of accommodation vs. de-", "acomodar frente a disuadir, con demanda lineal"),
                 Fuente(1772, "478", 511, "Table 13.2 Profitability of Accommodation and Deterrence", "el ejemplo numérico que reproduce la verificación"),
                 Fuente(1772, "470", 503, "Find the SPNE to the Stackelberg game", "el juego de Stackelberg lineal")],
        graficos=[FuenteGrafica("reproduce", Fuente(1772, "477", 510, "Figure 13.6 Accommodation vs. Deterrence",
                                                    "R1, R2, S, la cantidad límite y los isobeneficios de la líder"),
                                "Figure 13.6", "q1 en el horizontal y q2 en el vertical",
                                "las dos mejores respuestas, S, el punto B de la cantidad límite sobre R2 y los isobeneficios de la líder por S y "
                                "por la cantidad límite; se dibuja una f a la vez (la figura superpone dos)")],
    ),
    escenarios=[
        Escenario("disuade", "entrar cuesta 4 en vez de 1", {"f": 4.0},
                  "Con f = 4 la cantidad límite baja a 20 y disuadir rinde 80, más que los 72 de compartir: la líder produce más que el monopolio y se queda sola.",
                  cadena=["↑f", "basta menos cantidad para disuadir", "↓q₁ᴸ", "disuadir rinde más que acomodar", "la rival no entra"],
                  fuente=Fuente(1772, "478", 511, "while for values of f greater than 3, deterrence is more profitable")),
        Escenario("bloqueada", "entrar cuesta 40: la entrada está bloqueada", {"f": 40.0},
                  "La cantidad de monopolio ya hace inviable la entrada: no hace falta producir de más y el precio sube al de monopolio.",
                  cadena=["↑↑f", "q₁ᴸ por debajo del monopolio", "la líder no necesita disuadir", "q₁ de monopolio", "↑p"],
                  fuente=Fuente(1772, "473", 506, "then firm 1 can produce the monopoly output and still")),
        Escenario("costo_9", "entrar cuesta 9", {"f": 9.0},
                  "Es la tercera fila de la tabla 13.2: disuadir rinde 108 frente a los 72 de acomodar.",
                  cadena=["↑f", "↓q₁ᴸ, más cerca del monopolio", "↑ beneficio de disuadir", "la rival no entra", "↑p frente a f = 4"],
                  fuente=Fuente(1772, "478", 511, "Table 13.2 Profitability of Accommodation and Deterrence")),
    ],
    verificaciones=[Verificacion("reproduce la tabla 13.2 de Church y Ware", _v_tabla), Verificacion("la cantidad elegida es la mejor (búsqueda en malla)", _v_optimo),
                    Verificacion("umbral entre acomodar y disuadir", _v_umbral), Verificacion("las curvas dibujadas son isobeneficios; la de S, tangente a R2", _v_isobeneficio), Verificacion("ventaja de mover primero frente a Cournot", _v_ventaja)],
)
