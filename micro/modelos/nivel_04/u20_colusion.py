"""simuladores/micro/modelos/nivel_04/u20_colusion.py — colusión y juego repetido (sección IV).

J empresas de Cournot (p = a − Q, costo c) se reparten el monopolio y castigan cualquier desviación volviendo a Cournot
para siempre (gatillo). La colusión se sostiene si el descuento δ llega al crítico:
  δ* = (π_desvío − π_colusión) / (π_desvío − π_Cournot)
Con J = 2, δ* = 9/17. `T` es la duración del castigo (con castigo corto hace falta más paciencia) y `s` la probabilidad
de que el mercado siga un periodo más (el descuento efectivo es δ·s). Reúne dilema del prisionero repetido, castigo,
carteles y colusión.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_LARGO = 60          # periodos que se dibujan y tope del castigo (a partir de ahí, «para siempre»)


def _pagos(p):
    """(colusión, desvío, Cournot) por periodo y empresa."""
    m, J = p["a"] - p["c"], int(round(p["J"]))
    q = m / (2 * J)                              # cuota del monopolio
    resto = (J - 1) * q
    desvio = ((m - resto) / 2) ** 2              # mejor respuesta al resto
    return m ** 2 / (4 * J), desvio, (m / (J + 1)) ** 2


def _ganancia_neta(p, d):
    """Valor presente de seguir menos el de desviarse una vez, con castigo de T periodos (T ≥ 60: para siempre)."""
    pc, pd, pn = _pagos(p)
    T = int(round(p["T"]))
    peso = d / (1 - d) if T >= _LARGO else d * (1 - d ** T) / (1 - d)
    return -(pd - pc) + peso * (pc - pn)


def _critico(p):
    """δ crítico por bisección (1 si ninguno menor que 1 sostiene la colusión con ese castigo)."""
    a, b = 1e-9, 1 - 1e-9
    if _ganancia_neta(p, b) < 0:
        return 1.0
    for _ in range(80):
        c = (a + b) / 2
        a, b = (a, c) if _ganancia_neta(p, c) >= 0 else (c, b)
    return b


def _resultados(p):
    pc, pd, pn = _pagos(p)
    d, crit = p["d"] * p["s"], _critico(p)
    cum = d >= crit - 1e-12
    return {"beneficio por periodo si coluden": pc, "beneficio del periodo en que se desvía": pd, "beneficio de Cournot": pn,
            "descuento efectivo δ·s": d, "descuento crítico": crit, "ganancia de seguir frente a desviarse": _ganancia_neta(p, d),
            "¿se sostiene la colusión? (1 = sí)": float(cum), "precio del mercado": p["c"] + (p["a"] - p["c"]) / 2 if cum
            else p["c"] + (p["a"] - p["c"]) / (int(round(p["J"])) + 1)}


def _puntos(p):
    """(m, J, M, D, C) de la figura 8.8: colusión, desvío de la empresa 1 y Cournot, por empresa."""
    m, J = p["a"] - p["c"], int(round(p["J"]))
    q = m / (2 * J)
    return m, J, (q, q), ((m - (J - 1) * q) / 2, q), (m / (J + 1), m / (J + 1))


def _curvas(p):
    """Figura 8.8 de Church y Ware: R1, R2, el reparto del monopolio, la diagonal y los puntos M, D y C."""
    m, J, M, D, C = _puntos(p)
    y = np.linspace(0, m / max(1, J - 1), 2)
    x = np.linspace(0, m / 2, 2)
    largo = np.linspace(0, m, 2)
    d = np.linspace(0, 1.4 * C[0], 2)
    e, crit = p["d"] * p["s"], _critico(p)
    return {"lineas": {"$R_1$": ((m - (J - 1) * y) / 2, y, config.AZUL2), "$R_2$": (largo, (m - largo) / J, config.ROJO),
                       "reparto del monopolio": (x, (m / 2 - x) / (J - 1), config.VERDE), "cantidades iguales": (d, d, config.GRIS)},
            "puntos": [(*M, "M: colusión"), (*D, "D: desvío"), (*C, "C: Cournot")],
            "anotacion": f"$\\delta^* = {crit:.3f}$,  $\\delta s = {e:.3f}$\n" + ("se queda en M" if e >= crit - 1e-12 else "termina en C")}


def _ecuaciones_calibradas(p):
    pc, pd, pn = _pagos(p)
    m, J = p["a"] - p["c"], int(round(p["J"]))
    return [f"$\\pi^c = \\frac{{{m:.0f}^2}}{{4 \\cdot {J}}} = {pc:.1f}, \\quad \\pi^d = \\frac{{{m:.0f}^2 \\cdot {J + 1}^2}}{{16 \\cdot {J}^2}} = {pd:.1f}, "
            f"\\quad \\pi^N = \\frac{{{m:.0f}^2}}{{{J + 1}^2}} = {pn:.1f}$",
            f"$\\delta^* = \\frac{{{pd:.1f} - {pc:.1f}}}{{{pd:.1f} - {pn:.1f}}} = {(pd - pc) / (pd - pn):.3f} \\;\\;$ (castigo sin fin)",
            f"$\\delta\\,s = {p['d']:.2f} \\times {p['s']:.2f} = {p['d'] * p['s']:.3f}$"]


_P0 = {"J": 2.0, "d": 0.7, "s": 1.0, "T": 60.0, "a": 100.0, "c": 10.0}


def _v_gibbons():
    crit = _critico(_P0)
    return abs(crit - 9 / 17) < 1e-9, f"duopolio: δ* = {crit:.6f} = 9/17"


def _v_formula():
    peor = 0.0
    for J in (2, 3, 5, 10):
        p = dict(_P0, J=float(J))
        pc, pd, pn = _pagos(p)
        peor = max(peor, abs(_critico(p) - (pd - pc) / (pd - pn)))
    return peor < 1e-8, f"bisección del valor presente = (π_d−π_c)/(π_d−π_N) para J = 2, 3, 5, 10 (error {peor:.1e})"


def _v_mas_empresas():
    c = [_critico(dict(_P0, J=float(J))) for J in (2, 3, 5, 8, 12)]
    return all(x < y for x, y in zip(c, c[1:])), "δ* crece con J: " + " < ".join(f"{x:.3f}" for x in c)


def _v_figura():
    """Los puntos dibujados cumplen lo que la figura dice: C está en R1 y R2, M reparte el monopolio y D = R1(M)."""
    peor = 0.0
    for J in (2, 3, 6):
        m, J, M, D, C = _puntos(dict(_P0, J=float(J)))
        peor = max(peor, abs(C[0] - (m - (J - 1) * C[1]) / 2), abs(C[1] - (m - C[0]) / J), abs(J * M[0] - m / 2),
                   abs(D[0] - (m - (J - 1) * M[1]) / 2))
        peor = max(peor, abs((m - D[0] - (J - 1) * D[1]) * D[0] - _pagos(dict(_P0, J=float(J)))[1]))
    return peor < 1e-9, f"C = cruce de R1 y R2, J·M = cantidad de monopolio, D = R1(M) y su beneficio (error {peor:.1e})"


def _v_simulacion():
    """El valor presente por la fórmula coincide con sumar 4 000 periodos de la historia con y sin desvío."""
    p = dict(_P0, T=6.0)
    pc, pd, pn = _pagos(p)
    d = 0.7
    t = np.arange(4000)
    peso = d ** t
    seguir = float(np.sum(peso * pc))
    historia = np.where(t == 0, pd, np.where(t <= 6, pn, pc))
    dif = seguir - float(np.sum(peso * historia))
    return abs(dif - _ganancia_neta(p, d)) < 1e-8, f"historia simulada: {dif:.4f}; fórmula: {_ganancia_neta(p, d):.4f}"


MODELO = Modelo(
    id="u20", nivel=4, nombre="Colusión: cuándo un cartel se sostiene solo",
    xlabel="Cantidad de la empresa 1 ($q_1$)", ylabel="Cantidad de cada rival ($q_2$)",
    parametros=[
        Parametro("d", _P0["d"], 0.05, 0.95, 0.05, "Paciencia: factor de descuento δ", grupo="tiempo", definicion="cuánto vale hoy un sol del periodo siguiente"),
        Parametro("s", _P0["s"], 0.5, 1.0, 0.05, "Probabilidad de que el mercado siga s", grupo="tiempo", definicion="probabilidad de que haya otro periodo (1 − p en Church y Ware, 10.2); multiplica a δ"),
        Parametro("T", _P0["T"], 1, 60, 1, "Periodos de castigo T", grupo="castigo", unidad="periodos", definicion="cuánto dura la vuelta a Cournot tras una desviación; 60 equivale a para siempre"),
        Parametro("J", _P0["J"], 2, 15, 1, "Número de empresas J", grupo="mercado", unidad="empresas", definicion="miembros del acuerdo"),
        Parametro("a", _P0["a"], 60, 150, 5, "Disposición máxima a pagar a", grupo="mercado", unidad="S/", definicion="ordenada de la demanda inversa"),
        Parametro("c", _P0["c"], 0, 40, 1, "Costo marginal c", grupo="mercado", unidad="S/", definicion="costo de una unidad más"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si a cada miembro del cartel le conviene hacer trampa hoy, ¿qué puede hacer que nadie la haga?",
        contexto="En un juego de una sola vez, coludir no es equilibrio: es el dilema del prisionero. Friedman (1971) mostró que, si el juego "
                 "se repite sin fin, la amenaza de volver a competir para siempre sostiene la cooperación.",
        autores="Friedman (1971); la versión de duopolio es la de Gibbons (1992).",
        supuestos=["Empresas iguales; demanda lineal y conocida.", "Toda desviación se ve y se castiga desde el periodo siguiente.",
                   "El castigo es volver a Cournot por T periodos, y después se coopera otra vez.", "El reparto colusivo es el monopolio dividido en partes iguales."],
        variables=[("δ*, π", "descuento crítico y beneficios — endógenas"), ("δ, s, T, J, a, c", "paciencia, continuidad, castigo y mercado — exógenas")],
        ecuaciones=[Ecuacion("\\pi^c = \\frac{(a-c)^2}{4J}", "beneficio de coludir",
                             "la parte de cada una en el monopolio: la cantidad de monopolio dividida entre J",
                             Fuente(1772, "343", 376, "the collusive profits of each firm equal a 1/N share of monopoly profits"), "s. n.", relacion="algebra",
                             pasos="«a 1/N share of monopoly profits», con π^m = (A − c)²/4b, la (2.16) de la p. 35: con b = 1 y J empresas, (a − c)²/4J (con J = 2, (a − c)²/8)",
                             notacion="N → J; A → a"),
                    Ecuacion("\\pi^d = \\frac{(a-c)^2\\,(J+1)^2}{16\\,J^2}", "beneficio de desviarse",
                             "la mejor respuesta a que las demás cumplan",
                             Fuente(1772, "331", 364, "The optimal deviation for firm i is"), "s. n.", relacion="algebra",
                             pasos="de «q_i^r = R_i(q_j*)» con R de (8.20) y b = 1: las otras J−1 producen (a−c)/2J cada una; q^r = (a−c)(J+1)/4J y el beneficio es (q^r)², porque p − c = q^r en la mejor respuesta (con J = 2, 9(a−c)²/64)",
                             notacion="π^r → π^d"),
                    Ecuacion("\\pi^N = \\frac{(a-c)^2}{(J+1)^2}", "beneficio de Cournot", "lo que queda tras el castigo",
                             Fuente(1772, "244", 277, "and the profits of each firm are"), "(8.26)", relacion="literal",
                             notacion="N → J; A → a; b = 1"),
                    Ecuacion("\\delta^* = \\frac{\\pi^d - \\pi^c}{\\pi^d - \\pi^N}", "descuento crítico",
                             "la ganancia de hoy frente a la pérdida de mañana, con castigo sin fin",
                             Fuente(1772, "333", 366, "Firm i will not find it profitable to deviate if"), "(10.7)", relacion="literal",
                             notacion="π^r → π^d; π* → π^c; π^c → π^N")],
        derivacion=["V_{seguir} = \\frac{\\pi^c}{1-\\delta}", "V_{desviarse} = \\pi^d + \\frac{\\delta\\,\\pi^N}{1-\\delta}",
                    "V_{seguir} \\geq V_{desviarse} \\;\\Leftrightarrow\\; \\delta \\geq \\frac{\\pi^d - \\pi^c}{\\pi^d - \\pi^N}",
                    "J = 2: \\quad \\delta^* = \\frac{9/64 - 1/8}{9/64 - 1/9} = \\frac{9}{17}"],
        intuicion="Hacer trampa da un premio hoy y una pérdida todos los periodos siguientes. Con paciencia, la pérdida pesa más. Con muchas empresas, "
                  "la parte de cada una es tan pequeña que el premio de la trampa crece frente a lo que se arriesga.",
        equilibrio="Las estrategias de gatillo son equilibrio perfecto en subjuegos si δ·s ≥ δ*: tras una desviación, jugar Cournot es a su vez equilibrio.",
        limitaciones=["Con desviaciones que no se observan bien, el cartel sufre guerras de precios en equilibrio (no está aquí).",
                      "Hay muchos equilibrios: este es solo el de monopolio repartido.", "No modela la política de competencia."],
        evolucion="El juego de una etapa es u17 (Cournot) y, con precios, u18 (Bertrand).",
        fuentes=[Fuente(500, "102", 58, "Friedman (1971) was the first to show that cooperation could be", "la colusión por gatillo entre duopolistas de Cournot"),
                 Fuente(1772, "333", 366, "Firm i will not find it profitable to deviate if", "la condición de sostenibilidad y el descuento crítico")],
        graficos=[FuenteGrafica("reproduce", Fuente(1772, "245", 278, "All possible divisions of the monopoly output between the two duopolists is shown by the",
                                                    "el reparto del monopolio, M, D y C"),
                                "Figure 8.8", "q1 en el horizontal y q2 en el vertical",
                                "R1, R2, el segmento que reparte el monopolio, la diagonal y los puntos M (colusión), D (desvío) y C (Cournot); con J > 2, "
                                "el eje vertical es la cantidad de cada rival y R2 la respuesta conjunta simétrica")],
    ),
    escenarios=[
        Escenario("impacientes", "las empresas descuentan mucho el futuro (δ = 0,4)", {"d": 0.4},
                  "δ queda por debajo de 9/17: el premio de hoy gana a la amenaza y el precio cae al de Cournot.",
                  cadena=["↓δ", "la pérdida futura pesa menos", "desviarse rinde", "el acuerdo se rompe", "↓ precio"],
                  fuente=Fuente(1772, "333", 366, "trigger strategies will not sustain collusion")),
        Escenario("muchas", "el cartel crece a diez empresas", {"J": 10.0},
                  "La cuota de cada una baja y la tentación sube: el descuento crítico pasa de 0,53 a 0,75 y el mismo δ ya no alcanza.",
                  cadena=["↑J", "menor cuota colusiva", "mayor premio relativo de la trampa", "↑δ*", "la colusión no se sostiene"],
                  fuente=Fuente(1772, "343", 376, "The greater the number of competitors, the greater the incentive to cheat")),
        Escenario("castigo_corto", "el castigo dura un solo periodo", {"T": 1.0},
                  "Un castigo de un periodo no compensa el premio ni con mucha paciencia: hace falta que la amenaza dure.",
                  cadena=["↓T", "la trampa cuesta menos", "↑δ*", "desviarse rinde", "el acuerdo se rompe"],
                  fuente=Fuente(1772, "334", 367, "punishment is limited, then the threat of punishment will not deter cheating")),
        Escenario("mercado_incierto", "el mercado puede desaparecer (s = 0,6)", {"s": 0.6},
                  "El descuento efectivo es δ·s = 0,42: si quizá no hay mañana, la amenaza de mañana pierde fuerza.",
                  cadena=["↓s", "↓ descuento efectivo", "el castigo vale menos hoy", "desviarse rinde", "el acuerdo se rompe"],
                  fuente=Fuente(1772, "331", 364, "the probability that the game will end")),
    ],
    verificaciones=[Verificacion("duopolio de Cournot: δ* = 9/17", _v_gibbons), Verificacion("δ* = (π_d−π_c)/(π_d−π_N)", _v_formula),
                    Verificacion("más empresas exigen más paciencia", _v_mas_empresas), Verificacion("valor presente = historia simulada", _v_simulacion),
                    Verificacion("M, D y C son los de la figura 8.8", _v_figura)],
)
