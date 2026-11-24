"""simuladores/micro/modelos/nivel_09/u49_votante_mediano.py — votación por mayoría y votante mediano (sección IX).

Pindyck y Rubinfeld, 18.6 (figura 18.15): tres ciudadanos votan el gasto en educación por alumno. La disposición a pagar de cada uno,
ya descontados los impuestos, sube en línea recta de 0 hasta su máximo H_i en el gasto que prefiere, g_i, y baja hasta 0 en 2400:
  D_i(g) = H_i·g/g_i si g ≤ g_i;   H_i·(2400 − g)/(2400 − g_i) si g ≥ g_i;   DA = D1 + D2 + D3
La mayoría elige la mediana de los g_i (Black; Nicholson, 21); el gasto eficiente es el que maximiza DA.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

TOPE = 2400.0                                             # gasto en que se anulan las tres disposiciones en la figura


def _picos(p):
    return np.array([p["g1"], p["g2"], p["g3"]])


def _alturas(p):
    return np.array([p["H1"], p["H2"], p["H3"]])


def _d(p, i, g):
    g, pico, H = np.asarray(g, float), _picos(p)[i], _alturas(p)[i]
    return np.where(g <= pico, H * g / pico, H * (TOPE - g) / (TOPE - pico))


def _da(p, g):
    return sum(_d(p, i, g) for i in range(3))


def _votado(p):
    return float(np.median(_picos(p)))


def _eficiente(p):
    g = np.sort(_picos(p))
    return float(g[int(np.argmax(_da(p, g) - 1e-12 * np.arange(3)))])


def _votos(p, a, b):
    """(votos por a, votos por b) cuando solo se elige entre los dos gastos; quien es indiferente no vota."""
    dif = np.array([float(_d(p, i, a) - _d(p, i, b)) for i in range(3)])
    return int(np.sum(dif > 1e-12)), int(np.sum(dif < -1e-12))


def _resultados(p):
    v, e = _votado(p), _eficiente(p)
    a, b = _votos(p, v, e)
    return {"gasto que gana la votación": v, "gasto eficiente": e, "disposición a pagar de los tres con el gasto votado": float(_da(p, v)),
            "la mayor posible": float(_da(p, e)), "pérdida por votar": float(_da(p, e) - _da(p, v)),
            "votos por el gasto mediano frente al eficiente": float(a), "votos por el eficiente": float(b)}


def _curvas(p):
    g = np.unique(np.r_[np.linspace(0, TOPE, 241), _picos(p)])
    v, e = _votado(p), _eficiente(p)
    nombres = (("$D_1$", config.AZUL2), ("$D_2$", config.VERDE), ("$D_3$", config.ROJO))
    lineas = {n: (g, _d(p, i, g), c) for i, (n, c) in enumerate(nombres)}
    lineas["$D_A$: suma de las tres"] = (g, _da(p, g), config.GRIS)
    que = "la votación acierta con el gasto eficiente" if v == e else "la votación no da el gasto eficiente"
    res = {"lineas": lineas, "equilibrio": (v, float(_da(p, v))), "anotacion": f"gana {v:.0f};  eficiente {e:.0f}\n{que}"}
    if v != e:
        res["puntos"] = [(e, float(_da(p, e)), "eficiente")]
    return res


def _ecuaciones_calibradas(p):
    g, H = _picos(p), _alturas(p)
    return [f"$D_{i + 1}: \\; {H[i]:.2f}\\,\\frac{{g}}{{{g[i]:.0f}}} \\;\\mathrm{{hasta}}\\; {g[i]:.0f}, \\quad {H[i]:.2f}\\,\\frac{{2400 - g}}{{{TOPE - g[i]:.0f}}} \\;\\mathrm{{después}}$" for i in range(3)] + \
           [f"$\\mathrm{{gana}}\\; {_votado(p):.0f} \\;\\mathrm{{(la\\ mediana)}}, \\qquad \\max D_A \\;\\mathrm{{en}}\\; {_eficiente(p):.0f}$"]


_P0 = {"g1": 600.0, "g2": 1200.0, "g3": 1800.0, "H1": 1.0, "H2": 1.0, "H3": 1.0}


def _v_pindyck():
    """Las cifras de la figura 18.15: gana 1 200, que es el eficiente; frente a 600, dos votos contra uno."""
    g = np.linspace(0, TOPE, 24001)
    mejor = g[int(np.argmax(_da(_P0, g)))]
    ok = _votado(_P0) == 1200 and _eficiente(_P0) == 1200 and abs(mejor - 1200) < 1e-9 and _votos(_P0, 1200.0, 600.0) == (2, 1)
    return ok, f"gana 1200; máximo de DA en {mejor:.0f}; 1200 contra 600, 2 votos a 1"


def _v_mediano():
    """El gasto mediano no pierde contra ningún otro de una malla, en 300 casos de picos e intensidades al azar (teorema de Black)."""
    rng, ok = np.random.default_rng(13), True
    for _ in range(300):
        p = {**{f"g{i}": float(rng.uniform(100, 2300)) for i in (1, 2, 3)}, **{f"H{i}": float(rng.uniform(.5, 3)) for i in (1, 2, 3)}}
        v = _votado(p)
        for g in np.linspace(0, TOPE, 97):
            a, b = _votos(p, v, float(g))
            ok = ok and (a >= 2 or abs(g - v) < 1e-9)
    return ok, "la mediana gana siempre por 2 o 3 votos (97 rivales en 300 casos)"


def _v_eficiente():
    """DA se maximiza en uno de los tres picos: contra una malla fina, en 300 casos."""
    rng, peor = np.random.default_rng(14), 0.0
    g = np.linspace(0, TOPE, 4801)
    for _ in range(300):
        p = {**{f"g{i}": float(rng.uniform(100, 2300)) for i in (1, 2, 3)}, **{f"H{i}": float(rng.uniform(.5, 3)) for i in (1, 2, 3)}}
        peor = max(peor, float(np.max(_da(p, g)) - _da(p, _eficiente(p))))
    return peor < 1e-9, f"lo que la malla supera al mejor pico: {peor:.1e}"


def _v_condorcet():
    """La paradoja de la tabla 21.1 de Nicholson: con un votante de dos máximos, A gana a B, B a C y C a A; sin él, gana B."""
    ciclo = ("ABC", "BCA", "CAB")                                          # Santiago, Juan y Francisco
    sin = ("ABC", "BCA", "CBA")                                            # la alternativa de Francisco, con un solo máximo

    def gana(pref, a, b):
        return sum(q.index(a) < q.index(b) for q in pref) >= 2
    return all(gana(ciclo, *x) for x in ("AB", "BC", "CA")) and gana(sin, "B", "A") and gana(sin, "B", "C"), \
        "A > B > C > A con las preferencias de la tabla; con un solo máximo por votante, B gana 2 a 1 a las dos"


MODELO = Modelo(
    id="u49", nivel=9, nombre="Votación por mayoría y votante mediano",
    xlabel="Gasto en educación por alumno ($g$, dólares)", ylabel="Disposición a pagar, sin los impuestos",
    parametros=[
        Parametro("g1", _P0["g1"], 100, 2300, 100, "Gasto que prefiere el ciudadano 1", grupo="preferencias", unidad="$ por alumno", definicion="gasto en que su disposición a pagar es máxima"),
        Parametro("g2", _P0["g2"], 100, 2300, 100, "Gasto que prefiere el ciudadano 2", grupo="preferencias", unidad="$ por alumno", definicion="gasto en que su disposición a pagar es máxima"),
        Parametro("g3", _P0["g3"], 100, 2300, 100, "Gasto que prefiere el ciudadano 3", grupo="preferencias", unidad="$ por alumno", definicion="gasto en que su disposición a pagar es máxima"),
        Parametro("H1", _P0["H1"], 0.5, 3, 0.25, "Intensidad del ciudadano 1", grupo="intensidad", unidad="veces la de la figura", definicion="altura de su disposición a pagar en el gasto que prefiere"),
        Parametro("H2", _P0["H2"], 0.5, 3, 0.25, "Intensidad del ciudadano 2", grupo="intensidad", unidad="veces la de la figura", definicion="altura de su disposición a pagar en el gasto que prefiere"),
        Parametro("H3", _P0["H3"], 0.5, 3, 0.25, "Intensidad del ciudadano 3", grupo="intensidad", unidad="veces la de la figura", definicion="altura de su disposición a pagar en el gasto que prefiere"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando se decide por mayoría cuánto gastar, ¿qué gasto gana y es el que más vale para el conjunto?",
        contexto="Condorcet advirtió en el siglo XVIII que una votación puede girar en círculo. Black (1948) mostró que no pasa si cada votante tiene un solo gasto preferido y le gusta menos "
                 "cuanto más se aleja: entonces gana el que prefiere el votante del medio.",
        autores="Condorcet (1785); Black (1948); exposición de Pindyck y Rubinfeld y de Nicholson.",
        supuestos=["Se vota un solo asunto que se mide en una línea: el gasto por alumno.", "Cada ciudadano tiene un solo máximo y prefiere lo más cercano a él.",
                   "Todos votan según su preferencia, entre dos alternativas cada vez.", "La disposición a pagar ya descuenta los impuestos."],
        variables=[("gasto votado", "el que gana a cualquier otro — endógeno"), ("gasto eficiente", "el que maximiza D_A — endógeno"), ("g_i, H_i", "gasto preferido e intensidad de cada uno — exógenos")],
        ecuaciones=[Ecuacion("D_i(g) = H_i\\,\\frac{g}{g_i} \\;(g \\leq g_i), \\quad H_i\\,\\frac{2400 - g}{2400 - g_i} \\;(g \\geq g_i)", "disposición a pagar",
                             "sube hasta el gasto preferido y baja después",
                             Fuente(727, "789", 825, "representan su disposición a pagar y la"), "s. n.", relacion="algebra",
                             pasos="son las rectas que dibuja la figura 18.15: de 0 al máximo en g_i y de ahí a 0 en 2 400; H_i es la altura del máximo, igual para los tres en la figura"),
                    Ecuacion("D_A = D_1 + D_2 + D_3", "disposición agregada", "lo que vale ese gasto para los tres, descontados los impuestos",
                             Fuente(727, "789", 825, "es igual a la suma vertical de las curvas"), "s. n.", relacion="literal"),
                    Ecuacion("g^{v} = \\mathrm{mediana}(g_1, g_2, g_3)", "gasto que gana la votación", "el del votante con la preferencia intermedia",
                             Fuente(727, "789", 825, "el nivel de gasto que prefiere el votante mediano siempre vence a cual"), "s. n.", relacion="algebra",
                             pasos="es la afirmación de la obra escrita con símbolos"),
                    Ecuacion("g^{e} = \\arg\\max_g D_A(g)", "gasto eficiente", "el que más vale para el conjunto",
                             Fuente(727, "789", 825, "gada a pagar se maximiza cuando se gastan 1.200 dólares por alumno"), "s. n.", relacion="algebra",
                             pasos="es la afirmación de la obra escrita con símbolos")],
        derivacion=["g > g^v: \\; \\mathrm{el\\ votante\\ mediano\\ y\\ el\\ que\\ prefiere\\ menos\\ votan\\ por\\ } g^v",
                    "g < g^v: \\; \\mathrm{el\\ votante\\ mediano\\ y\\ el\\ que\\ prefiere\\ más\\ votan\\ por\\ } g^v",
                    "\\Rightarrow\\; g^v \\mathrm{\\ gana\\ por\\ dos\\ votos\\ a\\ uno,\\ sea\\ cual\\ sea\\ } H_i",
                    "g^e \\mathrm{\\ depende\\ de\\ } H_i: \\; D_A(g) = \\sum_i D_i(g)"],
        intuicion="En una votación entre dos gastos, quien está en el medio siempre tiene de su lado a los que quedan más allá de él. Pero el voto no dice cuánto importa: pesa igual quien apenas "
                  "lo nota que quien se juega mucho, y por eso la mayoría puede equivocarse.",
        equilibrio="El gasto del votante mediano gana a todos los demás. El eficiente es el máximo de la suma de las tres disposiciones: coincide en la figura de la obra, pero no "
                   "tiene por qué.",
        limitaciones=["Tres votantes y un solo asunto; con varios asuntos a la vez puede no haber ganador.",
                      "Si alguien tiene dos máximos, la votación puede girar en círculo.",
                      "Nadie vota de forma estratégica ni se abstiene.",
                      "Los picos son los de la figura; su eje vertical no tiene cifras, así que la altura 1 es una calibración ilustrativa: solo importa la comparación entre alturas."],
        evolucion="La cantidad eficiente de un bien público es la condición de Samuelson (u33). Otra manera de elegir entre repartos es una función de bienestar social (u31).",
        fuentes=[Fuente(727, "789", 825, "Determinación del nivel de gasto en educación", "el ejemplo y la figura"),
                 Fuente(794, "618", 636, "ferencias del votante mediano dictan cuáles políticas son elegidas", "el teorema de Black y la paradoja de las votaciones"),
                 Fuente(727, "790", 826, "media de las preferencias de los tres ciudadanos", "cuándo la votación no es eficiente")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "789", 825, "Determinación del nivel de gasto en educación", "las tres curvas y su suma"),
                                "FIGURA 18.15", "gasto en educación por alumno en el horizontal y disposición a pagar en el vertical",
                                "las disposiciones D₁, D₂ y D₃, con sus máximos en 600, 1 200 y 1 800, y la agregada D_A")],
    ),
    escenarios=[
        Escenario("mas_intensidad", "al ciudadano 1 le importa el triple", {"H1": 3.0},
                  "El gasto eficiente baja a 600, porque el voto del ciudadano 1 debería pesar más, pero la votación sigue dando 1200: cuenta cabezas, no intensidades.",
                  cadena=["↑H₁", "D_A sube cerca de 600", "↓ gasto eficiente", "la mediana no cambia", "la mayoría gasta demasiado"],
                  fuente=Fuente(727, "790", 826, "ciudadano en función de la intensidad de sus preferencias")),
        Escenario("se_muda_el_mediano", "el ciudadano 2 pasa a preferir 900", {"g2": 900.0},
                  "Al cambiar la preferencia del votante intermedio cambia el resultado: gana 900. Lo que prefieran los extremos no importa mientras sigan siendo extremos.",
                  cadena=["↓g₂", "sigue siendo el intermedio", "gana 900", "los otros dos votos se compensan"],
                  fuente=Fuente(794, "618", 636, "dará lugar a la selección del proyecto preferido por el votante mediano")),
        Escenario("extremo_mas_lejos", "el ciudadano 3 pasa a preferir 2300", {"g3": 2300.0},
                  "El ciudadano 3 quiere mucho más gasto, pero el resultado es el mismo: ya estaba por encima de la mediana.",
                  cadena=["↑g₃", "la mediana no cambia", "gana 1200", "cambia D_A, no la votación"],
                  fuente=Fuente(727, "789", 825, "diano, que es el ciudadano que tiene la preferencia mediana o intermedia")),
    ],
    verificaciones=[
        Verificacion("las cifras de la figura 18.15", _v_pindyck),
        Verificacion("el votante mediano gana a cualquiera (300 casos)", _v_mediano),
        Verificacion("el gasto eficiente está en un pico (300 casos)", _v_eficiente),
        Verificacion("la paradoja de las votaciones de Nicholson", _v_condorcet),
    ],
)
