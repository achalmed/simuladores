"""simuladores/micro/modelos/nivel_05/u22_negociacion.py — repartir un premio: solución de Nash y ofertas alternadas (sección V).

Bowles, capítulo 5, y Osborne y Rubinstein, capítulos 7 y 15. Bajo y Alto se dividen un premio de 1 (v + V = 1); sin acuerdo
reciben z y Z; α es el poder de negociación de Bajo en Nash; δl y δu, los factores de descuento de Bajo y Alto:
  Nash generalizada   max (v − z)^α (V − Z)^(1−α)  ⇒  v = z + α(1 − z − Z)
  ofertas alternadas  v = z + β(1 − z − Z),  β = (1 − δu)/(1 − δl·δu)   (Bajo hace la primera oferta)
  límite (sin tiempo entre ofertas, z = Z)  β° = ρu/(ρu + ρl),  con δ = 1/(1 + ρ)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _beta(p):
    return (1 - p["du"]) / (1 - p["dl"] * p["du"])


def _beta_alto(p):
    """Parte del excedente que se lleva Alto cuando es él quien hace la primera oferta."""
    return (1 - p["dl"]) / (1 - p["dl"] * p["du"])


def _excedente(p):
    return 1 - p["z"] - p["Z"]


def _nash(p):
    return p["z"] + p["alfa"] * _excedente(p)


def _bajo_primero(p):
    return p["z"] + _beta(p) * _excedente(p)


def _alto_primero(p):
    return 1 - p["Z"] - _beta_alto(p) * _excedente(p)


def _limite(p):
    rl, ru = 1 / p["dl"] - 1, 1 / p["du"] - 1
    return ru / (ru + rl)


def _resultados(p):
    return {"excedente conjunto": _excedente(p), "Nash: utilidad de Bajo": _nash(p), "Nash: utilidad de Alto": 1 - _nash(p),
            "ofertas alternadas: Bajo si ofrece primero": _bajo_primero(p), "ofertas alternadas: Bajo si Alto ofrece primero": _alto_primero(p),
            "parte del excedente de Bajo, β": _beta(p), "β° si las ofertas se suceden sin demora": _limite(p),
            "ventaja de ofrecer primero": _bajo_primero(p) - _alto_primero(p)}


def _curvas(p):
    z, Z, a, s = p["z"], p["Z"], p["alfa"], _excedente(p)
    vn = _nash(p)
    k = (a * s) ** a * ((1 - a) * s) ** (1 - a)
    v = np.linspace(z + 0.004, 1, 500)
    V = Z + (k / (v - z) ** a) ** (1 / (1 - a))
    V[V > 1.0] = np.nan
    f = np.linspace(0, 1, 2)
    return {"lineas": {"frontera de negociación": (f, 1 - f, config.AZUL2),
                       "producto de Nash en su máximo": (v, V, config.ROJO),
                       "posición de retirada (z, Z)": (np.array([z, z, 1 - Z]), np.array([1 - z, Z, Z]), config.GRIS)},
            "equilibrio": (vn, 1 - vn),
            "puntos": [(_bajo_primero(p), 1 - _bajo_primero(p), "x*"), (_alto_primero(p), 1 - _alto_primero(p), "y*")],
            "anotacion": f"Nash: Bajo {vn:.3f}\nalternadas: x* = {_bajo_primero(p):.3f}, y* = {_alto_primero(p):.3f}"}


def _ecuaciones_calibradas(p):
    s = _excedente(p)
    return [f"$v^n = {p['z']:.2f} + {p['alfa']:.2f}\\cdot {s:.2f} = {_nash(p):.3f}$",
            f"$\\beta = \\frac{{1 - {p['du']:.2f}}}{{1 - {p['dl']:.2f}\\cdot {p['du']:.2f}}} = {_beta(p):.3f}$",
            f"$v = {p['z']:.2f} + {_beta(p):.3f}\\cdot {s:.2f} = {_bajo_primero(p):.3f}$"]


_P0 = {"alfa": 0.5, "dl": 0.96, "du": 0.87, "z": 0.0, "Z": 0.0}                    # los factores de descuento del ejemplo de Bowles


def _v_induccion():
    """Juego de ofertas alternadas con final muy lejano resuelto hacia atrás, con retiradas z y Z en cada periodo sin acuerdo."""
    rng, peor = np.random.default_rng(2), 0.0
    for _ in range(100):
        p = {"alfa": .5, "dl": rng.uniform(.3, .95), "du": rng.uniform(.3, .95), "z": rng.uniform(0, .4), "Z": rng.uniform(0, .4)}
        v = rng.uniform(0, 1)                                                    # lo que obtendría Bajo en el último turno
        for _ in range(3000):
            alto = 1 - (p["z"] * (1 - p["dl"]) + p["dl"] * v)                    # Alto ofrece: deja a Bajo indiferente entre aceptar y esperar
            v = 1 - (p["Z"] * (1 - p["du"]) + p["du"] * alto)                    # Bajo ofrece
        peor = max(peor, abs(v - _bajo_primero(p)), abs(1 - alto - _alto_primero(p)))
    return peor < 1e-9, f"inducción hacia atrás contra la fórmula: error máximo {peor:.1e} en 100 casos"


def _v_osborne():
    """El ejemplo 125.1 de Osborne y Rubinstein: a* y b* resuelven 1 − b* = δ1·a* y 1 − a* = δ2·b*."""
    peor = 0.0
    for dl, du in ((.96, .87), (.5, .5), (.3, .9)):
        a, b = np.linalg.solve(np.array([[dl, 1.0], [1.0, du]]), np.ones(2))
        p = dict(_P0, dl=dl, du=du)
        peor = max(peor, abs(a - _bajo_primero(p)), abs(1 - b - _alto_primero(p)))
    return peor < 1e-12, f"sistema de dos ecuaciones contra las fórmulas: {peor:.1e}"


def _v_nash():
    """La solución de Nash maximiza el producto: búsqueda en malla, con z, Z y α al azar."""
    rng, peor = np.random.default_rng(5), 0.0
    for _ in range(60):
        z, Z, a = rng.uniform(0, .4), rng.uniform(0, .4), rng.uniform(.1, .9)
        v = np.linspace(z, 1 - Z, 200001)
        peor = max(peor, abs(v[np.argmax((v - z) ** a * np.maximum(1 - v - Z, 0) ** (1 - a))] - _nash({"z": z, "Z": Z, "alfa": a})))
    return peor < 1e-5, f"máximo del producto por malla: error {peor:.1e} en 60 casos"


def _v_bowles():
    """Cifras de la obra: con la misma paciencia, 0,51 (4 %) y 0,53 (15 %); el que es infinitamente paciente se lo lleva todo."""
    a, b = _beta(dict(_P0, du=.96)), _beta(dict(_P0, dl=.87))
    c = _beta(dict(_P0, dl=1 - 1e-9))
    return abs(a - .51) < .005 and abs(b - .53) < .005 and abs(c - 1) < 1e-7, f"{a:.3f}, {b:.3f} y {c:.6f}"


def _v_limite():
    """Cuando el tiempo entre ofertas tiende a cero, β tiende a ρu/(ρu + ρl) y la ventaja de ofrecer primero desaparece."""
    rl, ru = 1 / .96 - 1, 1 / .87 - 1
    p = dict(_P0, dl=(1 + rl) ** -1e-5, du=(1 + ru) ** -1e-5)
    lim = np.log(1 + ru) / (np.log(1 + ru) + np.log(1 + rl))
    q = dict(_P0, dl=1 / (1 + rl * 1e-5), du=1 / (1 + ru * 1e-5))
    ok = abs(_beta(p) - lim) < 1e-4 and abs(_beta(q) - _limite(_P0)) < 1e-4 and _resultados(q)["ventaja de ofrecer primero"] < 1e-5
    return ok, f"β = {_beta(q):.5f} con periodos de 1/100 000; límite {_limite(_P0):.5f}"


MODELO = Modelo(
    id="u22", nivel=5, nombre="Negociación: la solución de Nash y las ofertas alternadas",
    xlabel="Utilidad de Bajo ($v$)", ylabel="Utilidad de Alto ($V$)",
    parametros=[
        Parametro("alfa", _P0["alfa"], 0.1, 0.9, 0.01, "Poder de negociación de Bajo (α)", grupo="solución de Nash", unidad="fracción",
                  definicion="parte del excedente conjunto que la solución de Nash generalizada da a Bajo"),
        Parametro("z", _P0["z"], 0, 0.4, 0.02, "Retirada de Bajo (z)", grupo="sin acuerdo", unidad="utilidad",
                  definicion="lo que recibe Bajo mientras no hay acuerdo"),
        Parametro("Z", _P0["Z"], 0, 0.4, 0.02, "Retirada de Alto (Z)", grupo="sin acuerdo", unidad="utilidad",
                  definicion="lo que recibe Alto mientras no hay acuerdo"),
        Parametro("dl", _P0["dl"], 0.3, 0.98, 0.01, "Paciencia de Bajo (δₗ)", grupo="ofertas alternadas", unidad="factor de descuento",
                  definicion="cuánto vale hoy para Bajo una unidad del próximo turno"),
        Parametro("du", _P0["du"], 0.3, 0.98, 0.01, "Paciencia de Alto (δᵤ)", grupo="ofertas alternadas", unidad="factor de descuento",
                  definicion="cuánto vale hoy para Alto una unidad del próximo turno"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos personas pueden ganar algo poniéndose de acuerdo, ¿cómo se lo reparten y de dónde sale el poder de negociar?",
        contexto="Nash (1950) preguntó qué reparto cumpliría unos principios razonables; Rubinstein (1982) preguntó qué reparto saldría de un regateo "
                 "con ofertas y contraofertas donde esperar cuesta. Los dos caminos se encuentran.",
        autores="Nash (1950, 1953); Rubinstein (1982); exposición de Bowles y de Osborne y Rubinstein.",
        supuestos=["Se divide un premio de valor 1 y la utilidad de cada uno es lo que recibe.", "Sin acuerdo, Bajo recibe z y Alto recibe Z.",
                   "Ofertas alternadas: uno propone, el otro acepta o rechaza y propone en el turno siguiente, sin final fijado.",
                   "Todo se sabe: paciencia, retiradas y reglas."],
        variables=[("v, V", "lo que recibe cada uno — endógenas"), ("β, β°", "parte del excedente de Bajo que sale del regateo — endógenas"),
                   ("α, z, Z, δₗ, δᵤ", "poder de negociación, retiradas y factores de descuento — exógenos")],
        ecuaciones=[Ecuacion("\\omega(\\alpha) = (v - z)^{\\alpha}\\,(V - Z)^{1-\\alpha}", "producto de Nash generalizado",
                             "el acuerdo que lo maximiza es la solución de Nash",
                             Fuente(358, "13", 242, "es la asignación (x, 1 – x) que maximiza el producto de Nash"), "s. n.", relacion="literal",
                             notacion="v(x) → v; V(1 − x) → V"),
                    Ecuacion("v^n = z + \\alpha\\,(1 - z - Z)", "solución de Nash", "la retirada más una parte α del excedente conjunto",
                             Fuente(358, "14", 243, "La utilidad de Bajo es igual a su posición de retirada"), "(5.2)", relacion="literal"),
                    Ecuacion("v = 1 - \\delta_u\\,(1 - \\delta_l\\, v)", "lo más que consigue quien ofrece",
                             "ofrece a Alto justo lo que Alto conseguiría esperando a su turno",
                             Fuente(358, "17", 246, "es lo máximo que puede obtener cuando haga una oferta"), "s. n.", relacion="literal", notacion="ṽ → v"),
                    Ecuacion("\\beta = \\frac{1 - \\delta_u}{1 - \\delta_l\\,\\delta_u}", "parte de quien ofrece primero",
                             "crece con la paciencia propia y con la prisa del otro",
                             Fuente(358, "17", 246, "Esto será más claro si expresamos"), "s. n.", relacion="literal"),
                    Ecuacion("v = z + \\beta\\,(1 - z - Z)", "reparto con ofertas alternadas", "tiene la misma forma que Nash, con β en lugar de α",
                             Fuente(358, "17", 246, "Entonces el resultado anterior puede escribirse así"), "(5.4)", relacion="literal", notacion="ṽ → v"),
                    Ecuacion("\\beta^{\\circ} = \\frac{\\rho_u}{\\rho_u + \\rho_l}, \\quad \\delta = \\frac{1}{1 + \\rho}", "sin demora entre ofertas",
                             "solo importa la impaciencia relativa, no quién empieza",
                             Fuente(358, "19", 248, "como medida de la tasa de preferencia temporal de"), "s. n.", relacion="literal",
                             notacion="la definición de δ es la de la nota 13 de la obra")],
        derivacion=["\\max_v\\,(v - z)^{\\alpha}(1 - v - Z)^{1-\\alpha} \\;\\Rightarrow\\; \\frac{\\alpha}{v - z} = \\frac{1-\\alpha}{1 - v - Z} \\;\\Rightarrow\\; v^n = z + \\alpha(1 - z - Z)",
                    "\\mathrm{Alto\\ ofrece\\ a\\ Bajo\\ } \\delta_l v \\mathrm{\\ y\\ se\\ queda\\ } 1 - \\delta_l v; \\quad \\mathrm{Bajo\\ le\\ ofrece\\ } \\delta_u(1 - \\delta_l v)",
                    "v = 1 - \\delta_u(1 - \\delta_l v) \\;\\Rightarrow\\; v = \\frac{1-\\delta_u}{1-\\delta_l\\delta_u} = \\beta",
                    "\\delta = \\frac{1}{1 + \\rho\\,\\Delta}, \\; \\Delta \\to 0: \\quad \\beta \\to \\frac{\\rho_u}{\\rho_u + \\rho_l} = \\beta^{\\circ}"],
        intuicion="Quien puede esperar obliga al otro a pagarle por no hacerlo esperar. El regateo explica de dónde sale el poder de negociación que Nash daba por "
                  "supuesto: de la paciencia relativa y, poco, de quién habla primero.",
        equilibrio="La oferta se acepta en el primer turno: x* si empieza Bajo, y* si empieza Alto. La solución de Nash es el punto donde la curva del producto es "
                   "tangente a la frontera. Cuando α es igual a β, los dos acuerdos coinciden.",
        limitaciones=["En los dos modelos siempre hay acuerdo: no explican huelgas ni rupturas.",
                      "Las retiradas z y Z son lo que se recibe mientras no hay acuerdo, no lo que se obtendría con otra persona.",
                      "La utilidad es lineal: con utilidades curvas, el más averso al riesgo recibe menos en Nash.",
                      "Importa la paciencia relativa aunque esperar cueste casi nada, lo que es poco creíble.",
                      "Los factores de descuento de la base son los del ejemplo de la obra; con ellos la fórmula (5.3) da 0,79; el 0,76 impreso es lo que Bajo obtiene si empieza Alto."],
        evolucion="Si solo hay una oferta que se toma o se deja es el ultimátum (u44). El reparto del excedente de Nash fija el salario en la búsqueda y "
                  "emparejamiento (u41).",
        fuentes=[Fuente(358, "14", 243, "La utilidad de Bajo es igual a su posición de retirada", "la solución de Nash con poder de negociación"),
                 Fuente(358, "17", 246, "Entonces Bajo hará esta oferta, Alto la aceptará y la negociación concluirá", "el equilibrio de ofertas alternadas"),
                 Fuente(601, "125", 141, "Consider a split-the-pie game in which each player i’s", "el mismo equilibrio: x* e y*"),
                 Fuente(601, "304", 320, "A geometric characterization of the Nash solution", "la tangencia")],
        graficos=[FuenteGrafica("reproduce", Fuente(601, "304", 320, "A geometric characterization of the Nash solution", "la tangencia de la curva del producto"),
                                "Figure 304.1", "utilidad de un jugador en el horizontal y del otro en el vertical",
                                "la frontera del conjunto de acuerdos (recta, porque se reparte un premio de 1) y la curva del producto de Nash tangente a ella; se añaden "
                                "la posición de retirada, como en la figura 5.1 de Bowles, y los acuerdos x* e y* de ofertas alternadas")],
    ),
    escenarios=[
        Escenario("misma_paciencia", "Alto es tan paciente como Bajo (δᵤ = 0,96)", {"du": 0.96},
                  "La parte de Bajo cae hasta 0,51: casi toda su ventaja venía de ser más paciente y no de hablar primero. El reparto queda junto al de Nash con igual poder.",
                  cadena=["↑δᵤ", "a Alto le cuesta menos esperar", "hay que ofrecerle más", "↓β", "el reparto se acerca a la mitad"],
                  fuente=Fuente(358, "19", 248, "virtualmente toda la mayor participación de Bajo se debe a la mayor paciencia")),
        Escenario("mucha_prisa", "los dos muy impacientes (δ = 0,5)", {"dl": 0.5, "du": 0.5},
                  "Con mucha prisa sí importa quién habla primero: Bajo se lleva dos tercios si empieza y un tercio si empieza Alto.",
                  cadena=["↓δₗ y ↓δᵤ", "esperar un turno cuesta la mitad del premio", "quien ofrece deja poco", "↑ ventaja de ofrecer primero"],
                  fuente=Fuente(358, "19", 248, "extremadamente impacientes, la ventaja del primer jugador es de importancia")),
        Escenario("mejor_retirada", "Bajo tiene una retirada de 0,2", {"z": 0.2},
                  "Sin acuerdo Bajo ya recibe 0,2: hay menos excedente que repartir, pero lo suyo crece en los dos modelos.",
                  cadena=["↑z", "↓ excedente conjunto", "Bajo asegura z y reparte el resto", "↑v en Nash y en ofertas alternadas", "↓V"],
                  fuente=Fuente(358, "14", 243, "de retirada de uno influirá en el resultado")),
        Escenario("poder_de_la_paciencia", "el poder de Bajo en Nash es el que le da su paciencia (α = 0,78)", {"alfa": 0.78},
                  "Con α igual a β° = 0,78, la parte que da la paciencia cuando no hay demora entre ofertas, la solución de Nash queda entre x* (0,79) e y* (0,76): es donde "
                  "caería el regateo sin demora. El poder de negociación era la paciencia.",
                  cadena=["↑α hasta β°", "Nash da a Bajo esa parte del excedente", "el acuerdo de Nash queda entre x* e y*"],
                  fuente=Fuente(358, "19", 248, "que mide el poder de negociación de Bajo")),
    ],
    verificaciones=[
        Verificacion("ofertas alternadas por inducción hacia atrás", _v_induccion),
        Verificacion("el ejemplo 125.1 de Osborne y Rubinstein", _v_osborne),
        Verificacion("Nash maximiza el producto (malla)", _v_nash),
        Verificacion("las cifras de Bowles con igual paciencia", _v_bowles),
        Verificacion("el límite sin demora entre ofertas", _v_limite),
    ],
)
