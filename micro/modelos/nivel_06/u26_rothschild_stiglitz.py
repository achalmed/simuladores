"""simuladores/micro/modelos/nivel_06/u26_rothschild_stiglitz.py — cribado en los seguros (Rothschild y Stiglitz) (sección VI).

Nicholson, 19 (figuras 19.1 a 19.3 y ejemplo 19.3): riqueza W0, pérdida l, probabilidad πA (riesgo alto) o πB (bajo), U = ln W.
Una póliza justa de cobertura x cuesta π·x y deja (W1, W2) = (W0 − π·x, W0 − l + (1−π)·x).
  información completa   F y G: cobertura total a 1 − πB y 1 − πA
  segmentación           G para el riesgo alto; J para el bajo: la mayor x con (1−πA)·ln(W0 − πB·x) + πA·ln(W0 − l + (1−πB)·x) ≤ ln(W0 − πA·l)
  póliza de grupo        a la probabilidad media λ·πA + (1−λ)·πB; si el riesgo bajo la prefiere a J, no hay equilibrio
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _w(p, precio, x):
    return p["W0"] - precio * x, p["W0"] - p["l"] + (1 - precio) * x


def _ue(pi, w):
    return (1 - pi) * np.log(w[0]) + pi * np.log(w[1])


def _cobertura(p):
    """Cobertura de J: la bisección iguala lo que el riesgo alto obtiene con la póliza del bajo y con la suya."""
    meta = np.log(p["W0"] - p["pA"] * p["l"])
    lo, hi = 0.0, p["l"]
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _ue(p["pA"], _w(p, p["pB"], m)) < meta else (lo, m)
    return (lo + hi) / 2


def _grupo(p):
    """(cobertura, utilidad del riesgo bajo) en la póliza de grupo que él prefiere: óptimo con U = ln, entre 0 y l."""
    m = p["lam"] * p["pA"] + (1 - p["lam"]) * p["pB"]
    pi, W0, s = p["pB"], p["W0"], p["W0"] - p["l"]
    x = min(max((pi * (1 - m) * W0 - (1 - pi) * m * s) / (m * (1 - m)), 0.0), p["l"])
    return x, _ue(pi, _w(p, m, x))


def _resultados(p):
    x = _cobertura(p)
    uJ, (xg, ug) = _ue(p["pB"], _w(p, p["pB"], x)), _grupo(p)
    return {"cobertura del riesgo alto": p["l"], "cobertura del riesgo bajo (J)": x, "prima del riesgo alto": p["pA"] * p["l"], "prima del riesgo bajo": p["pB"] * x,
            "riqueza segura equivalente del riesgo bajo con J": float(np.exp(uJ)), "la misma con información completa (F)": p["W0"] - p["pB"] * p["l"],
            "la misma sin seguro": float(np.exp(_ue(p["pB"], _w(p, 0.0, 0.0)))), "la misma con la mejor póliza de grupo": float(np.exp(ug)),
            "¿hay equilibrio? (1 sí)": float(uJ >= ug - 1e-12)}


def _curvas(p):
    W0, l = p["W0"], p["l"]
    x = _cobertura(p)
    G, F, J = W0 - p["pA"] * l, W0 - p["pB"] * l, _w(p, p["pB"], x)
    w1 = np.linspace(G - 0.12 * l, W0, 300)
    w2 = np.exp((np.log(G) - (1 - p["pA"]) * np.log(w1)) / p["pA"])
    tope = W0 - 0.02 * l
    m = w2 <= tope
    c = np.linspace(W0 - l, tope, 2)
    r = _resultados(p)
    return {"lineas": {"recta de certidumbre": (c, c, config.GRIS),
                       "EF: seguro justo del riesgo bajo": (np.array([F, W0]), np.array([F, W0 - l]), config.VERDE),
                       "EG: seguro justo del riesgo alto": (np.array([G, W0]), np.array([G, W0 - l]), config.AZUL2),
                       "indiferencia $U_A$ del riesgo alto": (w1[m], w2[m], config.ROJO)},
            "equilibrio": (float(J[0]), float(J[1])),
            "puntos": [(F, F, "F"), (G, G, "G"), (W0, W0 - l, "E")],
            "anotacion": f"J cubre {x:.2f} de {l:.0f};  G cubre todo\n" + ("G y J son un equilibrio" if r["¿hay equilibrio? (1 sí)"] else "una póliza de grupo atrae a todos: no hay equilibrio")}


def _ecuaciones_calibradas(p):
    x, W0, l = _cobertura(p), p["W0"], p["l"]
    return [f"$G: \\; {W0:.0f} - {p['pA']:.2f}\\cdot {l:.0f} = {W0 - p['pA'] * l:.2f}, \\qquad F: \\; {W0:.0f} - {p['pB']:.2f}\\cdot {l:.0f} = {W0 - p['pB'] * l:.2f}$",
            f"${1 - p['pA']:.2f}\\,\\ln({W0:.0f} - {p['pB']:.2f}\\,x) + {p['pA']:.2f}\\,\\ln({W0 - l:.0f} + {1 - p['pB']:.2f}\\,x) \\leq \\ln({W0 - p['pA'] * l:.2f})$",
            f"$x_J = {x:.3f}, \\quad J = ({W0 - p['pB'] * x:.2f},\\ {W0 - l + (1 - p['pB']) * x:.2f})$"]


_P0 = {"W0": 100.0, "l": 20.0, "pA": 0.25, "pB": 0.15, "lam": 0.5}                 # ejemplo 19.3 de Nicholson, en miles de dólares


def _v_nicholson():
    """El ejemplo 19.3: utilidades 11,4616 (G), 11,4825 (F), 11,4795 (sin seguro), 11,4721 (grupo completo) y 11,4803 (J con x = 3 000)."""
    mil = dict(_P0, W0=1e5, l=2e4)
    u = [np.log(95000), np.log(97000), _ue(.15, _w(mil, 0, 0)), np.log(96000), _ue(.15, _w(mil, .15, 3000.0))]
    peor = max(abs(a - b) for a, b in zip(u, (11.4616, 11.4825, 11.4795, 11.4721, 11.4803)))
    x = _cobertura(_P0)
    return peor < 6e-5 and 2.9 < x < 3.1 and _resultados(_P0)["¿hay equilibrio? (1 sí)"] == 1, f"las cinco utilidades (diferencia {peor:.1e}); x_J = {x:.3f} miles, la obra da 3 «aproximada»"


def _v_incentivos():
    """Cada quien prefiere su póliza, y las dos pólizas dejan beneficio cero, en 200 mercados al azar."""
    rng, peor, ok = np.random.default_rng(7), 0.0, True
    for _ in range(200):
        p = {"W0": rng.uniform(60, 200), "l": rng.uniform(10, 50), "pA": rng.uniform(.2, .5), "pB": rng.uniform(.02, .18), "lam": .5}
        x = _cobertura(p)
        J, G = _w(p, p["pB"], x), (p["W0"] - p["pA"] * p["l"],) * 2
        peor = max(peor, abs(_ue(p["pA"], J) - _ue(p["pA"], G)))
        ok = ok and _ue(p["pB"], J) > _ue(p["pB"], G) and _ue(p["pB"], J) > _ue(p["pB"], _w(p, 0, 0)) and x < p["l"]
        ok = ok and abs((1 - p["pB"]) * J[0] + p["pB"] * J[1] - (p["W0"] - p["pB"] * p["l"])) < 1e-9
    return ok and peor < 1e-12, f"el riesgo alto queda indiferente (error {peor:.1e}) y el bajo prefiere J, que es justa"


def _v_mejor():
    """J es la mejor: entre 400 por 400 pólizas que no dan pérdida con el riesgo bajo y que el alto rechaza, ninguna la supera."""
    p = _P0
    x = _cobertura(p)
    prima, cob = np.meshgrid(np.linspace(0, 6, 601), np.linspace(0, 20, 1001))
    w = (p["W0"] - prima, p["W0"] - p["l"] + cob - prima)
    val = (prima >= p["pB"] * cob - 1e-12) & (_ue(p["pA"], w) <= np.log(p["W0"] - p["pA"] * p["l"]) + 1e-12)
    g = float(np.max(np.where(val, _ue(p["pB"], w), -9)) - _ue(p["pB"], _w(p, p["pB"], x)))
    return -1e-4 < g < 1e-9, f"mejor póliza de la malla frente a J: {g:.1e}"


def _v_grupo():
    """La cobertura de grupo que prefiere el riesgo bajo, contra una malla; y un umbral de λ bajo el que no hay equilibrio."""
    peor = 0.0
    for lam in (0.02, 0.1, 0.3):
        p = dict(_P0, lam=lam)
        m = lam * .25 + (1 - lam) * .15
        xs = np.linspace(0, 20, 20001)
        peor = max(peor, float(np.max(_ue(.15, _w(p, m, xs))) - _grupo(p)[1]))
    hay = [_resultados(dict(_P0, lam=float(l)))["¿hay equilibrio? (1 sí)"] for l in np.linspace(0.01, 0.99, 99)]
    ok = hay == sorted(hay) and hay[0] == 0 and hay[-1] == 1
    return ok and abs(peor) < 1e-9, f"óptimo contra malla {peor:.1e}; sin equilibrio para λ < {0.01 * (1 + hay.index(1)):.2f}"


MODELO = Modelo(
    id="u26", nivel=6, nombre="Cribado en los seguros: Rothschild y Stiglitz",
    xlabel="Riqueza si no hay pérdida ($W_1$, miles de dólares)", ylabel="Riqueza si hay pérdida ($W_2$, miles)",
    parametros=[
        Parametro("pA", _P0["pA"], 0.2, 0.5, 0.01, "Probabilidad del riesgo alto (π_A)", grupo="riesgos", unidad="probabilidad",
                  definicion="probabilidad de pérdida de las personas de riesgo alto"),
        Parametro("pB", _P0["pB"], 0.02, 0.18, 0.01, "Probabilidad del riesgo bajo (π_B)", grupo="riesgos", unidad="probabilidad",
                  definicion="probabilidad de pérdida de las personas de riesgo bajo"),
        Parametro("lam", _P0["lam"], 0.02, 0.95, 0.01, "Proporción de riesgo alto (λ)", grupo="riesgos", unidad="fracción",
                  definicion="parte de los asegurados que es de riesgo alto; fija el precio de una póliza de grupo"),
        Parametro("W0", _P0["W0"], 60, 200, 5, "Riqueza inicial (W₀)", grupo="personas", unidad="miles de $",
                  definicion="riqueza de todas las personas antes de la pérdida"),
        Parametro("l", _P0["l"], 10, 50, 1, "Pérdida (l)", grupo="personas", unidad="miles de $",
                  definicion="lo que se pierde si ocurre el siniestro"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si la aseguradora no sabe quién es más propenso a la pérdida, ¿puede hacer que cada quien lo revele al elegir su póliza?",
        contexto="Rothschild y Stiglitz (1976) mostraron que, en un mercado de seguros competitivo, la misma póliza para todos no se sostiene: "
                 "o las pólizas separan a los asegurados o no hay equilibrio.",
        autores="Rothschild y Stiglitz (1976); exposición de Nicholson; la inexistencia, en Jehle y Reny.",
        supuestos=["Dos tipos de personas con la misma riqueza y la misma pérdida posible; solo difieren en su probabilidad.",
                   "Cada una conoce la suya; las aseguradoras no.", "Utilidad logarítmica de la riqueza: aversión al riesgo.",
                   "Aseguradoras neutrales al riesgo que compiten hasta no ganar; cada póliza fija prima y cobertura."],
        variables=[("F, G, J", "pólizas: (riqueza sin pérdida, riqueza con pérdida) — endógenas"), ("x", "cobertura del riesgo bajo — endógena"),
                   ("W₀, l, π_A, π_B, λ", "riqueza, pérdida, probabilidades y proporción de riesgo alto — exógenas")],
        ecuaciones=[Ecuacion("W_1 = W_0 - \\pi x, \\quad W_2 = W_0 - l + (1-\\pi)\\,x", "riqueza con un seguro justo",
                             "cada dólar de cobertura cuesta π y paga uno si hay pérdida",
                             Fuente(794, "569", 587, "muestra que un incremento de $1 en el seguro"), "s. n.", relacion="algebra",
                             pasos="un dólar de cobertura baja W₁ en π y sube W₂ en 1 − π; con x dólares se parte de E = (W₀, W₀ − l)"),
                    Ecuacion("-\\frac{1-\\pi_A}{\\pi_A}, \\quad -\\frac{1-\\pi_B}{\\pi_B}", "pendientes de EG y EF",
                             "el seguro justo del riesgo bajo da más cobertura por cada dólar",
                             Fuente(794, "569", 587, "muestran las oportunidades que el mercado ofrece a cada persona"), "s. n.", relacion="literal"),
                    Ecuacion("\\frac{dW_2}{dW_1} = -\\frac{(1-\\pi)\\,U'(W_1)}{\\pi\\,U'(W_2)}", "pendiente de la indiferencia",
                             "en un mismo punto es más empinada la del riesgo bajo: por eso se los puede separar",
                             Fuente(794, "570", 588, "Dado que la utilidad esperada está dada por"), "s. n.", relacion="algebra",
                             pasos="la obra escribe el cociente de utilidades marginales; el signo menos es el de la pendiente de una curva decreciente, y donde imprime U(W₂) va la utilidad marginal U′(W₂), como en el numerador"),
                    Ecuacion("(1-\\pi_A)\\ln(W_0 - \\pi_B x) + \\pi_A \\ln[W_0 - l + (1-\\pi_B)x] \\leq \\ln(W_0 - \\pi_A l)", "que el riesgo alto no la quiera",
                             "la póliza del riesgo bajo no puede gustarle al alto más que la suya; J la cumple con igualdad",
                             Fuente(794, "573", 591, "debemos encontrar una póliza justa"), "(19.22)", relacion="algebra",
                             pasos="la obra la trae con cifras, 0,75·ln(100 000 − 0,15x) + 0,25·ln(80 000 + 0,85x) < ln(95 000); se escriben 1 − π_A, W₀, π_B, W₀ − l y "
                                   "W₀ − π_A·l en su lugar, y se admite la igualdad, que es el tope de la cobertura x"),
                    Ecuacion("\\bar\\pi = \\lambda\\,\\pi_A + (1-\\lambda)\\,\\pi_B", "precio de una póliza de grupo", "la probabilidad media de quienes la compran",
                             Fuente(794, "569", 587, "ofrezca una póliza cuya prima esté basada en"), "s. n.", relacion="algebra",
                             pasos="la obra toma mitad y mitad, (π_A + π_B)/2; con una proporción λ de riesgo alto la media es ponderada, y con λ = 1/2 queda la de la obra")],
        derivacion=["G: \\; x = l \\mathrm{\\ a\\ precio\\ } \\pi_A \\;\\Rightarrow\\; W_1 = W_2 = W_0 - \\pi_A l",
                    "F \\mathrm{\\ no\\ se\\ sostiene:\\ } W_0 - \\pi_B l > W_0 - \\pi_A l, \\mathrm{\\ y\\ el\\ riesgo\\ alto\\ la\\ elegiría}",
                    "\\frac{1-\\pi_B}{\\pi_B} > \\frac{1-\\pi_A}{\\pi_A} \\;\\Rightarrow\\; \\mathrm{por\\ M\\ pasan\\ curvas\\ distintas:\\ hay\\ una\\ N\\ que\\ solo\\ quiere\\ el\\ riesgo\\ bajo}",
                    "J: \\; \\mathrm{la\\ mayor\\ } x \\mathrm{\\ sobre\\ } EF \\mathrm{\\ con\\ } U_A(J) \\leq U_A(G)"],
        intuicion="La aseguradora no pregunta: ofrece un menú. Una póliza barata con poca cobertura solo le sirve a quien confía en no tener pérdidas; a quien las espera "
                  "le conviene pagar más y quedar cubierto. El precio de separar lo paga el riesgo bajo, que se queda a medio asegurar.",
        equilibrio="Riesgo alto en G, con cobertura total; riesgo bajo en J, donde EF corta a la indiferencia del riesgo alto que pasa por G. Es un equilibrio si "
                   "ninguna póliza de grupo le gusta más al riesgo bajo que J.",
        limitaciones=["Dos tipos de riesgo y una sola pérdida posible.", "Las aseguradoras no pueden compensar pérdidas de una póliza con ganancias de otra.",
                      "Con poco riesgo alto en el mercado no hay equilibrio, y el modelo no dice qué pasa entonces.",
                      "La base es el ejemplo de la obra; no son datos."],
        evolucion="Con la información al revés —el informado se mueve primero— es señalización (u25). Si lo que no se ve es la conducta, riesgo moral (u27). "
                  "La elección de cobertura con un precio dado es la demanda de seguro (u29).",
        fuentes=[Fuente(794, "571", 589, "toda póliza de las per", "el equilibrio por segmentación"),
                 Fuente(794, "573", 591, "Por tanto, la póliza para un riesgo bajo sólo cubrirá", "el ejemplo numérico"),
                 Fuente(1654, "412", 429, "there are cases in which no pure strategy subgame", "cuándo no hay equilibrio")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "571", 589, "y los individuos con riesgo bajo reciben una cobertura parcial", "G y J"),
                                "FIGURA 19.3", "W₁ (sin pérdida) en el horizontal y W₂ (con pérdida) en el vertical",
                                "la recta de certidumbre, las rectas de seguro justo EG y EF, la indiferencia U_A por G y los puntos E, F, G y J")],
    ),
    escenarios=[
        Escenario("poco_riesgo_alto", "solo el 5 % es de riesgo alto (λ = 0,05)", {"lam": 0.05},
                  "J sigue siendo la misma, pero una póliza de grupo sale casi tan barata como la justa y da más cobertura: el riesgo bajo la prefiere. "
                  "G y J ya no son un equilibrio, y la de grupo tampoco.",
                  cadena=["↓λ", "↓ precio de la póliza de grupo", "el riesgo bajo la prefiere a J", "alguien la ofrece y gana", "no hay equilibrio"],
                  fuente=Fuente(1654, "413", 430, "in particular when the presence of high-risk consumers is small")),
        Escenario("riesgo_mas_alto", "el riesgo alto tiene probabilidad 0,40", {"pA": 0.4},
                  "El riesgo alto está peor en G y quiere con más ganas la póliza del bajo: para que no le guste hay que recortarle aún más la cobertura.",
                  cadena=["↑π_A", "G más abajo en la recta de certidumbre", "U_A se desplaza", "J más cerca de E", "↓ cobertura del riesgo bajo"],
                  fuente=Fuente(794, "571", 589, "guradoras no pueden impedir que los individuos con riesgo alto la contraten")),
        Escenario("riesgos_parecidos", "el riesgo alto tiene probabilidad 0,20 y es la quinta parte (λ = 0,2)", {"pA": 0.2, "lam": 0.2},
                  "Con riesgos tan parecidos, la póliza de grupo apenas cuesta más que la justa del riesgo bajo y cubre más que J, aunque J ahora cubre 4,36: el riesgo bajo la "
                  "prefiere y no hay equilibrio. Con π_A = 0,25 y la misma mezcla sí lo había.",
                  cadena=["↓π_A y ↓λ", "↓ precio de la póliza de grupo", "el riesgo bajo la prefiere a J", "alguien la ofrece y gana", "no hay equilibrio"],
                  fuente=Fuente(1654, "413", 430, "the extent of the asymmetry of information is relatively minor")),
    ],
    verificaciones=[
        Verificacion("las utilidades del ejemplo 19.3", _v_nicholson),
        Verificacion("cada quien prefiere su póliza (200 mercados)", _v_incentivos),
        Verificacion("J es la mejor póliza posible (malla)", _v_mejor),
        Verificacion("la póliza de grupo y el umbral de inexistencia", _v_grupo),
    ],
)
