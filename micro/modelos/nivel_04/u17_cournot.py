"""simuladores/micro/modelos/nivel_04/u17_cournot.py — oligopolio de Cournot con J empresas (sección IV).

Demanda inversa p = a − b·Q; costo marginal constante c_j. Cada empresa elige su cantidad tomando dada la de las demás.
  respuesta óptima:  q_j = (a − c_j − b·Q_{−j}) / 2b
  simétrico (c_j = c):  q = (a − c)/[b(J+1)],  p − c = (a − c)/(J+1)
Con J = 1 es el monopolio y con J → ∞ la competencia perfecta: un solo modelo para los tres casos. `dc` encarece a la
empresa 1 frente a las demás (asimetría). Los resultados dan el HHI y el índice de Lerner.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _equilibrio(p):
    """(q1, q_resto, Q, precio) del equilibrio de Nash; una empresa con costo prohibitivo produce 0."""
    a, b, J, c1 = p["a"], p["b"], int(round(p["J"])), p["c"] + p["dc"]
    c = p["c"]
    if J == 1:
        q1 = max(0.0, (a - c1) / (2 * b))
        return q1, 0.0, q1, a - b * q1
    # CPO: 2b·q1 + b(J−1)q = a − c1 ;  b·q1 + bJ·q = a − c
    q1 = (J * (a - c1) - (J - 1) * (a - c)) / (b * (J + 1))
    q = (2 * (a - c) - (a - c1)) / (b * (J + 1))
    if q1 < 0:
        q1, q = 0.0, (a - c) / (b * J)
    elif q < 0:
        q1, q = (a - c1) / (2 * b), 0.0
    Q = q1 + (J - 1) * q
    return q1, q, Q, a - b * Q


def _resultados(p):
    J, (q1, q, Q, pr) = int(round(p["J"])), _equilibrio(p)
    c1 = p["c"] + p["dc"]
    QC = (p["a"] - (c1 if J == 1 else min(p["c"], c1))) / p["b"]      # cantidad eficiente: la produce quien menos cuesta
    s = np.array([q1] + [q] * (J - 1)) / Q
    costo = np.array([c1] + [p["c"]] * (J - 1))
    return {"precio p*": pr, "cantidad total Q*": Q, "cantidad de la empresa 1": q1,
            "beneficio de la empresa 1": (pr - c1) * q1, "beneficio de cada rival": (pr - p["c"]) * q if J > 1 else 0.0,
            "excedente del consumidor": p["b"] * Q ** 2 / 2,
            "pérdida de eficiencia": p["b"] * QC ** 2 / 2 - (p["b"] * Q ** 2 / 2 + float(np.sum((pr - costo) * s * Q))),
            "índice de Lerner medio": float(np.sum(s * (pr - costo) / pr)), "HHI": float(10000 * np.sum(s ** 2))}


def _curvas(p):
    J, (q1, q, Q, pr) = int(round(p["J"])), _equilibrio(p)
    a, b, c1 = p["a"], p["b"], p["c"] + p["dc"]
    tope = (a - min(p["c"], c1)) / b
    x = np.linspace(0, tope, 200)                                # q de la empresa 1
    r1 = np.clip((a - c1 - 2 * b * x) / b, 0, None)              # Q de las rivales para la que x es respuesta óptima
    lineas = {"respuesta óptima de la empresa 1": (x[r1 > 0], r1[r1 > 0], config.AZUL2)}
    if J > 1:
        resto = np.clip((J - 1) * (a - p["c"] - b * x) / (b * J), 0, None)
        lineas[f"respuesta conjunta de {J - 1} rival(es)"] = (x, resto, config.ROJO)
    d = np.linspace(0, tope / max(1, J - 1), 2)
    lineas["cantidades iguales"] = (d, (J - 1) * d if J > 1 else 0 * d, config.GRIS)           # la diagonal de la figura 8.4
    return {"lineas": lineas, "equilibrio": (q1, Q - q1),
            "anotacion": (f"$p^* = {pr:.2f}$,  $Q^* = {Q:.2f}$\n"
                          f"$p^* - c = {pr - p['c']:.2f}$  (competencia: 0)\n"
                          f"con costo c: monopolio $Q^m = {(a - p['c']) / (2 * b):.1f}$,  competencia $Q^c = {(a - p['c']) / b:.1f}$")}


def _ecuaciones_calibradas(p):
    J, (q1, q, Q, pr) = int(round(p["J"])), _equilibrio(p)
    return [f"$p = {p['a']:.0f} - {p['b']:.2f}\\,Q$",
            f"$q_1 = \\frac{{{p['a']:.0f} - {p['c'] + p['dc']:.0f} - {p['b']:.2f}\\,Q_{{-1}}}}{{{2 * p['b']:.2f}}}$",
            f"$J = {J}: \\quad q_1^* = {q1:.2f}, \\quad Q^* = {Q:.2f}, \\quad p^* = {pr:.2f}$",
            f"$\\pi_1 = ({pr:.2f} - {p['c'] + p['dc']:.0f}) \\cdot {q1:.2f} = {(pr - p['c'] - p['dc']) * q1:.1f}$"]


_P0 = {"a": 100.0, "b": 1.0, "c": 10.0, "J": 2.0, "dc": 0.0}


def _v_formula():
    """La solución numérica de las condiciones de primer orden frente a la fórmula de Jehle y Reny (4.15)."""
    peor = 0.0
    for J in (1, 2, 3, 7, 20):
        p = dict(_P0, J=J)
        peor = max(peor, abs(_equilibrio(p)[0] - (p["a"] - p["c"]) / (p["b"] * (J + 1))))
    return peor < 1e-10, f"q* = (a−c)/[b(J+1)] para J = 1, 2, 3, 7, 20 (error máximo {peor:.1e})"


def _v_nash():
    """Nadie gana desviándose: se busca en una malla fina la mejor cantidad de cada empresa."""
    p = dict(_P0, J=3.0, dc=6.0)
    q1, q, Q, pr = _equilibrio(p)
    malla = np.linspace(0, 60, 60001)
    g1 = np.max((p["a"] - p["b"] * (malla + Q - q1) - p["c"] - p["dc"]) * malla) - (pr - p["c"] - p["dc"]) * q1
    g2 = np.max((p["a"] - p["b"] * (malla + Q - q) - p["c"]) * malla) - (pr - p["c"]) * q
    return max(g1, g2) < 1e-6, f"ganancia máxima de desviarse: {max(g1, g2):.1e} (empresas asimétricas)"


def _v_limites():
    mono, muchos = _equilibrio(dict(_P0, J=1.0)), _equilibrio(dict(_P0, J=20.0))
    ok = abs(mono[2] - 45) < 1e-9 and abs((muchos[3] - 10) - 90 / 21) < 1e-9
    return ok, f"J = 1: Q = {mono[2]:.1f} (monopolio); J = 20: p − c = {muchos[3] - 10:.2f} = (a−c)/21"


def _v_lerner():
    """Lerner medio (ponderado por cuotas) = HHI/|ε|, la relación de Cournot entre concentración y margen."""
    p = dict(_P0, J=3.0, dc=6.0)
    r = _resultados(p)
    eps = r["precio p*"] / (p["b"] * r["cantidad total Q*"])
    return abs(r["índice de Lerner medio"] - r["HHI"] / 10000 / eps) < 1e-10, \
        f"Σ s_j·L_j = {r['índice de Lerner medio']:.4f} = HHI/|ε| = {r['HHI'] / 10000 / eps:.4f}"


MODELO = Modelo(
    id="u17", nivel=4, nombre="Oligopolio de Cournot: del monopolio a la competencia",
    xlabel="Cantidad de la empresa 1 ($q_1$)", ylabel="Cantidad de las rivales ($Q_{-1}$)",
    parametros=[
        Parametro("J", _P0["J"], 1, 20, 1, "Número de empresas J", grupo="mercado", unidad="empresas",
                  definicion="empresas que compiten en cantidades; con 1 es el monopolio"),
        Parametro("a", _P0["a"], 60, 150, 5, "Disposición máxima a pagar a", grupo="demanda", unidad="S/",
                  definicion="ordenada de la demanda inversa: precio al que la cantidad es cero"),
        Parametro("b", _P0["b"], 0.5, 2.0, 0.1, "Pendiente de la demanda b", grupo="demanda", unidad="S/ por unidad",
                  definicion="cuánto cae el precio por cada unidad más en el mercado"),
        Parametro("c", _P0["c"], 0, 40, 1, "Costo marginal c", grupo="costos", unidad="S/",
                  definicion="costo de una unidad más para las rivales (y para la 1 si no hay desventaja)"),
        Parametro("dc", _P0["dc"], -10, 20, 1, "Desventaja de costo de la empresa 1", grupo="costos", unidad="S/",
                  definicion="cuánto más (o menos) le cuesta una unidad a la empresa 1 que a sus rivales"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuántas empresas hacen falta para que el precio se acerque al costo marginal, y por qué ninguna "
                 "produce la cantidad que convendría a todas?",
        contexto="Cournot (1838) estudió a dos productores de agua mineral que eligen cuánto llevar al mercado sin "
                 "conocer la decisión del otro. Es el primer modelo de competencia entre pocos, y su equilibrio resultó "
                 "ser el de Nash más de un siglo después.",
        autores="Cournot (1838); Nash (1951) generaliza el concepto de equilibrio.",
        supuestos=["Producto homogéneo y demanda lineal conocida por todas.",
                   "Costo marginal constante, sin costos fijos ni capacidad limitada.",
                   "Las empresas eligen cantidades a la vez y una sola vez.",
                   "No hay entrada: J es exógeno."],
        variables=[("q_j, Q, p", "cantidad de cada empresa, total y precio — endógenas"),
                   ("J, a, b, c", "estructura del mercado, demanda y costos — exógenas")],
        ecuaciones=[Ecuacion("p = a - b\\,Q", "demanda inversa", "el precio que vacía el mercado para cada cantidad total",
                             Fuente(1654, "174", 191, "Let inverse market demand be the linear form"), "(4.12)", relacion="literal",
                             notacion="Σ q_j → Q"),
                    Ecuacion("\\pi_j = (a - b\\,Q - c_j)\\,q_j", "beneficio",
                             "depende de lo que producen las demás a través de Q: hay interdependencia",
                             Fuente(1654, "174", 191, "From (4.11) and (4.12), profit for firm j is"), "(4.13)", relacion="algebra",
                             pasos="de (4.13): q_j es factor común de los dos términos; el costo marginal lleva subíndice porque cada empresa tiene el suyo, como MC_i en Church y Ware (8.15)",
                             notacion="Σ q_k → Q"),
                    Ecuacion("q_j = \\frac{a - c_j - b\\,Q_{-j}}{2b}", "respuesta óptima",
                             "lo mejor que puede hacer j dada la cantidad ajena; decrece con ella",
                             Fuente(1772, "243", 276, "Setting this equal to marginal cost, the best-response function for each firm i"), "(8.20)", relacion="algebra",
                             pasos="de (8.20), A − b·Σ_{j≠i} q_j − 2b·q_i = c: se despeja q_i; el costo es el de la propia empresa, como MC_i en (8.15) y c₁ en la figura 8.6; con dos empresas es la (8.9)",
                             notacion="A → a; i → j; Σ q_j de las demás → Q_{−j}"),
                    Ecuacion("q^* = \\frac{a-c}{b\\,(J+1)}", "equilibrio simétrico",
                             "el cruce de las respuestas óptimas cuando los costos son iguales",
                             Fuente(1772, "243", 276, "gives the equilibrium output for each firm"), "(8.23)", relacion="literal",
                             notacion="N → J; A → a")],
        derivacion=["\\frac{\\partial \\pi_j}{\\partial q_j} = a - 2b\\,q_j - b\\,Q_{-j} - c_j = 0",
                    "b\\,q_j = a - c_j - b\\,Q",
                    "c_j = c \\;\\Rightarrow\\; q_j = q, \\quad Q = J\\,q",
                    "b\\,q = a - c - J\\,b\\,q \\;\\Rightarrow\\; q^* = \\frac{a-c}{b\\,(J+1)}",
                    "p^* - c = \\frac{a-c}{J+1} \\to 0 \\quad (J \\to \\infty)"],
        intuicion="Una empresa que produce una unidad más baja el precio de todas, pero solo le duele la parte que ella "
                  "vende: por eso produce más de lo que convendría al conjunto. Cuantas más son, menos pesa cada una en "
                  "el precio y más cerca queda este del costo marginal.",
        equilibrio="El cruce de las dos respuestas óptimas es el único equilibrio de Nash. Con más de "
                   "dos empresas, el eje vertical suma lo que producen las rivales.",
        limitaciones=["La competencia en precios con producto homogéneo da otro resultado (Bertrand).",
                      "Sin dinámica: la colusión repetida no cabe en un juego de una sola vez.",
                      "Demanda lineal y costos constantes; la calibración es ilustrativa."],
        evolucion="Mover primero lleva a Stackelberg (u19); competir en precios, a Bertrand (u18); repetir el juego, a la colusión (u20); "
                  "J = 1 es el monopolio (u14).",
        fuentes=[Fuente(1654, "174", 191, "Let inverse market demand be the linear form",
                        "el modelo: demanda lineal y J empresas de costo c"),
                 Fuente(1654, "175", 192, "price will approach marginal cost as the number of competitors",
                        "p − c = (a−c)/(J+1) y su límite"),
                 Fuente(1772, "237", 270, "Cournot Equilibrium with Linear Demand and Constant Marginal Cost",
                        "el ejercicio resuelto con dos empresas")],
        graficos=[FuenteGrafica("reproduce", Fuente(1772, "237", 270, "In Figure 8.4, the Cournot equilibrium quantities are",
                                                    "las dos funciones de mejor respuesta y su cruce"),
                                "Figure 8.4", "q1 en el horizontal y q2 en el vertical",
                                "las dos mejores respuestas, la diagonal y el cruce; con J > 2, el eje vertical es la "
                                "cantidad conjunta de las rivales (la ecuación 4.14 de Jehle y Reny)")],
    ),
    escenarios=[
        Escenario("monopolio", "queda una sola empresa", {"J": 1.0},
                  "Con J = 1 la empresa es un monopolio puro y la diferencia entre el precio y el costo marginal es la mayor.",
                  cadena=["J = 1", "nadie más absorbe la caída del precio", "↓Q", "↑p", "↑ pérdida de eficiencia"],
                  fuente=Fuente(1654, "175", 192, "that single firm is a pure monopolist, the deviation of price from")),
        Escenario("entrada", "entran ocho empresas (J de 2 a 10)", {"J": 10.0},
                  "Cada empresa produce menos, la cantidad total sube porque el recorte de las instaladas es menor que lo que producen las entrantes, "
                  "el precio cae y cae el beneficio de cada una.",
                  cadena=["↑J", "↓ demanda residual de cada una", "↓ cantidad de cada empresa", "↑Q", "↓p", "↓ beneficio de cada una"],
                  fuente=Fuente(1772, "243", 276, "Increasing the number of firms has the following effects")),
        Escenario("ventaja", "a la empresa 1 le cuesta 10 menos producir", {"dc": -10.0},
                  "Su mejor respuesta se desplaza hacia fuera: sube su cantidad, baja la de la rival, sube la del mercado, sube su beneficio y baja el de la otra.",
                  cadena=["↓c₁", "respuesta de 1 hacia fuera", "↑q₁", "↓ cantidad de la rival", "↑Q", "↑ beneficio de 1, ↓ el de la rival"],
                  fuente=Fuente(1772, "242", 275, "marginal cost results in the following changes")),
    ],
    verificaciones=[
        Verificacion("q* coincide con la fórmula de Jehle y Reny (4.15)", _v_formula),
        Verificacion("equilibrio de Nash: nadie gana desviándose", _v_nash),
        Verificacion("límites: monopolio (J = 1) y competencia (J grande)", _v_limites),
        Verificacion("Lerner medio = HHI/|ε|", _v_lerner),
    ],
)
