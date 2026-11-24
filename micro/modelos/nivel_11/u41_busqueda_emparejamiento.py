"""simuladores/micro/modelos/nivel_11/u41_busqueda_emparejamiento.py — búsqueda y emparejamiento (Mortensen y Pissarides) (sección XI).

Romer, 10.6: trabajadores de masa 1; un empleo produce y, paga w y cuesta c, esté ocupado o vacante; el desempleado recibe b.
Encuentros M(U, V) = k·U^(1−γ)·V^γ; los empleos terminan a la tasa λ; el trabajador se lleva la fracción φ del excedente (Nash).
  a(E) = λE/(1 − E),  α(E) = k^(1/γ)·(λE)^((γ−1)/γ)·(1 − E)^((1−γ)/γ)                       (10.67), (10.69)
  r·V_V = −c + (1−φ)α/[φa + (1−φ)α + λ + r]·(y − b);   entrada libre: r·V_V = 0            (10.66), (10.70)
  w = b + (a + λ + r)φ/[φa + (1−φ)α + λ + r]·(y − b)                                        (10.64)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

R = 0.01                                                  # tasa de descuento al mes (calibración ilustrativa, se declara en la ficha)


def _tasas(p, E):
    g, lE = p["gamma"], p["lam"] * E
    return lE / (1 - E), p["k"] ** (1 / g) * lE ** ((g - 1) / g) * (1 - E) ** ((1 - g) / g)


def _rvv(p, E):
    a, al = _tasas(p, E)
    f = p["phi"]
    return -p["c"] + (1 - f) * al / (f * a + (1 - f) * al + p["lam"] + R) * (p["y"] - p["b"])


def _empleo(p):
    lo, hi = 1e-9, 1 - 1e-9
    for _ in range(90):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _rvv(p, m) > 0 else (lo, m)
    return (lo + hi) / 2


def _salario(p, a, al):
    f, x = p["phi"], p["lam"] + R
    return p["b"] + (a + x) * f / (f * a + (1 - f) * al + x) * (p["y"] - p["b"])


def _vacantes(p, E):
    g = p["gamma"]
    return p["k"] ** (-1 / g) * (p["lam"] * E) ** (1 / g) * (1 - E) ** (-(1 - g) / g)


def _resultados(p):
    E = _empleo(p)
    a, al = _tasas(p, E)
    V = _vacantes(p, E)
    return {"empleo E": E, "tasa de desempleo": 100 * (1 - E), "vacantes V": V, "estrechez V/U": V / (1 - E), "probabilidad de hallar empleo al mes a": a,
            "probabilidad de llenar una vacante al mes α": al, "salario w": _salario(p, a, al), "ganancia de un empleo ocupado y − w − c": p["y"] - _salario(p, a, al) - p["c"],
            "duración media del desempleo": 1 / a}


def _curvas(p):
    E = _empleo(p)
    x = 1 - np.geomspace(1, 1e-5, 500)
    x = x[x > 1e-4]
    a, al = _tasas(p, E)
    return {"lineas": {"valor de una vacante $rV_V$": (x, _rvv(p, x), config.AZUL2), "entrada libre: $rV_V = 0$": (np.array([0.0, 1.0]), np.zeros(2), config.GRIS)},
            "equilibrio": (E, 0.0),
            "anotacion": f"desempleo {100 * (1 - E):.1f} %;  salario {_salario(p, a, al):.3f}\nextremos: y − (b + c) = {p['y'] - p['b'] - p['c']:.2f}  y  −c = {-p['c']:.2f}"}


def _ecuaciones_calibradas(p):
    E = _empleo(p)
    a, al = _tasas(p, E)
    f = p["phi"]
    return [f"$a = \\frac{{{p['lam']:.3f}\\cdot {E:.4f}}}{{{1 - E:.4f}}} = {a:.3f}, \\quad \\alpha = {al:.3f}$",
            f"$-{p['c']:.2f} + \\frac{{{1 - f:.2f}\\cdot {al:.3f}}}{{{f:.2f}\\cdot {a:.3f} + {1 - f:.2f}\\cdot {al:.3f} + {p['lam'] + R:.3f}}}\\cdot {p['y'] - p['b']:.2f} = 0$",
            f"$w = {p['b']:.2f} + {(_salario(p, a, al) - p['b']) / (p['y'] - p['b']):.3f}\\cdot {p['y'] - p['b']:.2f} = {_salario(p, a, al):.3f}$"]


_P0 = {"y": 1.0, "b": 0.4, "c": 0.3, "phi": 0.5, "lam": 0.03, "k": 0.5, "gamma": 0.5}


def _v_valores():
    """Las ecuaciones de valor (10.54)-(10.57) y el reparto (10.59), como sistema lineal: la vacante vale cero en el equilibrio."""
    rng, peor = np.random.default_rng(1), 0.0
    for _ in range(100):
        p = {"y": rng.uniform(.9, 1.5), "b": rng.uniform(0, .5), "c": rng.uniform(.1, .35), "phi": rng.uniform(.1, .9), "lam": rng.uniform(.01, .1),
             "k": rng.uniform(.2, 1), "gamma": rng.uniform(.3, .7)}
        E = _empleo(p)
        (a, al), l, f = _tasas(p, E), p["lam"], p["phi"]
        # incógnitas: VE, VU, VF, VV, w
        A = np.array([[R + l, -l, 0, 0, -1], [-a, R + a, 0, 0, 0], [0, 0, R + l, -l, 1], [0, 0, -al, R + al, 0], [1 - f, -(1 - f), -f, f, 0]], float)
        s = np.linalg.solve(A, np.array([0, p["b"], p["y"] - p["c"], -p["c"], 0]))
        peor = max(peor, abs(R * s[3]), abs(s[4] - _salario(p, a, al)))
    return peor < 1e-6, f"r·V_V y el salario de las ecuaciones de valor contra las fórmulas: error máximo {peor:.1e} en 100 casos"


def _v_flujos():
    """Se sigue el empleo mes a mes (en pasos cortos) con la función de emparejamiento hasta que se detiene."""
    E0 = _empleo(_P0)
    V, E = _vacantes(_P0, E0), 0.5
    for _ in range(40000):
        E += 0.02 * (_P0["k"] * (1 - E) ** (1 - _P0["gamma"]) * V ** _P0["gamma"] - _P0["lam"] * E)
    return abs(E - E0) < 1e-9, f"el empleo que sale de los flujos es {E:.6f}; el de la entrada libre, {E0:.6f}"


def _v_largo_plazo():
    """Si y, b y c crecen en la misma proporción, el empleo no cambia y el salario crece igual: lo que la obra pide a un buen modelo."""
    q = dict(_P0, y=1.7, b=0.68, c=0.51)
    a, b = _resultados(_P0), _resultados(q)
    return abs(a["empleo E"] - b["empleo E"]) < 1e-12 and abs(b["salario w"] / a["salario w"] - 1.7) < 1e-9, f"empleo {a['empleo E']:.6f} y {b['empleo E']:.6f}; salario por 1,7"


def _v_beveridge():
    """Al subir y con b y c fijos baja el desempleo y suben las vacantes (curva de Beveridge) y el salario sube más que y."""
    rs = [_resultados(dict(_P0, y=float(v))) for v in np.linspace(.9, 1.5, 25)]
    u, v, w = (np.array([r[k] for r in rs]) for k in ("tasa de desempleo", "vacantes V", "salario w"))
    cae = bool(np.all(np.diff(u) < 0) and np.all(np.diff(v) > 0))
    x = np.array([_rvv(_P0, e) for e in np.linspace(.001, .9999, 4000)])
    return cae and bool(np.all(np.diff(x) < 0)) and bool(np.all(np.diff(np.log(w)) > np.diff(np.log(np.linspace(.9, 1.5, 25))))), \
        f"desempleo de {u[0]:.1f} a {u[-1]:.1f} %; vacantes de {v[0]:.3f} a {v[-1]:.3f}; r·V_V decrece en E"


MODELO = Modelo(
    id="u41", nivel=11, nombre="Búsqueda y emparejamiento: el desempleo de equilibrio",
    xlabel="Empleo ($E$, fracción de los trabajadores)", ylabel="Valor de una vacante ($rV_V$)",
    parametros=[
        Parametro("y", _P0["y"], 0.9, 1.5, 0.05, "Producto de un empleo (y)", grupo="empleos", unidad="por mes",
                  definicion="lo que produce al mes un trabajador empleado; en la base, la unidad de medida"),
        Parametro("c", _P0["c"], 0.1, 0.38, 0.01, "Costo de mantener un empleo (c)", grupo="empleos", unidad="por mes",
                  definicion="costo al mes de un empleo, esté ocupado o vacante, sin contar el salario"),
        Parametro("b", _P0["b"], 0, 0.5, 0.02, "Ingreso del desempleado (b)", grupo="trabajadores", unidad="por mes",
                  definicion="lo que recibe al mes quien no trabaja, o lo que valora su tiempo libre"),
        Parametro("phi", _P0["phi"], 0.1, 0.9, 0.05, "Parte del trabajador (φ)", grupo="trabajadores", unidad="fracción",
                  definicion="fracción del excedente del emparejamiento que se lleva el trabajador al negociar"),
        Parametro("lam", _P0["lam"], 0.01, 0.1, 0.005, "Tasa de separación (λ)", grupo="emparejamiento", unidad="por mes",
                  definicion="fracción de los empleos que termina cada mes"),
        Parametro("k", _P0["k"], 0.2, 1, 0.05, "Eficacia del emparejamiento (k)", grupo="emparejamiento", unidad="sin unidad",
                  definicion="cuántos encuentros salen de los mismos desempleados y vacantes"),
        Parametro("gamma", _P0["gamma"], 0.3, 0.7, 0.05, "Peso de las vacantes (γ)", grupo="emparejamiento", unidad="sin unidad",
                  definicion="exponente de las vacantes en la función de emparejamiento"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué hay a la vez personas que buscan empleo y empleos sin cubrir, y de qué depende cuántas?",
        contexto="Diamond, Mortensen y Pissarides dejaron de suponer que trabajadores y empresas se encuentran en un mercado central: buscarse cuesta tiempo, y de ese "
                 "tiempo sale un desempleo que no desaparece aunque todos quieran trabajar al salario vigente.",
        autores="Pissarides (1985, 2000); Mortensen (1986); Mortensen y Pissarides (1994); exposición de Romer.",
        supuestos=["Trabajadores y empleos iguales; los trabajadores son neutrales al riesgo.", "Los encuentros tienen rendimientos constantes en desempleados y vacantes.",
                   "El salario reparte el excedente por negociación de Nash.", "Se pueden abrir vacantes libremente, pero mantenerlas cuesta.",
                   "Se mira el estado estacionario: entran al empleo tantos como salen."],
        variables=[("E, V, w", "empleo, vacantes y salario — endógenos"), ("a, α", "tasas con que se halla empleo y se llena una vacante — endógenas"),
                   ("y, b, c, φ, λ, k, γ", "producto, ingresos, costos, reparto y emparejamiento — exógenos")],
        ecuaciones=[Ecuacion("m(\\theta) = k\\,\\theta^{\\gamma}, \\quad \\theta = V/U", "función de emparejamiento", "la facilidad de hallar empleo depende de cuántas vacantes hay por desempleado",
                             Fuente(378, "489", 511, "function, they almost universally assume that it is Cobb-Douglas"), "(10.53)", relacion="literal"),
                    Ecuacion("a = \\frac{\\lambda E}{1 - E}", "tasa de hallar empleo", "en el estado estacionario se contrata a tantos como pierden el empleo",
                             Fuente(378, "491", 513, "of new matches per unit time must equal the number of jobs that end per"), "(10.67)", relacion="literal"),
                    Ecuacion("\\alpha = k^{1/\\gamma}\\,(\\lambda E)^{(\\gamma-1)/\\gamma}\\,(1 - E)^{(1-\\gamma)/\\gamma}", "tasa de llenar una vacante", "con más empleo, quedan pocos a quienes contratar",
                             Fuente(378, "491", 513, "To express α in terms of E"), "(10.69)", relacion="literal"),
                    Ecuacion("w = b + \\frac{(a + \\lambda + r)\\,\\varphi}{\\varphi a + (1-\\varphi)\\alpha + \\lambda + r}\\,(y - b)", "salario", "más alto cuanto más fácil es hallar empleo frente a llenar una vacante",
                             Fuente(378, "491", 513, "Solving this condition for w yields"), "(10.64)", relacion="literal"),
                    Ecuacion("r V_V = -c + \\frac{(1-\\varphi)\\,\\alpha}{\\varphi a + (1-\\varphi)\\alpha + \\lambda + r}\\,(y - b)", "valor de una vacante", "lo que se espera ganar al llenarla menos lo que cuesta mantenerla",
                             Fuente(378, "491", 513, "Substituting expression (10.64) for w into this equation and performing"), "(10.66)", relacion="literal"),
                    Ecuacion("r V_V = 0", "entrada libre", "se abren vacantes hasta que no dan nada: esto fija el empleo",
                             Fuente(378, "492", 514, "The equilibrium level of employment is determined by the intersection of"), "(10.70)", relacion="literal")],
        derivacion=["r V_E = w - \\lambda(V_E - V_U), \\quad r V_U = b + a(V_E - V_U) \\;\\Rightarrow\\; V_E - V_U = \\frac{w - b}{a + \\lambda + r}",
                    "r V_F = y - w - c - \\lambda(V_F - V_V), \\quad r V_V = -c + \\alpha(V_F - V_V) \\;\\Rightarrow\\; V_F - V_V = \\frac{y - w}{\\alpha + \\lambda + r}",
                    "V_E - V_U = \\frac{\\varphi}{1-\\varphi}(V_F - V_V) \\;\\Rightarrow\\; w",
                    "r V_V = -c + \\alpha\\,\\frac{y - w}{\\alpha + \\lambda + r} = 0 \\;\\Rightarrow\\; E"],
        intuicion="Encontrarse lleva tiempo, así que siempre hay quien busca. Las empresas abren vacantes mientras esperan ganar algo; cuantas más abren, más se tarda en llenar "
                  "cada una y más puede pedir el trabajador, hasta que abrir otra ya no compensa.",
        equilibrio="El empleo es donde el valor de una vacante corta al cero. La curva va de y − (b + c) cuando no hay empleo a −c cuando trabajan todos, y siempre decrece: "
                   "el corte es único.",
        limitaciones=["Los empleos son iguales y terminan a una tasa dada; la destrucción de empleo es exógena.",
                      "El salario responde mucho a la producción: el modelo predice cambios pequeños del empleo en el ciclo.",
                      "Solo se estudia el estado estacionario.",
                      "Calibración ilustrativa: y = 1 es la unidad; el 3 % de separaciones al mes es el que la obra da para la industria de Estados Unidos; b, c, φ, k, γ y la tasa "
                      "de descuento fija (r = 0,01 al mes) no son datos."],
        evolucion="El reparto del excedente es la solución de Nash (u22). Sin fricciones el salario iguala oferta y demanda (u39); con un solo empleador, monopsonio (u40).",
        fuentes=[Fuente(378, "487", 509, "The central feature of the model, however, is that there are search fric", "el modelo"),
                 Fuente(378, "492", 514, "The determination of equilibrium employment in the search and", "la figura del equilibrio"),
                 Fuente(378, "493", 515, "more than 3 percent of workers leave their jobs", "la tasa de separación mensual")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "492", 514, "The determination of equilibrium employment in the search and", "la curva r·V_V y su corte con cero"),
                                "FIGURE 10.6", "E en el horizontal y r·V_V en el vertical",
                                "la curva del valor de una vacante, de y − (b + c) a −c, y la entrada libre r·V_V = 0; el escenario de más producto es la figura 10.7")],
    ),
    escenarios=[
        Escenario("mas_producto", "cada empleo produce 10 % más (y = 1,1)", {"y": 1.1},
                  "La curva se desplaza hacia arriba: se abren más vacantes, sube el empleo y baja el desempleo. También sube el salario, más que el producto, y eso frena "
                  "la apertura de vacantes.",
                  cadena=["↑y", "↑ valor de una vacante", "↑V", "↑ empleo, ↓ desempleo", "↑a y ↓α", "↑w"],
                  fuente=Fuente(378, "495", 517, "this shifts the rVV locus up")),
        Escenario("mas_ingreso_sin_empleo", "el desempleado recibe 0,5 en vez de 0,4", {"b": 0.5},
                  "Baja el excedente que se reparte y sube el salario que hay que pagar: el valor de una vacante cae en toda la curva, se abren menos y hay más desempleo.",
                  cadena=["↑b", "↓ y − b", "↓ valor de una vacante", "↓V", "↑ desempleo"],
                  fuente=Fuente(378, "511", 533, "An increase in income when unemployed, b.")),
        Escenario("mas_parte_trabajador", "el trabajador se lleva el 70 % del excedente", {"phi": 0.7},
                  "La empresa espera ganar menos con cada contrato: abre menos vacantes. El salario sube poco porque el desempleado tiene peores alternativas.",
                  cadena=["↑φ", "↓ ganancia de la empresa", "↓ valor de una vacante", "↓V", "↑ desempleo", "↓a"],
                  fuente=Fuente(378, "511", 533, "An increase in workers’ bargaining power, φ.")),
        Escenario("crecimiento_largo_plazo", "y, b y c suben 20 % a la vez", {"y": 1.2, "b": 0.48, "c": 0.36},
                  "El empleo no cambia y el salario crece el mismo 20 %: el crecimiento de la productividad a largo plazo no altera el desempleo.",
                  cadena=["↑y, b y c en proporción", "r·V_V crece en proporción", "mismo corte con cero", "E igual", "↑w en 20 %"],
                  fuente=Fuente(378, "495", 517, "Thus the model implies that long-run productivity growth does")),
    ],
    verificaciones=[
        Verificacion("las ecuaciones de valor como sistema lineal", _v_valores),
        Verificacion("el empleo de los flujos, mes a mes", _v_flujos),
        Verificacion("crecimiento de largo plazo: el empleo no cambia", _v_largo_plazo),
        Verificacion("curva de Beveridge y respuesta del salario", _v_beveridge),
    ],
)
