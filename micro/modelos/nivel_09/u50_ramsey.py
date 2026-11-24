"""simuladores/micro/modelos/nivel_09/u50_ramsey.py — imposición óptima: la regla de Ramsey (sección IX).

Church y Ware, 25.2 (ejercicio 25.1, tabla 25.1): dos bienes de demanda independiente Q_i = k_i·p_i^(−ε_i) y costo marginal 1.
Hay que reunir R cargando los precios por encima del costo (un impuesto por unidad, p_i − 1):
  regla de Ramsey   (p_i − 1)/p_i · ε_i = λ  ⇒  p_i = ε_i/(ε_i − λ)      λ se halla de  Σ(p_i − 1)·Q_i = R
  alternativa       el mismo precio en los dos que reúna R
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _q(k, e, pr):
    return k * pr ** (-e)


def _bienes(p):
    return ((p["k1"], p["e1"]), (p["k2"], p["e2"]))


def _recauda(p, p1, p2):
    (k1, e1), (k2, e2) = _bienes(p)
    return (p1 - 1) * _q(k1, e1, p1) + (p2 - 1) * _q(k2, e2, p2)


def _precios(p, lam):
    return p["e1"] / (p["e1"] - lam), p["e2"] / (p["e2"] - lam)


def _ramsey(p):
    """(λ, p1, p2); si ni con λ = 1 —la mayor recaudación posible— se reúne R, se queda en λ = 1."""
    lo, hi = 0.0, 1.0
    if _recauda(p, *_precios(p, 1.0)) <= p["R"]:
        return (1.0, *_precios(p, 1.0))
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _recauda(p, *_precios(p, m)) < p["R"] else (lo, m)
    return ((lo + hi) / 2, *_precios(p, (lo + hi) / 2))


def _uniforme(p):
    """Menor precio común que reúne R, o el que más reúne si no alcanza."""
    x = 1 + np.linspace(0, 1, 1201) ** 2 * 11
    r = _recauda(p, x, x)
    j = int(np.argmax(r >= p["R"])) if np.any(r >= p["R"]) else 0
    if j == 0:
        return float(x[int(np.argmax(r))])
    lo, hi = float(x[j - 1]), float(x[j])
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _recauda(p, m, m) < p["R"] else (lo, m)
    return (lo + hi) / 2


def _bruto(k, e, pr):
    """Lo que vale el consumo para los consumidores: excedente más lo que pagan (el «total surplus» de la tabla 25.1)."""
    return k * pr ** (1 - e) / (e - 1) + pr * _q(k, e, pr)


def _perdida(p, p1, p2):
    (k1, e1), (k2, e2) = _bienes(p)

    def neto(k, e, pr):
        return _bruto(k, e, pr) - _q(k, e, pr)
    return neto(k1, e1, 1.0) - neto(k1, e1, p1) + neto(k2, e2, 1.0) - neto(k2, e2, p2)


def _resultados(p):
    lam, p1, p2 = _ramsey(p)
    u = _uniforme(p)
    (k1, e1), (k2, e2) = _bienes(p)
    return {"número de Ramsey λ": lam, "precio del bien 1": p1, "precio del bien 2": p2, "cantidad del bien 1": _q(k1, e1, p1), "cantidad del bien 2": _q(k2, e2, p2),
            "recaudación": float(_recauda(p, p1, p2)), "precio común que recauda lo mismo": u, "pérdida de eficiencia con Ramsey": _perdida(p, p1, p2),
            "pérdida de eficiencia con un precio común": _perdida(p, u, u)}


def _curvas(p):
    lam, p1, p2 = _ramsey(p)
    u = _uniforme(p)
    (k1, e1), (k2, e2) = _bienes(p)
    tope = 1 + 1.35 * (max(p1, p2, u) - 1)
    pr = np.linspace(1 - 0.25 * (tope - 1), tope, 300)
    x = np.array([0.0, 1.02 * max(k1, k2)])
    return {"lineas": {"demanda del bien 1": (_q(k1, e1, pr), pr, config.AZUL2), "demanda del bien 2": (_q(k2, e2, pr), pr, config.ROJO),
                       "costo marginal MC": (x, np.ones(2), config.GRIS), "precio común": (x, np.full(2, u), config.VERDE)},
            "puntos": [(_q(k1, e1, p1), p1, "Ramsey 1"), (_q(k2, e2, p2), p2, "Ramsey 2")],
            "anotacion": f"pérdida: {_perdida(p, p1, p2):.2f} con Ramsey, {_perdida(p, u, u):.2f} con precio común"
            + ("" if _recauda(p, p1, p2) > p["R"] - 1e-6 else f"\nlo más que se puede reunir es {_recauda(p, p1, p2):.2f}")}


def _ecuaciones_calibradas(p):
    lam, p1, p2 = _ramsey(p)
    return [f"$Q_1 = {p['k1']:.0f}\\,p_1^{{-{p['e1']:.1f}}}, \\qquad Q_2 = {p['k2']:.0f}\\,p_2^{{-{p['e2']:.1f}}}$",
            f"$p_1 = \\frac{{{p['e1']:.1f}}}{{{p['e1']:.1f} - {lam:.4f}}} = {p1:.4f}, \\qquad p_2 = \\frac{{{p['e2']:.1f}}}{{{p['e2']:.1f} - {lam:.4f}}} = {p2:.4f}$",
            f"$\\sum (p_i - 1)\\,Q_i = {_recauda(p, p1, p2):.3f}$"]


_P0 = {"R": 3.0, "e1": 6.0, "e2": 1.1, "k1": 20.0, "k2": 20.0}                                # ejercicio 25.1 de Church y Ware


def _v_tabla():
    """La tabla 25.1: λ, precios, cantidades y valor para los consumidores, con Ramsey y con precio común."""
    r = _resultados(_P0)
    u = r["precio común que recauda lo mismo"]
    v = [r["número de Ramsey λ"], r["precio del bien 1"], r["precio del bien 2"], u, r["cantidad del bien 1"], r["cantidad del bien 2"], _q(20, 6, u), _q(20, 1.1, u),
         _bruto(20, 6, r["precio del bien 1"]), _bruto(20, 1.1, r["precio del bien 2"]), _bruto(20, 6, u), _bruto(20, 1.1, u)]
    t = [.1437, 1.0245, 1.1502, 1.1033, 17.293, 17.146, 11.087, 17.950, 21.261, 216.94, 14.68, 217.85]
    peor = max(abs(a / b - 1) for a, b in zip(v, t))
    return peor < 1e-3, f"doce cifras de la obra; diferencia relativa máxima {peor:.1e}"


def _v_optimo():
    """Entre todas las parejas de precios de una malla que reúnen R, la de Ramsey pierde menos, en 12 casos."""
    rng, peor = np.random.default_rng(17), 9.0
    for _ in range(12):
        p = dict(_P0, e1=rng.uniform(1.3, 8), e2=rng.uniform(1.3, 8), k1=rng.uniform(15, 40), k2=rng.uniform(15, 40), R=rng.uniform(.3, 1))
        lam, a, b = _ramsey(p)
        if lam >= 1:
            continue
        x = np.linspace(1, 1 + 3 * (max(a, b) - 1), 801)
        P1, P2 = np.meshgrid(x, x)
        ok = _recauda(p, P1, P2) >= p["R"] - 1e-9
        peor = min(peor, float(np.min(np.where(ok, _perdida(p, P1, P2), 9e9))) - _perdida(p, a, b))
    return -1e-7 < peor < 0.1, f"lo que la mejor pareja de la malla pierde de más: al menos {peor:.1e}"


def _v_regla():
    """Cada precio cumple (p − 1)/p·ε = λ y el bien menos elástico lleva el mayor recargo, en 200 casos; λ = 1 es el monopolio."""
    rng, peor, ok = np.random.default_rng(18), 0.0, True
    for _ in range(200):
        p = dict(_P0, e1=rng.uniform(1.1, 8), e2=rng.uniform(1.1, 8), R=rng.uniform(.5, 4))
        lam, a, b = _ramsey(p)
        peor = max(peor, abs((a - 1) / a * p["e1"] - lam), abs((b - 1) / b * p["e2"] - lam))
        ok = ok and ((a > b) == (p["e1"] < p["e2"]))
    x = np.linspace(1, 3, 200001)
    mono = x[int(np.argmax((x - 1) * x ** -6.0))]
    return ok and peor < 1e-9 and abs(mono - _precios(_P0, 1.0)[0]) < 2e-5, f"error máximo de la regla {peor:.1e}; con λ = 1, p1 = {mono:.4f} (monopolio)"


def _v_triangulo():
    """Con impuestos pequeños la pérdida es el triángulo ½·ε·t²·p·q de Barrantes (9.3), con t la tasa sobre el precio."""
    peor = 0.0
    for e in (1.5, 3.0, 6.0):
        t = 1e-3
        exacta = _perdida(dict(_P0, e1=e, k2=1e-12), 1 + t, 1.0)
        peor = max(peor, abs(exacta / (.5 * e * t ** 2 * 20) - 1))
    return peor < 0.01, f"diferencia relativa con un impuesto del 0,1 %: {peor:.1e}"


MODELO = Modelo(
    id="u50", nivel=9, nombre="Imposición óptima: la regla de Ramsey",
    xlabel="Cantidad ($Q$)", ylabel="Precio ($P$)",
    parametros=[
        Parametro("R", _P0["R"], 0.5, 4, 0.1, "Lo que hay que recaudar (R)", grupo="Estado", unidad="unidades monetarias", definicion="suma que deben reunir los recargos sobre los dos bienes"),
        Parametro("e1", _P0["e1"], 1.1, 8, 0.1, "Elasticidad del bien 1 (ε₁)", grupo="demandas", unidad="sin unidad", definicion="caída porcentual de la cantidad por cada 1 % que sube el precio"),
        Parametro("e2", _P0["e2"], 1.1, 8, 0.1, "Elasticidad del bien 2 (ε₂)", grupo="demandas", unidad="sin unidad", definicion="caída porcentual de la cantidad por cada 1 % que sube el precio"),
        Parametro("k1", _P0["k1"], 10, 40, 1, "Tamaño del mercado 1 (k₁)", grupo="demandas", unidad="cantidad al costo", definicion="cantidad del bien 1 que se compra a un precio igual al costo"),
        Parametro("k2", _P0["k2"], 10, 40, 1, "Tamaño del mercado 2 (k₂)", grupo="demandas", unidad="cantidad al costo", definicion="cantidad del bien 2 que se compra a un precio igual al costo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si hay que recaudar cierta suma con impuestos sobre los bienes, ¿cuáles conviene gravar más?",
        contexto="Ramsey (1927) demostró que, para perder lo menos posible, los impuestos deben subir los precios en proporción inversa a la elasticidad. La misma cuenta da los precios "
                 "de una empresa regulada que tiene que cubrir sus costos.",
        autores="Ramsey (1927); exposición de Church y Ware.",
        supuestos=["Dos bienes con demandas independientes y elasticidad constante.", "Costo marginal constante, igual a 1 en los dos: el impuesto por unidad es p − 1.",
                   "Hay que reunir una suma fija y no se puede hacer con un impuesto de suma fija.", "No importa quién paga: solo la eficiencia."],
        variables=[("p₁, p₂, λ", "precios con impuesto y número de Ramsey — endógenos"), ("R", "recaudación necesaria — exógena"), ("ε₁, ε₂, k₁, k₂", "elasticidades y tamaños — exógenos")],
        ecuaciones=[Ecuacion("Q_i = k_i\\,p_i^{-\\varepsilon_i}", "demanda", "elasticidad constante: cada 1 % más de precio quita ε_i % de la cantidad",
                             Fuente(1772, "791", 824, "The demand function for both products 1 and 2 has a constant elasticity"), "s. n.", relacion="literal"),
                    Ecuacion("\\frac{p_1 - c}{p_1}\\,\\varepsilon_1 = \\frac{p_2 - c}{p_2}\\,\\varepsilon_2 = \\lambda", "regla de Ramsey", "el recargo de cada bien, por su elasticidad, es el mismo en todos",
                             Fuente(1772, "790", 823, "demands are independent.7 In this case the Ramsey pricing rule is given by"), "(25.1)", relacion="literal",
                             notacion="mc₁, mc₂ → c; ε₁₁, ε₂₂ → ε₁, ε₂"),
                    Ecuacion("p_i = \\frac{\\varepsilon_i}{\\varepsilon_i - \\lambda}", "precios", "con costo 1: más alto cuanto menos elástica es la demanda",
                             Fuente(1772, "792", 825, "the Ramsey prices as a function of the Ramsey number are"), "s. n.", relacion="algebra",
                             pasos="p₁ = 6/(6 − λ) y p₂ = 1,1/(1,1 − λ) de la obra: se escribe ε_i en el lugar de 6 y 1,1"),
                    Ecuacion("(p_1 - 1)\\,Q_1 + (p_2 - 1)\\,Q_2 = R", "recaudación", "fija λ, es decir, el nivel general de los recargos",
                             Fuente(1772, "791", 824, "We can find the Ramsey prices using (25.1) and the zero-profit constraint"), "(25.2)", relacion="algebra",
                             pasos="en (25.2) igualada a cero, (25.3): p₁Q₁ + p₂Q₂ − Q₁ − Q₂ = 3; R es el 3, que en la obra son los costos fijos de la empresa y aquí la suma que necesita el Estado"),
                    Ecuacion("w = \\tfrac{1}{2}\\,\\eta\\,t^2\\,p\\,q", "pérdida de eficiencia", "el triángulo crece con la elasticidad y con el cuadrado de la tasa",
                             Fuente(1140, "78", 84, "se minimiza cuando se grava con tasas mayores a los bienes inelásticos"), "(9.3)", relacion="literal", notacion="η_d → η")],
        derivacion=["\\max_{p_1, p_2}\\; \\sum_i \\left[\\int_{p_i}^{\\infty} Q_i\\,dp + (p_i - 1)\\,Q_i\\right] \\;\\mathrm{sujeto\\ a}\\; \\sum_i (p_i - 1)\\,Q_i = R",
                    "(1 + \\mu)(p_i - 1)\\,Q_i' + \\mu\\,Q_i = 0 \\;\\Rightarrow\\; \\frac{p_i - 1}{p_i}\\,\\varepsilon_i = \\frac{\\mu}{1 + \\mu} = \\lambda",
                    "\\frac{p_i - 1}{p_i} = \\frac{\\lambda}{\\varepsilon_i} \\;\\Rightarrow\\; p_i = \\frac{\\varepsilon_i}{\\varepsilon_i - \\lambda}"],
        intuicion="Un impuesto hace daño por lo que se deja de comprar. Donde la gente apenas cambia lo que compra, el impuesto recauda casi sin hacer daño; donde huye del bien, hace mucho "
                  "daño y recauda poco. Por eso conviene cargar lo inelástico.",
        equilibrio="Los dos puntos marcados son los precios de Ramsey: tienen el mismo número λ. Con λ = 0 se paga el costo; con λ = 1 se cobra lo que cobraría un monopolio y no se puede "
                   "recaudar más.",
        limitaciones=["No hay equidad: lo inelástico suele ser lo que más pesa en el gasto de los hogares pobres.",
                      "Demandas independientes: con sustitutos y complementarios la regla usa otras elasticidades.",
                      "Se supone que se conocen las elasticidades.",
                      "La base es el ejercicio de la obra, de una empresa regulada; su tabla 25.1 llama excedente total a lo que el consumo vale para los consumidores, sin restar costos."],
        evolucion="Quién paga un impuesto y cuánto se pierde en un solo mercado: u02. Un monopolio regulado con un solo producto: u14.",
        fuentes=[Fuente(1772, "790", 823, "implies that products with relatively inelastic demands will have greater mark-ups", "la regla de la elasticidad inversa"),
                 Fuente(1772, "788", 821, "was the first to demonstrate that an efficient set of excise, or commodity, taxes", "que es la regla de los impuestos"),
                 Fuente(1140, "78", 84, "esta regla no toma en cuenta ningún criterio", "lo que la regla deja fuera")],
        graficos=[FuenteGrafica("reproduce", Fuente(1772, "791", 824, "Understanding Ramsey Pricing", "los dos mercados"),
                                "Figure 25.3", "cantidad en el horizontal y precio en el vertical",
                                "las dos demandas —en la obra, una en cada panel—, el costo marginal y el mismo precio por encima de él en los dos mercados; se añaden los dos precios de Ramsey del ejercicio 25.1")],
    ),
    escenarios=[
        Escenario("misma_elasticidad", "los dos bienes igual de elásticos (ε = 3)", {"e1": 3.0, "e2": 3.0},
                  "Con la misma elasticidad conviene el mismo recargo en los dos: los precios de Ramsey y el precio común coinciden, y la pérdida también.",
                  cadena=["ε₁ = ε₂", "mismo recargo en los dos", "el precio común ya es óptimo", "las dos pérdidas son iguales"],
                  fuente=Fuente(1772, "790", 823, "the elasticities of demand determine relative prices")),
        Escenario("menos_recaudacion", "basta con recaudar la mitad (R = 1,5)", {"R": 1.5},
                  "Bajan los dos recargos, pero la proporción entre ellos la siguen fijando las elasticidades.",
                  cadena=["↓R", "↓λ", "↓ los dos recargos", "↓ pérdida de eficiencia más que en proporción"],
                  fuente=Fuente(1772, "790", 823, "The magnitude of the Ramsey number determines the overall level of prices")),
        Escenario("mas_elastico", "el bien 2 se vuelve más elástico (ε₂ = 3)", {"e2": 3.0},
                  "El bien 2 ya no se puede cargar tanto: su recargo frente al del 1 baja, sube λ y con él el precio del bien 1.",
                  cadena=["↑ε₂", "gravar el bien 2 hace más daño", "↑λ", "↑p₁", "↑ pérdida de eficiencia"],
                  fuente=Fuente(1772, "790", 823, "implies that products with relatively inelastic demands will have greater mark-ups")),
    ],
    verificaciones=[
        Verificacion("la tabla 25.1 de Church y Ware", _v_tabla),
        Verificacion("Ramsey pierde menos que cualquier otra pareja (malla)", _v_optimo),
        Verificacion("la regla y sus límites (200 casos)", _v_regla),
        Verificacion("el triángulo de la pérdida", _v_triangulo),
    ],
)
