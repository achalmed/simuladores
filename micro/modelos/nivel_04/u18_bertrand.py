"""simuladores/micro/modelos/nivel_04/u18_bertrand.py — competencia en precios con producto diferenciado (sección IV).

Modelo de Coloma (2002, pp. 48-50), inspirado en Singh y Vives (1984): p_i = a − b(q_i + λ·q_j), con 0 ≤ λ < 1 el grado
de semejanza de las dos variedades y costo c igual para las dos. Cada empresa elige su precio:
  p_i = [(1 − λ)a + c + λ·p_j]/2      equilibrio:  p = [(1 − λ)a + c]/(2 − λ)
λ = 0 son dos monopolios; λ → 1 lleva el precio al costo marginal (la paradoja de Bertrand). Compara con Cournot.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p, pi, pj):
    g = p["lam"]
    return (p["a"] * (1 - g) - pi + g * pj) / (p["b"] * (1 - g ** 2))


def _respuesta(p, pj):
    return ((1 - p["lam"]) * p["a"] + p["c"] + p["lam"] * pj) / 2


def _precio(p):
    return ((1 - p["lam"]) * p["a"] + p["c"]) / (2 - p["lam"])


def _precio_cournot(p):
    return (p["a"] + (1 + p["lam"]) * p["c"]) / (2 + p["lam"])


def _resultados(p):
    pr = _precio(p)
    q = _demanda(p, pr, pr)
    ec = 2 * p["a"] * q - p["b"] * (q ** 2 + p["lam"] * q * q) - 2 * pr * q      # excedente de Coloma con q1 = q2
    return {"precio de Bertrand": pr, "precio si compitieran en cantidades (Cournot)": _precio_cournot(p), "cantidad de cada empresa": q,
            "beneficio de cada empresa": (pr - p["c"]) * q, "margen p − c": pr - p["c"], "excedente del consumidor": ec,
            "elasticidad cruzada en el equilibrio": p["lam"] * pr / ((1 - p["lam"]) * (p["a"] - pr))}


def _curvas(p):
    """Figura 8.16 de Church y Ware: R1, R2, la diagonal, B (equilibrio), C (costo) y M (monopolio conjunto)."""
    pr, pm = _precio(p), (p["a"] + p["c"]) / 2
    x = np.linspace(0, 1.06 * pm, 2)
    r = np.array([_respuesta(p, v) for v in x])
    return {"lineas": {"$R_2(p_1)$": (x, r, config.ROJO), "$R_1(p_2)$": (r, x, config.AZUL2), "precios iguales": (x, x, config.GRIS)},
            "puntos": [(p["c"], p["c"], "C: costo"), (pm, pm, "M: monopolio")], "equilibrio": (pr, pr),
            "anotacion": f"$\\lambda = {p['lam']:.2f}$:  margen $= {pr - p['c']:.2f}$"}


def _ecuaciones_calibradas(p):
    g, k = p["lam"], (1 - p["lam"]) * p["a"]
    return [f"$p_1 = {p['a']:.0f} - {p['b']:.2f}\\,(q_1 + {g:.2f}\\,q_2)$",
            f"$q_1 = \\frac{{{k:.1f} - p_1 + {g:.2f}\\,p_2}}{{{p['b'] * (1 - g ** 2):.3f}}}$",
            f"$p_1 = \\frac{{{k + p['c']:.1f} + {g:.2f}\\,p_2}}{{2}}$",
            f"$p^* = \\frac{{{k + p['c']:.1f}}}{{{2 - g:.2f}}} = {_precio(p):.2f}$"]


_P0 = {"lam": 0.6, "a": 100.0, "b": 1.0, "c": 20.0}


def _v_equilibrio():
    peor = max(abs(_precio(dict(_P0, lam=g)) - _respuesta(dict(_P0, lam=g), _precio(dict(_P0, lam=g)))) for g in (0.0, 0.3, 0.6, 0.95))
    return peor < 1e-9, f"p* está en las dos mejores respuestas para cuatro λ (error {peor:.1e})"


def _v_nash():
    pr = _precio(_P0)
    m = np.linspace(0, 100, 100001)
    g = float(np.max((m - 20) * np.clip(_demanda(_P0, m, pr), 0, None)) - (pr - 20) * _demanda(_P0, pr, pr))
    return g < 1e-4, f"ganancia máxima de cambiar de precio: {g:.1e}"


def _v_coloma():
    """Los resultados de Coloma (p. 50): q y B de equilibrio, y los dos casos extremos."""
    r, g = _resultados(_P0), 0.6
    q = (1 - g) * 80 / ((2 - g) * (1 - g ** 2))
    b = ((1 - g) * 80) ** 2 / ((2 - g) ** 2 * (1 - g ** 2))
    cero, uno = _resultados(dict(_P0, lam=0.0)), _resultados(dict(_P0, lam=0.999999))
    ok = abs(r["cantidad de cada empresa"] - q) < 1e-9 and abs(r["beneficio de cada empresa"] - b) < 1e-9
    ok &= abs(cero["precio de Bertrand"] - 60) < 1e-9 and abs(uno["precio de Bertrand"] - 20) < 1e-3 and abs(uno["cantidad de cada empresa"] - 40) < 1e-2
    return ok, "q y B de equilibrio; λ = 0 da (a+c)/2 y λ → 1 da p = c y q = (a−c)/2b"


def _v_cournot_mayor():
    ok = all(_precio_cournot(dict(_P0, lam=g)) > _precio(dict(_P0, lam=g)) for g in (0.1, 0.4, 0.7, 0.95))
    return ok and abs(_precio_cournot(dict(_P0, lam=0.0)) - 60) < 1e-9, "precio de Cournot > precio de Bertrand para λ > 0; coinciden en λ = 0"


def _v_elasticidad():
    """Elasticidad cruzada por derivada numérica: la expresión correcta lleva (a − c) en el denominador."""
    pr, h = _precio(_P0), 1e-5
    num = (_demanda(_P0, pr, pr + h) - _demanda(_P0, pr, pr - h)) / (2 * h) * pr / _demanda(_P0, pr, pr)
    g = 0.6
    return abs(num - g / (1 - g) * ((1 - g) * 100 + 20) / 80) < 1e-6, f"η = {num:.4f} = λ/(1−λ)·[(1−λ)a + c]/(a − c)"


MODELO = Modelo(
    id="u18", nivel=4, nombre="Bertrand: competir en precios, de dos monopolios a la paradoja",
    xlabel="Precio de la empresa 1 ($p_1$)", ylabel="Precio de la empresa 2 ($p_2$)",
    parametros=[
        Parametro("lam", _P0["lam"], 0.0, 0.95, 0.05, "Semejanza de las variedades λ", grupo="producto",
                  definicion="0 si las variedades son completamente distintas; 1 si son idénticas"),
        Parametro("a", _P0["a"], 60, 150, 5, "Disposición máxima a pagar a", grupo="demanda", unidad="S/", definicion="ordenada de la demanda inversa de cada variedad"),
        Parametro("b", _P0["b"], 0.5, 2.0, 0.1, "Pendiente de la demanda b", grupo="demanda", unidad="S/ por unidad", definicion="cuánto cae el precio por cada unidad más"),
        Parametro("c", _P0["c"], 0, 40, 1, "Costo marginal c", grupo="costos", unidad="S/", definicion="costo de una unidad más, igual para las dos empresas"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos empresas compiten en precios, ¿bastan dos para llegar al costo marginal, y qué las salva de eso?",
        contexto="Con producto homogéneo, competir en precios lleva al costo marginal aunque haya solo dos empresas: es la paradoja "
                 "de Bertrand. La diferenciación del producto es una de las dos variantes que dan Church y Ware (la otra es la capacidad limitada).",
        autores="Bertrand (1883); Singh y Vives (1984), en la exposición de Coloma (2002).",
        supuestos=["Dos variedades con demanda lineal y simétrica; λ mide su semejanza.", "Costo marginal constante e igual.", "Precios elegidos a la vez, una sola vez.", "Calibración ilustrativa."],
        variables=[("p_i, q_i, B_i", "precio, cantidad y beneficio de cada empresa — endógenas"), ("λ, a, b, c", "semejanza, demanda y costo — exógenas")],
        ecuaciones=[
            Ecuacion("p_1 = a - b\\,(q_1 + \\lambda\\,q_2)", "precio de demanda",
                     "λ dice cuánto baja mi precio cuando la otra vende más",
                     Fuente(1771, "49", 50, "Esta función de excedente de los consumidores genera las siguientes"), "s. n.", relacion="literal"),
            Ecuacion("q_1 = \\frac{a(1-\\lambda) - p_1 + \\lambda\\,p_2}{b\\,(1-\\lambda^2)}", "función de demanda",
                     "la anterior, despejada: vendo más si la otra encarece",
                     Fuente(1771, "49", 50, "que pueden a su vez escribirse como funciones de demanda"), "s. n.", relacion="literal"),
            Ecuacion("p_1 = \\frac{(1-\\lambda)\\,a + c + \\lambda\\,p_2}{2}", "mejor respuesta en precios",
                     "crece con el precio ajeno",
                     Fuente(1771, "49", 50, "en precios, las condiciones de primer orden pasan a ser"), "s. n.", relacion="literal"),
            Ecuacion("p^* = \\frac{(1-\\lambda)\\,a + c}{2-\\lambda}", "equilibrio", "el cruce de las dos respuestas",
                     Fuente(1771, "50", 51, "dándose en equilibrio que"), "s. n.", relacion="literal")],
        derivacion=["B_1 = (p_1 - c)\\,q_1", "\\frac{\\partial B_1}{\\partial p_1} = \\frac{a(1-\\lambda) - p_1 + \\lambda p_2}{b(1-\\lambda^2)} - \\frac{p_1 - c}{b(1-\\lambda^2)} = 0",
                    "p_1 = \\frac{(1-\\lambda)\\,a + c + \\lambda\\,p_2}{2}", "p_1 = p_2 \\;\\Rightarrow\\; p^* = \\frac{(1-\\lambda)\\,a + c}{2-\\lambda}"],
        intuicion="Con variedades muy distintas cada empresa se comporta como monopolista de la suya. Cuanto más parecidas, más fácil es que los "
                  "compradores se pasen a la otra y menos margen se puede sostener.",
        equilibrio="El cruce de R1 y R2 (el punto B de la figura 8.16), donde las dos empresas están en su mejor respuesta.",
        limitaciones=["λ = 1 exacto queda fuera del rango: la demanda directa no existe ahí; el precio tiende al costo marginal.",
                      "Coloma (p. 50) imprime (a + c) en el denominador de la elasticidad cruzada de Bertrand; la derivada numérica da (a − c), que es lo que se usa aquí.",
                      "Sin restricciones de capacidad."],
        evolucion="u17 es competir en cantidades; u20, la tentación de rebajar cuando el juego se repite.",
        fuentes=[Fuente(1772, "257", 290, "two firms are sufficient for the", "la paradoja de Bertrand con producto homogéneo"),
                 Fuente(1771, "50", 51, "precios de equilibrio bajo el supuesto de Cournot son mayores", "Bertrand frente a Cournot para todo λ > 0")],
        graficos=[FuenteGrafica("reproduce", Fuente(1772, "261", 294, "The Nash equilibrium to this Bertrand game is at point B in Figure 8.16", "R1, R2, B, C y M"),
                                "Figure 8.16", "p1 en el horizontal y p2 en el vertical", "R1 y R2 (con las ecuaciones de Coloma), la diagonal, B, el costo C y el monopolio conjunto M")],
        referencias=["Singh y Vives (1984): citado a través de Coloma (2002, p. 48); la obra misma no está en la biblioteca"],
    ),
    escenarios=[
        Escenario("casi_iguales", "las variedades se vuelven casi idénticas (λ = 0,95)", {"lam": 0.95},
                  "Al tender λ a uno, el precio tiende a igualarse con el costo marginal y los beneficios se vuelven nulos.",
                  cadena=["↑λ", "↑ elasticidad cruzada", "cada una rebaja a la otra", "↓p hacia c", "↓ beneficio"],
                  fuente=Fuente(1771, "50", 51, "el precio tiende a igualarse con el costo marginal")),
        Escenario("independientes", "las variedades son completamente distintas (λ = 0)", {"lam": 0.0},
                  "Las elasticidades cruzadas son nulas: cada empresa es monopolista de su variedad y no tiene en cuenta a la otra; Bertrand y Cournot coinciden.",
                  cadena=["λ = 0", "elasticidad cruzada nula", "respuestas que no dependen del rival", "p = (a+c)/2", "dos monopolios"],
                  fuente=Fuente(1771, "50", 51, "comportarse como un monopolista de su variedad")),
    ],
    verificaciones=[Verificacion("p* está en las dos mejores respuestas", _v_equilibrio), Verificacion("equilibrio de Nash en precios (búsqueda en malla)", _v_nash),
                    Verificacion("resultados y casos extremos de Coloma", _v_coloma), Verificacion("Cournot > Bertrand para λ > 0", _v_cournot_mayor),
                    Verificacion("elasticidad cruzada por derivada numérica", _v_elasticidad)],
)
