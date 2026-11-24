"""simuladores/micro/modelos/nivel_13/u47_heckscher_ohlin.py — Heckscher-Ohlin: Stolper-Samuelson y Rybczynski (sección XIII).

Ejemplo numérico de Krugman, Obstfeld y Melitz, 5.1 (coeficientes fijos), con las condiciones de equilibrio de Feenstra, capítulo 1:
  recursos         aKT·QT + aKA·QA ≤ K,   aLT·QT + aLA·QA ≤ L                                 (5.1), (5.2)
  beneficio cero   PT = w·aLT + r·aKT,    PA = w·aLA + r·aKA  (PA = 1)                        (1.7)
Con los dos bienes en producción, los precios fijan w y r (Stolper-Samuelson) y las dotaciones fijan QT y QA (Rybczynski).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cruce(a11, a12, b1, a21, a22, b2):
    det = a11 * a22 - a12 * a21
    return None if abs(det) < 1e-12 else ((b1 * a22 - b2 * a12) / det, (a11 * b2 - a21 * b1) / det)


def _produccion(p):
    """(QT, QA) que más vale a los precios dados: el mejor vértice de la frontera."""
    kt, ka, lt, la, K, L = p["aKT"], p["aKA"], p["aLT"], p["aLA"], p["K"], p["L"]
    v = [(min(K / kt, L / lt), 0.0), (0.0, min(K / ka, L / la))]
    c = _cruce(kt, ka, K, lt, la, L)
    if c and c[0] >= -1e-9 and c[1] >= -1e-9:
        v.insert(0, c)
    return max(v, key=lambda q: p["PT"] * q[0] + q[1] + 1e-9 * (q is v[0]))


def _factores(p):
    """(w, r): los menores precios de los factores que no dejan beneficio en ningún bien (el dual del problema anterior)."""
    kt, ka, lt, la = p["aKT"], p["aKA"], p["aLT"], p["aLA"]
    v = [(0.0, max(p["PT"] / kt, 1 / ka)), (max(p["PT"] / lt, 1 / la), 0.0)]
    c = _cruce(lt, kt, p["PT"], la, ka, 1.0)
    if c and c[0] >= -1e-12 and c[1] >= -1e-12:
        v.insert(0, c)
    return min(v, key=lambda f: f[0] * p["L"] + f[1] * p["K"] - 1e-9 * (f is v[0]))


def _resultados(p):
    (qt, qa), (w, r) = _produccion(p), _factores(p)
    return {"producción de tela": qt, "producción de alimentos": qa, "salario w": w, "renta del capital r": r, "salario en tela": w / p["PT"],
            "renta del capital en tela": r / p["PT"], "trabajo por unidad de capital en la tela": p["aLT"] / p["aKT"],
            "trabajo por unidad de capital en los alimentos": p["aLA"] / p["aKA"], "trabajo por unidad de capital en el país": p["L"] / p["K"]}


def _curvas(p):
    qt, qa = _produccion(p)
    xK, yK, xL, yL = p["K"] / p["aKT"], p["K"] / p["aKA"], p["L"] / p["aLT"], p["L"] / p["aLA"]
    x = np.linspace(0, min(xK, xL), 400)
    f = np.minimum(yK * (1 - x / xK), yL * (1 - x / xL))
    v = p["PT"] * qt + qa
    xv = np.linspace(0, min(v / p["PT"], max(xK, xL)), 2)
    w, r = _factores(p)
    return {"lineas": {"restricción de trabajo": (np.array([0, xL]), np.array([yL, 0]), config.AZUL2), "restricción de capital": (np.array([0, xK]), np.array([yK, 0]), config.ROJO),
                       "frontera de posibilidades de producción": (x, f, config.VERDE), "valor de la producción": (xv, v - p["PT"] * xv, config.GRIS)},
            "equilibrio": (qt, qa),
            "anotacion": f"w = {w:.3f},  r = {r:.3f}\nen tela: w/P = {w / p['PT']:.3f},  r/P = {r / p['PT']:.3f}"}


def _ecuaciones_calibradas(p):
    (qt, qa), (w, r) = _produccion(p), _factores(p)
    return [f"${p['aKT']:.1f}\\,Q_T + {p['aKA']:.1f}\\,Q_A \\leq {p['K']:.0f}, \\qquad {p['aLT']:.1f}\\,Q_T + {p['aLA']:.1f}\\,Q_A \\leq {p['L']:.0f}$",
            f"${p['PT']:.2f} \\leq {p['aLT']:.1f}\\,w + {p['aKT']:.1f}\\,r, \\qquad 1 \\leq {p['aLA']:.1f}\\,w + {p['aKA']:.1f}\\,r$",
            f"$Q_T = {qt:.1f}, \\; Q_A = {qa:.1f}, \\; w = {w:.3f}, \\; r = {r:.3f}$"]


_P0 = {"PT": 1.0, "K": 3000.0, "L": 2000.0, "aKT": 2.0, "aLT": 2.0, "aKA": 3.0, "aLA": 1.0}          # el ejemplo de la figura 5.1; PT/PA = 1 ilustrativo


def _v_krugman():
    """Las cifras de la figura 5.1: punto 3 en (750, 500) con 1500 y 500 horas-hombre; puntos 1 y 2; costos de oportunidad 2/3 y 2."""
    q = _produccion(_P0)
    ok = abs(q[0] - 750) < 1e-9 and abs(q[1] - 500) < 1e-9 and _produccion(dict(_P0, PT=.6)) == (0.0, 1000.0) and _produccion(dict(_P0, PT=2.1)) == (1000.0, 0.0)
    cambia = [_produccion(dict(_P0, PT=v))[0] for v in (2 / 3 - 1e-6, 2 / 3 + 1e-6, 2 - 1e-6, 2 + 1e-6)]
    return ok and np.allclose(cambia, [0, 750, 750, 1000]), "produce (750, 500) entre los precios 2/3 y 2; solo alimentos por debajo y solo tela por encima"


def _v_dual():
    """El valor de la producción es igual al pago a los factores y ninguna combinación de una malla vale más, en 200 economías."""
    rng, peor, gana = np.random.default_rng(12), 0.0, -9.0
    for _ in range(200):
        p = {"PT": rng.uniform(.5, 2.2), "K": rng.uniform(1500, 4500), "L": rng.uniform(1000, 2800), **{k: rng.uniform(.5, 4) for k in ("aKT", "aLT", "aKA", "aLA")}}
        (qt, qa), (w, r) = _produccion(p), _factores(p)
        v = p["PT"] * qt + qa
        peor = max(peor, abs(v - w * p["L"] - r * p["K"]) / v)
        x = np.linspace(0, min(p["K"] / p["aKT"], p["L"] / p["aLT"]), 2001)
        y = np.minimum((p["K"] - p["aKT"] * x) / p["aKA"], (p["L"] - p["aLT"] * x) / p["aLA"])
        gana = max(gana, float(np.max(p["PT"] * x + y) / v - 1))
    return peor < 1e-9 and gana < 1e-9, f"PT·QT + QA = wL + rK (error {peor:.1e}); mejor punto de la malla: {gana:.1e}"


def _v_stolper():
    """El teorema: si sube PT, ŵ > P̂T > 0 > r̂; el salario real sube y la renta real baja en los dos bienes."""
    a, ok = _resultados(_P0), True
    for d in (0.02, 0.1, 0.3, 0.6):
        b = _resultados(dict(_P0, PT=1 + d))
        ok = ok and b["salario w"] / a["salario w"] - 1 > d > 0 > b["renta del capital r"] / a["renta del capital r"] - 1
        ok = ok and b["salario en tela"] > a["salario en tela"] and b["renta del capital en tela"] < a["renta del capital en tela"]
    b = _resultados(dict(_P0, PT=1.1))
    return ok, f"PT + 10 %: w {100 * (b['salario w'] / a['salario w'] - 1):+.0f} %, r {100 * (b['renta del capital r'] / a['renta del capital r'] - 1):+.0f} %"


def _v_rybczynski():
    """El teorema: si sube L, Q̂T > L̂ > 0 > Q̂A y los precios de los factores no cambian; con K, al revés. Contra la fórmula (1.17)."""
    a, b, c = _resultados(_P0), _resultados(dict(_P0, L=2200.0)), _resultados(dict(_P0, K=3300.0))
    lLT, lKT = 2 * 750 / 2000, 2 * 750 / 3000                         # partes del trabajo y del capital que usa la tela
    ok = abs(b["producción de tela"] / 750 - 1 - (1 - lKT) / (lLT - lKT) * .1) < 1e-9 and abs(b["producción de alimentos"] / 500 - 1 + lKT / (lLT - lKT) * .1) < 1e-9
    ok = ok and c["producción de alimentos"] > 550 and c["producción de tela"] < 750 and abs(b["salario w"] - a["salario w"]) < 1e-12
    return ok, f"L + 10 %: tela {100 * (b['producción de tela'] / 750 - 1):+.0f} %, alimentos {100 * (b['producción de alimentos'] / 500 - 1):+.0f} %; w igual"


MODELO = Modelo(
    id="u47", nivel=13, nombre="Heckscher-Ohlin: Stolper-Samuelson y Rybczynski",
    xlabel="Cantidad de tela ($Q_T$)", ylabel="Cantidad de alimentos ($Q_A$)",
    parametros=[
        Parametro("PT", _P0["PT"], 0.5, 2.2, 0.05, "Precio relativo de la tela (P_T/P_A)", grupo="mercado", unidad="alimentos por metro",
                  definicion="cuántas unidades de alimentos vale un metro de tela"),
        Parametro("L", _P0["L"], 1000, 2800, 100, "Dotación de trabajo (L)", grupo="dotaciones", unidad="horas-hombre", definicion="trabajo disponible en el país"),
        Parametro("K", _P0["K"], 1500, 4500, 100, "Dotación de capital (K)", grupo="dotaciones", unidad="horas-máquina", definicion="capital disponible en el país"),
        Parametro("aLT", _P0["aLT"], 0.5, 4, 0.5, "Trabajo por metro de tela", grupo="tecnología", unidad="horas-hombre", definicion="trabajo que requiere un metro de tela"),
        Parametro("aKT", _P0["aKT"], 0.5, 4, 0.5, "Capital por metro de tela", grupo="tecnología", unidad="horas-máquina", definicion="capital que requiere un metro de tela"),
        Parametro("aLA", _P0["aLA"], 0.5, 4, 0.5, "Trabajo por unidad de alimentos", grupo="tecnología", unidad="horas-hombre", definicion="trabajo que requiere una unidad de alimentos"),
        Parametro("aKA", _P0["aKA"], 0.5, 4, 0.5, "Capital por unidad de alimentos", grupo="tecnología", unidad="horas-máquina", definicion="capital que requiere una unidad de alimentos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si un país tiene mucho trabajo, ¿qué produce y quién gana cuando sube el precio de lo que produce?",
        contexto="Heckscher (1919) y Ohlin (1933) explicaron el comercio por las diferencias de recursos. Stolper y Samuelson (1941) mostraron quién gana y quién pierde con un "
                 "cambio de precios, y Rybczynski (1955), qué le pasa a la producción cuando crece un recurso.",
        autores="Heckscher (1919); Ohlin (1933); Stolper y Samuelson (1941); Rybczynski (1955); exposición de Krugman, Obstfeld y Melitz y de Feenstra.",
        supuestos=["Dos bienes y dos factores que se mueven entre los dos sectores.", "Cada unidad de producto requiere cantidades fijas de trabajo y de capital.",
                   "Competencia perfecta: ningún bien que se produce deja beneficio.", "País pequeño: los precios de los bienes vienen dados."],
        variables=[("Q_T, Q_A", "producción de tela y de alimentos — endógenas"), ("w, r", "salario y renta del capital — endógenos"),
                   ("P_T, L, K, a", "precio relativo, dotaciones y requisitos de factores — exógenos")],
        ecuaciones=[Ecuacion("a_{KT}\\,Q_T + a_{KA}\\,Q_A \\leq K", "restricción de capital", "el capital que usan los dos bienes no pasa del que hay",
                             Fuente(200, "83", 115, "Esta es la restricción de recursos en el caso del capital"), "(5.1)", relacion="literal"),
                    Ecuacion("a_{LT}\\,Q_T + a_{LA}\\,Q_A \\leq L", "restricción de trabajo", "lo mismo para el trabajo",
                             Fuente(200, "83", 115, "la restricción del trabajo"), "(5.2)", relacion="literal"),
                    Ecuacion("P_T = w\\,a_{LT} + r\\,a_{KT}, \\quad P_A = w\\,a_{LA} + r\\,a_{KA}", "beneficio cero", "con los dos bienes en producción, los precios fijan w y r",
                             Fuente(1728, "1‑11", 14, "The first set of equilibrium conditions for the two-by-two economy is that profits equal"), "(1.7)", relacion="algebra",
                             pasos="en p_i = c_i(w, r) se pone c_i(w, r) = w·a_iL + r·a_iK, de la hoja anterior, con los requisitos fijos del ejemplo",
                             notacion="p₁, p₂ → P_T, P_A"),
                    Ecuacion("\\hat w > \\hat P_T > \\hat P_A > \\hat r", "Stolper-Samuelson", "el precio de un factor cambia más que el del bien que lo usa con intensidad",
                             Fuente(1728, "1‑26", 29, "implies that"), "(1.13)", relacion="literal", notacion="p̂₁, p̂₂ → P̂_T, P̂_A"),
                    Ecuacion("\\hat Q_T = \\frac{\\lambda_{KA}}{\\lambda}\\,\\hat L > \\hat L > 0, \\quad \\hat Q_A = -\\frac{\\lambda_{KT}}{\\lambda}\\,\\hat L < 0", "Rybczynski",
                             "más trabajo sube en mayor proporción el bien que lo usa y baja el otro",
                             Fuente(1728, "1‑30", 33, "we see that the output of the labor-intensive industry 1 expands"), "(1.17)", relacion="literal",
                             notacion="y₁, y₂ → Q_T, Q_A; λ₂ₖ, λ₁ₖ → λ_KA, λ_KT; el signo menos de la segunda es el que exige su «< 0»; λ = λ_LT − λ_KT")],
        derivacion=["2Q_T + 3Q_A = 3000, \\; 2Q_T + Q_A = 2000 \\;\\Rightarrow\\; Q_A = 500, \\; Q_T = 750",
                    "\\frac{a_{KT}}{a_{KA}} < \\frac{P_T}{P_A} < \\frac{a_{LT}}{a_{LA}}: \\; \\mathrm{se\\ producen\\ los\\ dos\\ (entre\\ 2/3\\ y\\ 2)}",
                    "2w + 2r = P_T, \\; w + 3r = P_A \\;\\Rightarrow\\; w = \\frac{3P_T - 2P_A}{4}, \\; r = \\frac{2P_A - P_T}{4}",
                    "\\mathrm{w\\ y\\ r\\ no\\ dependen\\ de\\ L\\ ni\\ K;\\ Q_T\\ y\\ Q_A\\ no\\ dependen\\ de\\ P_T\\ dentro\\ de\\ ese\\ rango}"],
        intuicion="Al subir el precio de la tela, para que los alimentos sigan sin perder ni ganar tiene que abaratarse el capital que tanto usan; y entonces el salario ha de subir más que "
                  "la tela. Al haber más trabajo, para ocuparlo hay que sacar capital de los alimentos: crece la tela y los alimentos se encogen.",
        equilibrio="La producción es el vértice de la frontera que toca la recta de valor más alta. En el quiebre se emplean todos los recursos y los dos factores se pagan; fuera de "
                   "él sobra uno y su precio es cero.",
        limitaciones=["Los requisitos son fijos: con sustitución la frontera es curva y los teoremas siguen valiendo.",
                      "Los precios vienen dados: no se ve cómo se forman en el comercio entre dos países.",
                      "La evidencia sobre qué factores exporta cada país es mixta.",
                      "Las dotaciones y los requisitos son los del ejemplo de la obra; el precio relativo 1 de la base es una calibración ilustrativa, dentro del rango en que se "
                      "producen los dos bienes."],
        evolucion="Con un solo factor y productividades distintas es la ventaja comparativa (u01). Un arancel cambia el precio relativo interno (u04). Cuánto comercian dos países "
                  "según su tamaño y su distancia: la ecuación de gravedad (u48).",
        fuentes=[Fuente(200, "83", 115, "la producción de un metro de tela requiere una com", "el ejemplo numérico"),
                 Fuente(1728, "1‑26", 29, "An increase in the relative price of a good will increase the real return", "el teorema de Stolper y Samuelson"),
                 Fuente(1728, "1‑30", 33, "An increase in a factor endowment will increase output of the industry", "el teorema de Rybczynski")],
        graficos=[FuenteGrafica("reproduce", Fuente(200, "84", 116, "La frontera de posibilidades de producción sin sustitución de factores", "las dos restricciones, la frontera y el punto 3"),
                                "Figura 5.1", "Q_T en el horizontal y Q_A en el vertical",
                                "las dos restricciones de recursos, la frontera (la menor de las dos) y el punto 3; se añade la recta de valor de la producción a los precios dados")],
    ),
    escenarios=[
        Escenario("sube_precio_tela", "la tela se encarece 30 % (P_T = 1,3)", {"PT": 1.3},
                  "Se produce lo mismo, pero el salario casi se duplica y la renta del capital cae: los trabajadores pueden comprar más de los dos bienes y los dueños del capital, menos.",
                  cadena=["↑P_T", "la tela usa mucho trabajo", "↑w más que P_T", "↓r para que los alimentos no pierdan", "↑ salario real, ↓ renta real del capital"],
                  fuente=Fuente(1728, "1‑26", 29, "the wage increases by more than the price of good")),
        Escenario("mas_trabajo", "la dotación de trabajo crece 20 % (L = 2400)", {"L": 2400.0},
                  "La producción de tela crece 40 % y la de alimentos cae 40 %, sin que cambien el salario ni la renta: la frontera se mueve hacia la tela.",
                  cadena=["↑L", "hay que ocupar el trabajo nuevo", "el capital sale de los alimentos", "↑Q_T más que L", "↓Q_A", "w y r iguales"],
                  fuente=Fuente(200, "89", 121, "y un aumento de la producción de tela desde")),
        Escenario("mas_capital", "la dotación de capital crece 20 % (K = 3600)", {"K": 3600.0},
                  "Ahora la expansión va hacia los alimentos: crecen 60 % y la tela cae 20 %.",
                  cadena=["↑K", "los alimentos usan mucho capital", "↑Q_A más que K", "el trabajo sale de la tela", "↓Q_T"],
                  fuente=Fuente(200, "90", 122, "tal la amplía de forma desproporcionada en la dirección de la producción de alimentos")),
    ],
    verificaciones=[
        Verificacion("las cifras de la figura 5.1", _v_krugman),
        Verificacion("valor de la producción = pago a los factores (200 economías)", _v_dual),
        Verificacion("Stolper-Samuelson", _v_stolper),
        Verificacion("Rybczynski, contra la fórmula de Feenstra", _v_rybczynski),
    ],
)
