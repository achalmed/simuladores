"""simuladores/mate/modelos/nivel_06/x08_sistemas_cramer.py — sistemas lineales, determinante y regla de Cramer (sección VI).

Si sube la demanda de petróleo, ¿qué pasa con el precio del gas? Modelo de mercado de dos artículos de Chiang (3.13'), ya con las
dos condiciones de equilibrio (demanda menos oferta de cada artículo igual a cero):
  c₁·P₁ + c₂·P₂ = −c₀          γ₁·P₁ + γ₂·P₂ = −γ₀
  |A| = c₁γ₂ − c₂γ₁,   P₁* = (c₂γ₀ − c₀γ₂)/|A|,   P₂* = (c₀γ₁ − c₁γ₀)/|A|     (Cramer)
c₁ y γ₂ (negativos) son el efecto del precio propio sobre el exceso de demanda; c₂ y γ₁, el del precio ajeno. El determinante
dice si hay una sola solución y cuánto se amplifica un choque al pasar de un mercado a otro. La base es el ejemplo (3.16).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cramer(A, d):
    """Solución de un sistema 2×2 por determinantes: (x₁, x₂, |A|)."""
    (a11, a12), (a21, a22) = A
    det = a11 * a22 - a21 * a12
    return (d[0] * a22 - d[1] * a12) / det, (a11 * d[1] - a21 * d[0]) / det, det


def _sistema(p):
    return ((p["c1"], p["c2"]), (p["g1"], p["g2"])), (-p["c0"], -p["g0"])


def _resultados(p):
    A, d = _sistema(p)
    p1, p2, det = _cramer(A, d)
    return {"precio P₁*": p1, "precio P₂*": p2, "determinante |A|": det, "P₁ en equilibrio parcial": -p["c0"] / p["c1"],
            "P₂ en equilibrio parcial": -p["g0"] / p["g2"], "efecto propio dP₁/dc₀": -p["g2"] / det,
            "efecto cruzado dP₂/dc₀": p["g1"] / det, "amplificación del efecto propio": p["c1"] * p["g2"] / det}


def _curvas(p):
    A, d = _sistema(p)
    p1, p2, det = _cramer(A, d)
    solo = (-p["c0"] / p["c1"], -p["g0"] / p["g2"])
    z2 = np.linspace(0, 1.7 * max(p2, solo[1]), 60)
    z1 = np.linspace(0, 1.7 * max(p1, solo[0]), 60)
    r1, r2 = (d[0] - p["c2"] * z2) / p["c1"], (d[1] - p["g1"] * z1) / p["g2"]
    return {"lineas": {"equilibrio del artículo 1": (np.where(r1 >= 0, r1, np.nan), z2, config.AZUL2),
                       "equilibrio del artículo 2": (z1, np.where(r2 >= 0, r2, np.nan), config.ROJO)},
            "equilibrio": (p1, p2), "puntos": [(solo[0], solo[1], "parcial")],
            "anotacion": (f"$|A| = {det:.2f}$\n$P_1^* = {p1:.3f}$,  $P_2^* = {p2:.3f}$\n"
                          f"$dP_2/dc_0 = {p['g1'] / det:.3f}$")}


def _ecuaciones_calibradas(p):
    A, d = _sistema(p)
    p1, p2, det = _cramer(A, d)
    return [f"${A[0][0]:.1f}\\,P_1 {A[0][1]:+.1f}\\,P_2 = {d[0]:.0f}$", f"${A[1][0]:.1f}\\,P_1 {A[1][1]:+.1f}\\,P_2 = {d[1]:.0f}$",
            f"$|A| = ({A[0][0]:.1f})({A[1][1]:.1f}) - ({A[1][0]:.1f})({A[0][1]:.1f}) = {det:.3f}$",
            f"$P_1^* = \\frac{{{d[0] * A[1][1] - d[1] * A[0][1]:.1f}}}{{{det:.3f}}} = {p1:.3f}, \\quad P_2^* = {p2:.3f}$"]


_P0 = {"c0": 12.0, "c1": -5.0, "c2": 1.0, "g0": 16.0, "g1": 1.0, "g2": -3.0}


def _v_linalg():
    """Cramer coincide con la eliminación de Gauss (numpy) en 2000 sistemas al azar."""
    rng, peor = np.random.default_rng(4), 0.0
    for _ in range(2000):
        A, d = rng.uniform(-5, 5, (2, 2)), rng.uniform(-9, 9, 2)
        if abs(np.linalg.det(A)) > 0.1:
            peor = max(peor, float(np.max(np.abs(np.array(_cramer(A, d)[:2]) - np.linalg.solve(A, d)))))
    return peor < 1e-9, f"diferencia máxima {peor:.1e}"


def _v_chiang_texto():
    """Chiang, ejemplo (3.16): P₁ = 52/14, P₂ = 92/14, Q₁ = 64/7 y Q₂ = 85/7, sustituyendo en demanda y en oferta."""
    p1, p2, det = _cramer(*_sistema(_P0))
    ok = np.allclose([p1, p2, det], [52 / 14, 92 / 14, 14]) and np.allclose([10 - 2 * p1 + p2, 15 + p1 - p2], [-2 + 3 * p1, -1 + 2 * p2])
    return ok and np.allclose([-2 + 3 * p1, -1 + 2 * p2], [64 / 7, 85 / 7]), \
        f"P₁ = {p1:.4f}, P₂ = {p2:.4f}; Q₁ = {-2 + 3 * p1:.4f}, Q₂ = {-1 + 2 * p2:.4f}"


def _v_chiang_ejercicio():
    """Chiang y Wainwright, ejercicio 3.4.3 (solucionario): P₁ = 57/17, P₂ = 59/17, Q₁ = 194/17, Q₂ = 143/17."""
    p1, p2, _d = _cramer(((-7, 1), (1, -5)), (-20, -14))
    ok = np.allclose([p1, p2, -2 + 4 * p1, -2 + 3 * p2], [57 / 17, 59 / 17, 194 / 17, 143 / 17])
    return ok, f"P₁ = {p1:.4f} = 57/17, P₂ = {p2:.4f} = 59/17"


def _v_sydsaeter():
    """Ejemplo 13.1.2 de Sydsæter et al.: 2x₁ + 4x₂ = 7, 2x₁ − 2x₂ = −2; x₁ = 1/2, x₂ = 3/2 y |A| = −12."""
    x1, x2, det = _cramer(((2, 4), (2, -2)), (7, -2))
    return np.allclose([x1, x2, det], [0.5, 1.5, -12]), f"x₁ = {x1}, x₂ = {x2}, |A| = {det}"


def _v_rondas():
    """Vaciar los mercados por turnos, como en Pindyck y Rubinfeld, converge al mismo par de precios que Cramer."""
    p1 = p2 = 0.0
    for _ in range(300):
        p1, p2 = (-_P0["c0"] - _P0["c2"] * p2) / _P0["c1"], (-_P0["g0"] - _P0["g1"] * p1) / _P0["g2"]
    s = _cramer(*_sistema(_P0))
    return abs(p1 - s[0]) + abs(p2 - s[1]) < 1e-12, f"por turnos ({p1:.4f}; {p2:.4f}) = Cramer ({s[0]:.4f}; {s[1]:.4f})"


def _v_singular():
    """Con |A| = 0 las rectas son paralelas: no hay solución, o hay infinitas si coinciden (rango de la matriz ampliada)."""
    A = np.array([[2.0, -4.0], [-1.0, 2.0]])
    rangos = [np.linalg.matrix_rank(np.column_stack([A, d])) for d in ([6.0, 5.0], [6.0, -3.0])]
    return abs(np.linalg.det(A)) < 1e-12 and rangos == [2, 1], f"|A| = 0; rangos de la ampliada {rangos}: sin solución e infinitas"


def _v_figura():
    """Figura 1.8: todo punto de cada recta cumple su ecuación de (3.13'), y el cruce es la única solución común."""
    (p1, p2, _c), (q1, q2, _c2) = _curvas(_P0)["lineas"].values()
    e = max(float(np.nanmax(np.abs(-5 * p1 + p2 + 12))), float(np.nanmax(np.abs(q1 - 3 * q2 + 16))))
    return e < 1e-9, f"desvío máximo de las dos rectas {e:.0e}"


MODELO = Modelo(
    id="x08", nivel=6, nombre="Sistemas lineales y Cramer: dos mercados que se contagian",
    xlabel="Precio del artículo 1 ($P_1$)", ylabel="Precio del artículo 2 ($P_2$)",
    parametros=[
        Parametro("c0", _P0["c0"], 10, 30, 1, "Demanda menos oferta autónomas c₀", grupo="artículo 1", unidad="unidades",
                  definicion="exceso de demanda del artículo 1 cuando los dos precios son cero"),
        Parametro("c1", _P0["c1"], -8, -3, 0.5, "Efecto del precio propio c₁", grupo="artículo 1", unidad="unidades por S/",
                  definicion="cuánto cambia el exceso de demanda del artículo 1 por cada sol de su precio"),
        Parametro("c2", _P0["c2"], -0.5, 2, 0.25, "Efecto del precio ajeno c₂", grupo="artículo 1", unidad="unidades por S/",
                  definicion="positivo si los artículos son sustitutos; negativo si son complementarios"),
        Parametro("g0", _P0["g0"], 10, 30, 1, "Demanda menos oferta autónomas γ₀", grupo="artículo 2", unidad="unidades",
                  definicion="exceso de demanda del artículo 2 cuando los dos precios son cero"),
        Parametro("g1", _P0["g1"], -0.5, 2, 0.25, "Efecto del precio ajeno γ₁", grupo="artículo 2", unidad="unidades por S/",
                  definicion="cuánto cambia el exceso de demanda del artículo 2 por cada sol del precio del 1"),
        Parametro("g2", _P0["g2"], -8, -2.5, 0.5, "Efecto del precio propio γ₂", grupo="artículo 2", unidad="unidades por S/",
                  definicion="cuánto cambia el exceso de demanda del artículo 2 por cada sol de su precio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si sube la demanda de petróleo, ¿cuánto sube el gas, y cuánto vuelve de ese aumento sobre el propio petróleo?",
        contexto="Walras (1874) describió la economía como un sistema de mercados, cada uno con su demanda y su oferta. Que el "
                 "sistema tenga una sola solución no lo decide el número de ecuaciones sino el determinante, el de la regla de Cramer.",
        autores="Cramer (1704-1752) la regla; Walras (1874) el equilibrio de varios mercados; Chiang, el modelo de dos artículos.",
        supuestos=["Demandas y ofertas lineales.", "Los dos mercados se vacían a la vez.",
                   "El efecto propio domina: c₁γ₂ > c₂γ₁ en todo el rango de los deslizadores."],
        variables=[("P₁, P₂", "precios — endógenos"), ("c₀, c₁, c₂", "exceso de demanda del artículo 1 — exógenos"),
                   ("γ₀, γ₁, γ₂", "exceso de demanda del artículo 2 — exógenos")],
        ecuaciones=[Ecuacion(r"c_1 P_1 + c_2 P_2 = -c_0, \quad \gamma_1 P_1 + \gamma_2 P_2 = -\gamma_0", "equilibrio de los dos mercados",
                             "exceso de demanda nulo en cada artículo",
                             Fuente(632, "42", 63, "Entonces, después de pasar los términos"), "s. n.", relacion="literal"),
                    Ecuacion(r"|A| = a_{11} a_{22} - a_{21} a_{12}", "determinante",
                             "cero si las dos rectas son paralelas; cuanto menor, mayor el contagio",
                             Fuente(9818, "496", 515, "is called the “determinant” of the matrix A"), "(13.1.3)", relacion="literal",
                             notacion="a₁₁, a₁₂ → c₁, c₂; a₂₁, a₂₂ → γ₁, γ₂"),
                    Ecuacion(r"x_1 = \frac{b_1 a_{22} - b_2 a_{12}}{a_{11} a_{22} - a_{21} a_{12}}, \quad x_2 = \frac{b_2 a_{11} - b_1 a_{21}}{a_{11} a_{22} - a_{21} a_{12}}", "solución por determinantes",
                             "se sustituye la columna de la incógnita por los términos independientes",
                             Fuente(9818, "496", 515, "has a unique solution given by"), "(13.1.2)", relacion="literal",
                             notacion="x₁, x₂ → P₁, P₂; b₁, b₂ → −c₀, −γ₀")],
        derivacion=[r"P_2 = -(c_0 + c_1 P_1)/c_2",
                    r"\gamma_1 P_1 - \frac{\gamma_2}{c_2}\,(c_0 + c_1 P_1) = -\gamma_0",
                    r"P_1^* = \frac{c_2 \gamma_0 - c_0 \gamma_2}{c_1 \gamma_2 - c_2 \gamma_1}, \quad P_2^* = \frac{c_0 \gamma_1 - c_1 \gamma_0}{c_1 \gamma_2 - c_2 \gamma_1}",
                    r"\frac{dP_2^*}{dc_0} = \frac{\gamma_1}{|A|}"],
        intuicion="Cada recta dice qué precio vacía su mercado según el otro. Si los bienes son sustitutos, las dos suben: un "
                  "choque en el primero encarece el segundo, que a su vez empuja al primero, y así en rondas cada vez menores. El "
                  "determinante resume la suma de todas.",
        equilibrio="El cruce de las dos rectas. «Parcial» es el par de precios que saldría mirando cada mercado por separado.",
        limitaciones=["Calibración ilustrativa: la base es el ejemplo numérico de Chiang.",
                      "El análisis es estático: dice a dónde llegan los precios, no por qué camino.",
                      "Con muchos mercados Cramer es mala forma de calcular: se usa la eliminación de Gauss."],
        evolucion="Con n sectores que se compran entre sí es el modelo de Leontief (x09). IS-LM (m10) es un sistema 2×2 y su "
                  "multiplicador, un cociente de determinantes; si las curvas no son rectas, la misma cuenta se hace con el jacobiano (x11).",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "11", 31, "Two equations, two unknowns, unique solution"), "Figure 1.8",
                                ejes="la obra: las dos incógnitas x e y; aquí: los dos precios (Chiang, p. 43: «en el plano P₁P₂»)",
                                como="las dos rectas, una por ecuación, y su cruce; se añade el punto de equilibrio parcial, que sale de "
                                     "anular c₂ y γ₁")],
        fuentes=[Fuente(632, "43", 64, "ecuaciones se pueden graficar en el plano coordenado", "el modelo de dos artículos y su gráfica"),
                 Fuente(9818, "496", 515, "system (13.1.1) has a unique solution", "el determinante decide si hay solución única"),
                 Fuente(9818, "497", 516, "This is a special case of a result referred to as Cramer", "regla de Cramer"),
                 Fuente(634, "11", 13, "Substitution into the given demand or supply function yields",
                        "el ejercicio 3.4.3 de dos mercados")],
    ),
    escenarios=[
        Escenario("ejercicio", "el ejercicio 3.4.3: c₀ = 20, c₁ = −7, γ₀ = 14, γ₂ = −5", {"c0": 20.0, "c1": -7.0, "g0": 14.0, "g2": -5.0},
                  "Otro par de mercados sustitutos: el determinante es 34 y los precios 57/17 y 59/17.",
                  cadena=["otros coeficientes", "|A| = 34", "P₁ = 57/17", "P₂ = 59/17"],
                  fuente=Fuente(634, "11", 13, "Substitution into the given demand or supply function yields")),
        Escenario("mas_demanda", "sube la demanda autónoma del artículo 1 (c₀ = 20)", {"c0": 20.0},
                  "Sube el precio del primero y, por contagio, también el del segundo, que empuja otra vez al primero.",
                  cadena=["↑c₀", "recta 1 hacia la derecha", "↑P₁", "↑ demanda del 2 (sustitutos)", "↑P₂", "↑P₁ otra vez"],
                  fuente=Fuente(727, "676", 712, "La subida del precio del gas natural")),
        Escenario("complementos", "los artículos pasan a ser complementarios (c₂ = γ₁ = −0,5)", {"c2": -0.5, "g1": -0.5},
                  "Las rectas cambian de pendiente: los dos precios quedan por debajo de los de equilibrio parcial, que ahora "
                  "sobrestima.",
                  cadena=["c₂, γ₁ < 0", "las dos rectas decrecen", "↓P₁, ↓P₂", "el equilibrio parcial sobrestima"],
                  fuente=Fuente(727, "678", 714, "los bienes en cuestión son complementarios")),
        Escenario("independientes", "ningún mercado afecta al otro (c₂ = γ₁ = 0)", {"c2": 0.0, "g1": 0.0},
                  "Las rectas son una vertical y una horizontal: el equilibrio general coincide con el parcial.",
                  cadena=["c₂ = γ₁ = 0", "|A| = c₁γ₂", "sin efectos de retroalimentación", "amplificación = 1"],
                  fuente=Fuente(727, "676", 712, "suponemos que la actividad de un mercado afecta")),
    ],
    verificaciones=[
        Verificacion("Cramer = eliminación de Gauss en 2000 sistemas", _v_linalg),
        Verificacion("Chiang, ejemplo (3.16): precios y cantidades", _v_chiang_texto),
        Verificacion("Chiang y Wainwright, ejercicio 3.4.3", _v_chiang_ejercicio),
        Verificacion("Sydsæter et al., ejemplo 13.1.2", _v_sydsaeter),
        Verificacion("el ajuste por turnos da Cramer", _v_rondas),
        Verificacion("determinante cero: ninguna o infinitas soluciones", _v_singular),
        Verificacion("la figura: cada recta cumple su ecuación", _v_figura),
    ],
)
