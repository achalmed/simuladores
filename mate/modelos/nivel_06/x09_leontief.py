"""simuladores/mate/modelos/nivel_06/x09_leontief.py — insumo-producto de Leontief (sección VI).

¿Cuánto debe producir cada sector para que, pagados los insumos que se venden unos a otros, quede la demanda final d?
  x = A·x + d   ⇒   (I − A)·x = d   ⇒   x = (I − A)⁻¹ d = (I + A + A² + …)·d
Hawkins-Simon (dos sectores): 1 − a₁₁ > 0 y |I − A| > 0. Si falla, ningún plan de producción no negativo atiende una demanda
positiva: cada unidad gasta, directa o indirectamente, más de una unidad de sí misma. La línea verde son las rondas: la
demanda, los insumos de la demanda, los insumos de esos insumos…
Reúne: inversa de Leontief, multiplicadores de producción, condición de Hawkins-Simon, serie de potencias.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _matriz(p):
    return np.array([[p["a11"], p["a12"]], [p["a21"], p["a22"]]])


def _viable(A):
    """Hawkins-Simon: todos los menores principales dominantes de I − A son positivos (con un margen numérico)."""
    B = np.eye(len(A)) - A
    return all(np.linalg.det(B[:k, :k]) > 1e-3 for k in range(1, len(A) + 1))


def _radio(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def _rondas(A, d, n):
    """Producción acumulada tras cada ronda de insumos: d, d + Ad, d + Ad + A²d…"""
    x, paso, filas = d.copy(), d.copy(), [d.copy()]
    for _ in range(n):
        paso = A @ paso
        x = x + paso
        filas.append(x.copy())
    return np.array(filas)


def _resultados(p):
    A, d = _matriz(p), np.array([p["d1"], p["d2"]])
    ok = _viable(A)
    L = np.linalg.inv(np.eye(2) - A) if ok else np.zeros((2, 2))
    x = L @ d
    return {"producción del sector 1": x[0], "producción del sector 2": x[1], "¿economía viable? (1 sí, 0 no)": float(ok),
            "determinante |I − A|": float((1 - A[0, 0]) * (1 - A[1, 1]) - A[0, 1] * A[1, 0]),
            "valor propio mayor de A": _radio(A), "multiplicador del sector 1": L[:, 0].sum(),
            "multiplicador del sector 2": L[:, 1].sum(), "insumos por cada sol de demanda final": max(0.0, (x.sum() - d.sum()) / d.sum())}


def _curvas(p):
    A, d = _matriz(p), np.array([p["d1"], p["d2"]])
    ok = _viable(A)
    x = np.linalg.solve(np.eye(2) - A, d) if ok else np.zeros(2)
    tope = np.maximum(1.5 * x, 4 * d)
    z1, z2 = np.linspace(0, tope[0], 80), np.linspace(0, tope[1], 80)
    h1, h2 = (d[0] + A[0, 1] * z2) / (1 - A[0, 0]), (d[1] + A[1, 0] * z1) / (1 - A[1, 1])
    h1, h2 = np.where(h1 <= 1.1 * tope[0], h1, np.nan), np.where(h2 <= 1.1 * tope[1], h2, np.nan)
    ron = _rondas(A, d, 40)
    dentro = (ron[:, 0] <= tope[0]) & (ron[:, 1] <= tope[1])
    datos = {"lineas": {"balance del sector 1": (h1, z2, config.AZUL2), "balance del sector 2": (z1, h2, config.ROJO),
                        "rondas $d + Ad + A^2 d + \\ldots$": (ron[dentro, 0], ron[dentro, 1], config.VERDE)},
             "puntos": [(d[0], d[1], "demanda final")],
             "anotacion": (f"$|I - A| = {(1 - A[0, 0]) * (1 - A[1, 1]) - A[0, 1] * A[1, 0]:.3f}$\n"
                           f"valor propio mayor ${_radio(A):.2f}$\n"
                           + ("viable (Hawkins-Simon)" if ok else "no viable: las rondas no acaban"))}
    if ok:
        datos["equilibrio"] = (float(x[0]), float(x[1]))
    return datos


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    return [f"${1 - p['a11']:.2f}\\,x_1 - {p['a12']:.2f}\\,x_2 = {p['d1']:.0f}$", f"$-{p['a21']:.2f}\\,x_1 + {1 - p['a22']:.2f}\\,x_2 = {p['d2']:.0f}$",
            f"$1 - a_{{11}} = {1 - p['a11']:.2f}, \\quad |I - A| = {r['determinante |I − A|']:.3f}$",
            f"$x_1 = {r['producción del sector 1']:.1f}, \\quad x_2 = {r['producción del sector 2']:.1f}$" if _viable(_matriz(p))
            else "no viable: ninguna producción no negativa atiende la demanda"]


_P0 = {"a11": 0.2, "a12": 0.3, "a21": 0.4, "a22": 0.1, "d1": 120.0, "d2": 90.0}


def _v_sydsaeter():
    """Ejercicio 13.9.5 de Sydsæter et al.: tres sectores, demanda (85, 95, 20) y producción (150, 200, 100)."""
    A = np.array([[0.1, 0.2, 0.1], [0.3, 0.2, 0.2], [0.2, 0.2, 0.1]])
    x = np.linalg.solve(np.eye(3) - A, [85, 95, 20])
    return np.allclose(x, [150, 200, 100]), f"x = ({x[0]:.1f}; {x[1]:.1f}; {x[2]:.1f})"


def _v_chiang():
    """Chiang y Wainwright, ejercicio 5.7.3: menores 0,90 y 0,60; producción 3333⅓ y 4000 para la demanda (1000, 2000)."""
    p = {"a11": 0.1, "a12": 0.5, "a21": 0.6, "a22": 0.0, "d1": 1000.0, "d2": 2000.0}
    r = _resultados(p)
    return abs(r["determinante |I − A|"] - 0.6) < 1e-12 and abs(r["producción del sector 1"] - 10000 / 3) < 1e-9 \
        and abs(r["producción del sector 2"] - 4000) < 1e-9, \
        f"|I − A| = {r['determinante |I − A|']:.2f}; x = ({r['producción del sector 1']:.1f}; {r['producción del sector 2']:.1f})"


def _v_serie():
    """La suma de las rondas I + A + A² + … converge a la inversa de Leontief."""
    A, d = _matriz(_P0), np.array([_P0["d1"], _P0["d2"]])
    dif = float(np.max(np.abs(_rondas(A, d, 200)[-1] - np.linalg.solve(np.eye(2) - A, d))))
    return dif < 1e-8, f"200 rondas frente a la inversa: diferencia {dif:.1e}"


def _v_hawkins():
    """Hawkins-Simon equivale a producción no negativa y a un valor propio mayor que 1 en módulo menor que 1."""
    rng, malos, n = np.random.default_rng(9), 0, 0
    for _ in range(5000):
        A = rng.uniform(0, 1, (2, 2)) * rng.uniform(0.3, 1.2)
        if abs(_radio(A) - 1) < 5e-3:
            continue
        n += 1
        x = np.linalg.solve(np.eye(2) - A, [1.0, 1.0])
        malos += not (_viable(A) == (_radio(A) < 1) == bool(np.all(x >= 0)))
    return malos == 0, f"{malos} discrepancias en {n} economías"


def _v_balance():
    """Producción total = insumos + demanda final en cada sector, y el multiplicador cuenta la demanda de 1 sol."""
    A, d = _matriz(_P0), np.array([120.0, 90.0])
    x = np.linalg.solve(np.eye(2) - A, d)
    m = np.linalg.solve(np.eye(2) - A, [1.0, 0.0]).sum()
    r = _resultados(_P0)
    return np.allclose(x, A @ x + d) and abs(m - r["multiplicador del sector 1"]) < 1e-12 and np.allclose(x, [225, 200]), \
        f"x = ({x[0]:.0f}; {x[1]:.0f}) cumple el balance; multiplicador {m:.4f}"


def _v_figura():
    """Las dos rectas cumplen (13.9.4) y cada ronda es A por la anterior más la demanda final."""
    (a1, a2, _c), (b1, b2, _c2), (r1, r2, _c3) = _curvas(_P0)["lineas"].values()
    A, d = _matriz(_P0), np.array([_P0["d1"], _P0["d2"]])
    e = max(float(np.nanmax(np.abs((1 - A[0, 0]) * a1 - A[0, 1] * a2 - d[0]))), float(np.nanmax(np.abs(-A[1, 0] * b1 + (1 - A[1, 1]) * b2 - d[1]))))
    R = np.column_stack([r1, r2])
    er = float(np.max(np.abs(R[1:] - (R[:-1] @ A.T + d))))
    return e < 1e-9 and er < 1e-9, f"balances {e:.0e}; rondas x ← Ax + d {er:.0e}"


MODELO = Modelo(
    id="x09", nivel=6, nombre="Insumo-producto de Leontief: cuánto hay que producir para que quede algo",
    xlabel="Producción agrícola ($x_1$)", ylabel="Producción industrial ($x_2$)",
    parametros=[
        Parametro("a11", _P0["a11"], 0, 0.4, 0.05, "Agro usado por el agro a₁₁", grupo="técnica", unidad="por unidad",
                  definicion="unidades del bien agrícola que usa una unidad agrícola"),
        Parametro("a12", _P0["a12"], 0, 0.9, 0.05, "Agro usado por la industria a₁₂", grupo="técnica", unidad="por unidad",
                  definicion="unidades agrícolas que usa una unidad industrial"),
        Parametro("a21", _P0["a21"], 0, 0.9, 0.05, "Industria usada por el agro a₂₁", grupo="técnica", unidad="por unidad",
                  definicion="unidades industriales que usa una unidad agrícola"),
        Parametro("a22", _P0["a22"], 0, 0.4, 0.05, "Industria usada por la industria a₂₂", grupo="técnica", unidad="por unidad",
                  definicion="unidades industriales que usa una unidad industrial"),
        Parametro("d1", _P0["d1"], 20, 200, 10, "Demanda final agrícola d₁", grupo="demanda final", unidad="unidades",
                  definicion="lo que llega a hogares, inversión y exportación"),
        Parametro("d2", _P0["d2"], 20, 200, 10, "Demanda final industrial d₂", grupo="demanda final", unidad="unidades",
                  definicion="lo que llega a hogares, inversión y exportación"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Para entregar 100 unidades más de alimentos a los hogares, ¿cuánto más debe producir la industria, que no "
                 "vende alimentos?",
        contexto="Leontief construyó tablas de lo que cada sector de Estados Unidos compraba a los demás: ya en los años cincuenta, "
                 "con 80 sectores. Hawkins y Simon dijeron cuándo una técnica puede sostenerse a sí misma.",
        autores="Leontief (La estructura de la economía americana, 1919-1939); Hawkins y Simon, la condición.",
        supuestos=["Coeficientes fijos: sin sustitución entre insumos.", "Rendimientos constantes a escala.",
                   "Cada sector produce un solo bien.", "Trabajo e importaciones no limitan."],
        variables=[("x₁, x₂", "producción bruta — endógenas"), ("a_ij", "insumos del bien i por unidad de j — exógenos"),
                   ("d₁, d₂", "demanda final — exógena")],
        ecuaciones=[Ecuacion(r"(1 - a_{11}) x_1 - a_{12} x_2 = b_1, \quad -a_{21} x_1 + (1 - a_{22}) x_2 = b_2", "sistema de Leontief",
                             "lo producido, menos lo que se usa como insumo, es la demanda final",
                             Fuente(9818, "534", 553, "This system of equations is called the Leontief system"), "(13.9.4)", relacion="algebra",
                             pasos="de (13.9.4) con n = 2: quedan las dos primeras filas y columnas",
                             notacion="b → d"),
                    Ecuacion(r"x = A x + b", "balance en matrices", "lo producido se usa como insumo o llega a la demanda final",
                             Fuente(9818, "534", 553, "can expressed as"), "(13.9.6)", relacion="literal",
                             notacion="b → d"),
                    Ecuacion(r"x^* = (I - A)^{-1} d", "inversa de Leontief",
                             "cada columna dice lo que todos deben producir para entregar una unidad de un bien",
                             Fuente(632, "115", 136, "obtener la solución única del sistema a partir de la"), "s. n.", relacion="literal"),
                    Ecuacion(r"1 - a_{11} > 0, \quad (1 - a_{11})(1 - a_{22}) - a_{12} a_{21} > 0", "condición de Hawkins-Simon",
                             "la técnica deja excedente: hay producciones no negativas para cualquier demanda final",
                             Fuente(632, "118", 139, "La condición necesaria y suficiente"), "s. n.", relacion="literal")],
        derivacion=[r"|I - A| = (1 - a_{11})(1 - a_{22}) - a_{12}\,a_{21}",
                    r"x_1 = \frac{(1 - a_{22})\,d_1 + a_{12}\,d_2}{|I - A|}, \quad x_2 = \frac{a_{21}\,d_1 + (1 - a_{11})\,d_2}{|I - A|}",
                    r"x = d + A x = d + A d + A^2 x = \ldots = d + A d + A^2 d + \ldots \quad (A^k x \rightarrow 0)"],
        intuicion="Entregar un saco de alimentos pide fertilizante, que pide energía, que pide alimentos para quien la produce. "
                  "Si cada vuelta pide menos que la anterior, la suma acaba: es la producción total. Si cada vuelta pide más, "
                  "no hay producción que alcance.",
        equilibrio="El cruce de los dos balances, si está en el cuadrante positivo. Cuando |I − A| se acerca a cero las rectas "
                   "se hacen paralelas y la producción necesaria se dispara.",
        limitaciones=["Calibración ilustrativa (la base es el ejercicio 13.9.4 de Sydsæter et al.).",
                      "Sin precios ni sustitución: ante cualquier cambio de la demanda la técnica es la misma.",
                      "Cuando la economía no es viable se informa producción 0: no es un resultado, es que no existe."],
        evolucion="Es un sistema lineal (x08) cuyo determinante tiene lectura económica; el valor propio mayor de A (x10) dice si "
                  "las rondas se apagan. El multiplicador keynesiano es el mismo razonamiento con un solo sector.",
        graficos=[FuenteGrafica("deriva", Fuente(9818, "534", 553, "The elements of the matrix A are the input coefficients"), "(13.9.6)",
                                ejes="los mismos", como="los dos balances del sistema como dos rectas con su cruce (la forma de la figura 1.8 de 9821, p. 11) y la línea de rondas, que aplica x = Ax + b una y otra vez desde x = b",
                                busqueda=[9818, 9821, 313, 634, 9823, 8875, 8876, 8853])],
        fuentes=[Fuente(9818, "534", 553, "This system of equations is called the Leontief system", "el sistema y la matriz de insumos"),
                 Fuente(634, "30", 32, "thus the Hawkins-Simon condition is satisfied", "Hawkins-Simon por menores principales"),
                 Fuente(9821, "18", 38, "the gross output of good X to be the total amount produced",
                        "producción bruta y neta en una tabla insumo-producto")],
    ),
    escenarios=[
        Escenario("mas_alimentos", "la demanda final agrícola sube a 180", {"d1": 180.0},
                  "Producen más los dos sectores: la industria también, porque el agro le compra insumos.",
                  cadena=["↑d₁", "↑x₁", "↑ insumos industriales", "↑x₂", "↑ insumos agrícolas"],
                  fuente=Fuente(8876, "7", 7, "NUEVO VECTOR NUEVO INVERSA I-A VECTOR VBP")),
        Escenario("inviable", "técnica insostenible (a₁₂ = a₂₁ = 0,9)", {"a12": 0.9, "a21": 0.9},
                  "Falla Hawkins-Simon: las rectas se cruzan con cantidades negativas y las rondas crecen sin fin.",
                  cadena=["|I − A| < 0", "valor propio > 1", "cada ronda pide más", "ninguna producción alcanza"],
                  fuente=Fuente(9818, "533", 552, "without some outside supplies it is impossible for this")),
        Escenario("chiang", "el ejercicio 5.7.3: a₁₁ = 0,1, a₁₂ = 0,5, a₂₁ = 0,6, a₂₂ = 0 y d = (100, 200)",
                  {"a11": 0.1, "a12": 0.5, "a21": 0.6, "a22": 0.0, "d1": 100.0, "d2": 200.0},
                  "El determinante es el de la base (0,60), pero más encadenamientos cruzados y otra demanda: 333,3 y 400 "
                  "(en el ejercicio, con una demanda diez veces mayor, 3333⅓ y 4000).",
                  cadena=["otra técnica", "menores 0,90 y 0,60", "se cumple Hawkins-Simon", "x = (333,3; 400)"],
                  fuente=Fuente(634, "30", 32, "thus the Hawkins-Simon condition is satisfied")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejercicio 13.9.5: tres sectores", _v_sydsaeter),
        Verificacion("Chiang y Wainwright, ejercicio 5.7.3", _v_chiang),
        Verificacion("las rondas suman la inversa de Leontief", _v_serie),
        Verificacion("Hawkins-Simon ⇔ producción no negativa ⇔ valor propio < 1", _v_hawkins),
        Verificacion("balance insumo-producto y multiplicador", _v_balance),
        Verificacion("la figura: balances de Leontief y rondas", _v_figura),
    ],
)
