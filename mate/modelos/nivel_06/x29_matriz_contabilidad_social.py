"""simuladores/mate/modelos/nivel_06/x29_matriz_contabilidad_social.py — matriz de contabilidad social y sus multiplicadores (sección VI).

Una matriz de contabilidad social (MCS) mínima: seis cuentas endógenas (dos actividades, trabajo, capital y dos grupos de
hogares) y una exógena que reúne gobierno, ahorro e inversión y resto del mundo. Cada columna, dividida entre su total,
da la matriz de coeficientes A_n de la parte endógena, y
  y = A_n·y + x   →   y = (I − A_n)⁻¹·x
dice cuánto ingreso genera en cada cuenta una inyección exógena x (exportaciones, gasto o transferencias del gobierno).
Es el sistema de Leontief (x09) con el circuito del ingreso cerrado: lo que cobran los hogares vuelve como consumo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_CUENTAS = ["agro", "resto", "trabajo", "capital", "hogares 1", "hogares 2"]
_A, _N, _L, _K, _H1, _H2 = range(6)
# Estructura fija (calibración ilustrativa): lo que cada actividad paga por unidad de producción, y a quién va el capital.
_INSUMOS = {(_A, _A): 0.10, (_N, _A): 0.20, (_L, _A): 0.45, (_K, _A): 0.20,          # agro: fuga 0,05 (impuestos, importaciones)
            (_A, _N): 0.05, (_N, _N): 0.30, (_L, _N): 0.25, (_K, _N): 0.30,          # resto: fuga 0,10
            (_H1, _K): 0.10, (_H2, _K): 0.60}                                          # capital: fuga 0,30 (utilidades retenidas, exterior)
_CANASTA = {_H1: (0.5, 0.5), _H2: (0.2, 0.8)}                                         # reparto del gasto entre agro y resto


def _matriz(p):
    """A_n: la columna j dice qué parte de su ingreso paga la cuenta j a cada cuenta endógena."""
    A = np.zeros((6, 6))
    for (i, j), v in _INSUMOS.items():
        A[i, j] = v
    A[_H1, _L], A[_H2, _L] = p["theta"], 1 - p["theta"]
    for h, c in ((_H1, p["c1"]), (_H2, p["c2"])):
        A[_A, h], A[_N, h] = c * _CANASTA[h][0], c * _CANASTA[h][1]
    return A


def _inyeccion(p):
    x = np.zeros(6)
    x[_A], x[_N], x[_H1] = p["dxA"], p["dxN"], p["dT"]
    return x


def _ingresos(p):
    """(y, x, A_n): el ingreso de cada cuenta endógena que genera la inyección."""
    A, x = _matriz(p), _inyeccion(p)
    return np.linalg.solve(np.eye(6) - A, x), x, A


def _abierto(p):
    """Producción de las dos actividades con el insumo-producto abierto: solo la demanda directa de bienes, sin el consumo inducido."""
    A, x = _matriz(p), _inyeccion(p)
    d = x[:2] + A[:2, _H1] * x[_H1]                       # la transferencia llega a las actividades solo por su primer gasto
    return np.linalg.solve(np.eye(2) - A[:2, :2], d)


def _resultados(p):
    y, x, A = _ingresos(p)
    total, hogares = float(x.sum()), float(y[_H1] + y[_H2])
    prod = float(y[_A] + y[_N])
    return {"producción de las actividades": prod, "valor agregado (trabajo y capital)": float(y[_L] + y[_K]),
            "ingreso de los hogares de menor ingreso": float(y[_H1]), "ingreso de los hogares de mayor ingreso": float(y[_H2]),
            "multiplicador de la producción": prod / total if total else 0.0,
            "multiplicador con insumo-producto abierto": float(_abierto(p).sum()) / total if total else 0.0,
            "parte del ingreso de los hogares que va a los de menor ingreso (%)": 100 * float(y[_H1]) / hogares if hogares else 0.0,
            "fugas (ahorro, impuestos, importaciones)": float(((1 - A.sum(axis=0)) * y).sum())}


def _curvas(p):
    y, x, _A_n = _ingresos(p)
    r = _resultados(p)
    return {"barras": (_CUENTAS, [float(v) for v in y], [config.AZUL2] * 2 + [config.VERDE] * 2 + [config.DORADO, config.ROJO]),
            "anotacion": (f"inyección: {x.sum():.0f};  fugas: {r['fugas (ahorro, impuestos, importaciones)']:.0f}\n"
                          f"multiplicador de la producción: {r['multiplicador de la producción']:.2f}"
                          f"  (insumo-producto abierto: {r['multiplicador con insumo-producto abierto']:.2f})")}


def _ecuaciones_calibradas(p):
    y, x, A = _ingresos(p)
    return [f"$x = ({x[_A]:.0f},\\ {x[_N]:.0f},\\ 0,\\ 0,\\ {x[_H1]:.0f},\\ 0)$",
            f"$y = (I - A_n)^{{-1}} x = ({', '.join(f'{v:.0f}' for v in y)})$",
            f"hogares 1 gastan {p['c1']:.2f} de su ingreso en bienes nacionales; hogares 2, {p['c2']:.2f}",
            f"fugas $= {((1 - A.sum(axis=0)) * y).sum():.0f}$ = inyección $= {x.sum():.0f}$"]


_P0 = {"dxA": 100.0, "dxN": 0.0, "dT": 0.0, "c1": 0.9, "c2": 0.6, "theta": 0.6}


def _v_rondas():
    """La inversa frente a la suma de rondas x + A·x + A²·x + …, hecha ronda a ronda."""
    peor = 0.0
    for cambios in ({}, {"dxA": 0.0, "dxN": 100.0}, {"dxA": 0.0, "dT": 100.0}, {"c1": 0.95, "c2": 0.9, "theta": 0.3}):
        p = dict(_P0, **cambios)
        y, x, A = _ingresos(p)
        suma, ronda = np.zeros(6), x.copy()
        for _ in range(2000):
            suma, ronda = suma + ronda, A @ ronda
        peor = max(peor, float(np.max(np.abs(suma - y))))
    return peor < 1e-8, f"error máximo {peor:.1e} tras 2000 rondas, en cuatro casos"


def _v_balance():
    """La MCS completa que resulta (con la cuenta exógena) está balanceada: cada fila suma lo que su columna."""
    rng, peor = np.random.default_rng(29), 0.0
    for _ in range(200):
        p = {"dxA": rng.uniform(0, 200), "dxN": rng.uniform(0, 200), "dT": rng.uniform(0, 200),
             "c1": rng.uniform(0.5, 0.95), "c2": rng.uniform(0.3, 0.9), "theta": rng.uniform(0.3, 0.9)}
        y, x, A = _ingresos(p)
        T = np.zeros((7, 7))
        T[:6, :6] = A * y                                  # pagos entre cuentas endógenas
        T[:6, 6] = x                                       # lo que la cuenta exógena paga: las inyecciones
        T[6, :6] = (1 - A.sum(axis=0)) * y                 # lo que recibe: las fugas
        peor = max(peor, float(np.max(np.abs(T.sum(axis=1) - T.sum(axis=0)))))
    return peor < 1e-9, f"fila = columna en las siete cuentas, con error máximo {peor:.1e} en 200 matrices"


def _v_fugas():
    """Las fugas igualan a las inyecciones, y cada columna de A_n suma menos de uno (hay fuga en toda vuelta)."""
    r = MODELO.calcular(dxA=80.0, dxN=50.0, dT=30.0)
    A = _matriz(_P0)
    radio = float(np.max(np.abs(np.linalg.eigvals(A))))
    ok = abs(r["fugas (ahorro, impuestos, importaciones)"] - 160) < 1e-9 and radio < 1
    return ok, f"fugas {r['fugas (ahorro, impuestos, importaciones)']:.1f} = inyección 160; mayor valor propio de A_n: {radio:.3f} < 1"


def _v_abierto():
    """Sin consumo de los hogares (c = 0), la MCS da la inversa de Leontief de las dos actividades, calculada por su fórmula 2×2."""
    p = dict(_P0, c1=0.0, c2=0.0, dxA=70.0, dxN=40.0)
    y = _ingresos(p)[0]
    a11, a21, a12, a22 = 0.10, 0.20, 0.05, 0.30
    det = (1 - a11) * (1 - a22) - a12 * a21
    x1, x2 = ((1 - a22) * 70 + a12 * 40) / det, (a21 * 70 + (1 - a11) * 40) / det
    e = max(abs(y[_A] - x1), abs(y[_N] - x2), abs(float(_abierto(p).sum()) - x1 - x2))
    return e < 1e-9, f"agro {y[_A]:.2f} y resto {y[_N]:.2f}, como en el sistema de Leontief (error {e:.1e})"


def _v_mayor():
    """Cerrar el circuito del ingreso nunca baja el multiplicador: MCS ≥ insumo-producto abierto, en una malla del rango."""
    ok, menor = True, 9.9
    for c1 in np.linspace(0.5, 0.95, 6):
        for c2 in np.linspace(0.3, 0.9, 6):
            for cambios in ({}, {"dxA": 0.0, "dxN": 100.0}, {"dxA": 0.0, "dT": 100.0}):
                r = MODELO.calcular(c1=float(c1), c2=float(c2), **cambios)
                dif = r["multiplicador de la producción"] - r["multiplicador con insumo-producto abierto"]
                ok, menor = ok and dif > 0, min(menor, dif)
    return ok, f"la diferencia mínima en 108 casos es {menor:.2f}"


_SCN, _LHR, _SYD, _MAT = 8862, 11505, 9818, 632
_F927 = lambda pasaje, afirma="": Fuente(_SCN, "sec. 20.131", 927, pasaje, afirma)      # noqa: E731

MODELO = Modelo(
    id="x29", nivel=6, nombre="Matriz de contabilidad social: multiplicadores de una inyección exógena",
    xlabel="Cuenta endógena", ylabel="Ingreso generado por la inyección",
    parametros=[
        Parametro("dxA", _P0["dxA"], 0, 200, 5, "Inyección al agro", grupo="inyección exógena", unidad="u. m.",
                  definicion="demanda exógena adicional de bienes del agro: exportaciones o compras del gobierno"),
        Parametro("dxN", _P0["dxN"], 0, 200, 5, "Inyección al resto de actividades", grupo="inyección exógena", unidad="u. m.",
                  definicion="demanda exógena adicional de bienes del resto de actividades: exportaciones, inversión o gasto público"),
        Parametro("dT", _P0["dT"], 0, 200, 5, "Transferencia a los hogares de menor ingreso", grupo="inyección exógena",
                  unidad="u. m.", definicion="pago del gobierno a los hogares de menor ingreso, sin contrapartida"),
        Parametro("c1", _P0["c1"], 0.5, 0.95, 0.05, "Gasto de los hogares 1 en bienes nacionales", grupo="hogares", unidad="fracción",
                  definicion="parte de su ingreso que los hogares de menor ingreso gastan en bienes nacionales; el resto es fuga"),
        Parametro("c2", _P0["c2"], 0.3, 0.9, 0.05, "Gasto de los hogares 2 en bienes nacionales", grupo="hogares", unidad="fracción",
                  definicion="parte de su ingreso que los hogares de mayor ingreso gastan en bienes nacionales; el resto es ahorro, impuestos e importaciones"),
        Parametro("theta", _P0["theta"], 0.3, 0.9, 0.05, "Parte del trabajo que cobran los hogares 1", grupo="hogares", unidad="fracción",
                  definicion="fracción de la remuneración del trabajo que reciben los hogares de menor ingreso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el gobierno o el exterior gastan 100 más, ¿cuánto ingreso se genera en total y a qué hogares llega?",
        contexto="Stone organizó las cuentas nacionales como una matriz en la que cada pago aparece una sola vez, de la "
                 "columna que paga a la fila que cobra. Pyatt y Round la usaron en los años setenta para seguir el ingreso "
                 "desde la producción hasta los hogares, y el SCN 1993 la recogió en su capítulo XX. Es también la base de "
                 "datos de los modelos de equilibrio general computable.",
        autores="Stone (1947, cuentas en forma de matriz); Pyatt y Round (1979, multiplicadores contables); Leontief para la inversa.",
        supuestos=["Coeficientes fijos: cada cuenta reparte su ingreso en las mismas proporciones, sea cual sea su nivel.",
                   "Propensiones medias iguales a las marginales.",
                   "Hay capacidad ociosa: la oferta responde a la demanda sin que cambien los precios.",
                   "Gobierno, ahorro e inversión y resto del mundo son exógenos y se reúnen en una sola cuenta.",
                   "La estructura de la matriz es una calibración ilustrativa, no la de un país."],
        variables=[("y", "ingreso de cada cuenta endógena: actividades, factores y hogares — endógeno"),
                   ("x", "inyección exógena a cada cuenta — exógena"),
                   ("A_n", "coeficientes de gasto de la parte endógena de la matriz — exógenos")],
        ecuaciones=[
            Ecuacion(r"\sum_j T_{ij} = \sum_j T_{ji}", "balance de cada cuenta",
                     "lo que una cuenta cobra (su fila) es lo que paga (su columna)",
                     Fuente(_LHR, "3", 12, "total revenue (row total) equals total expenditure (column total)"), "s. n.",
                     relacion="algebra", pasos="la frase de la obra escrita con símbolos: T_ij es el pago de la cuenta de la "
                                               "columna j a la cuenta de la fila i, como define el mismo párrafo"),
            Ecuacion(r"y = A_n\,y + x", "ingreso de las cuentas endógenas",
                     "cada cuenta cobra lo que le pagan las demás endógenas, en proporción al ingreso de estas, más la inyección",
                     Fuente(_SYD, "534", 553, "can expressed as"), "(13.9.6)", relacion="literal",
                     notacion="x → y; b → x; A → A_n, la parte endógena de la MCS (SCN 1993, párr. 20.131)"),
            Ecuacion(r"y = (I - A_n)^{-1} x", "multiplicadores",
                     "cada columna de la inversa dice el ingreso que genera en todas las cuentas una unidad inyectada en una",
                     Fuente(_MAT, "115", 136, "obtener la solución única del sistema a partir de la"), "s. n.", relacion="literal",
                     notacion="A → A_n; d → x"),
        ],
        derivacion=[r"y = A_n\,y + x",
                    r"(I - A_n)\,y = x",
                    r"y = (I - A_n)^{-1} x = x + A_n x + A_n^2 x + \ldots",
                    r"\sum_i (1 - \sum_k a_{ki})\,y_i = \sum_i x_i"],
        intuicion="Una exportación del agro paga salarios; los hogares que los cobran compran alimentos y otros bienes; "
                  "producirlos paga más salarios. Cada vuelta es menor que la anterior porque una parte se va en ahorro, "
                  "impuestos e importaciones. La inversa suma todas las vueltas, y por columnas dice quién se queda con el ingreso.",
        equilibrio="Las vueltas se apagan si en cada una hay fuga: cada columna de A_n suma menos de uno. Al final, lo que "
                   "se fugó es exactamente lo que se inyectó.",
        limitaciones=["Sin restricciones de oferta ni precios: toda demanda nueva se atiende con más producción.",
                      "Las propensiones medias no son las marginales; con las marginales el multiplicador suele ser menor.",
                      "El resultado depende de qué cuentas se declaren exógenas y de cómo se clasifiquen los hogares.",
                      "Calibración ilustrativa de seis cuentas; una MCS de un país tiene decenas."],
        evolucion="Es el insumo-producto de Leontief (x09) con el circuito del ingreso cerrado, y el multiplicador keynesiano "
                  "(m04) con varios sectores y varios hogares. Con precios y oferta limitada se pasa al equilibrio general "
                  "computable, que usa esta misma matriz como base de datos.",
        fuentes=[_F927("basado en la inversa de la parte endógena de la matriz", "el modelo multiplicador de una MCS"),
                 _F927("las cuentas consideradas exógenas, como son algunas o todas las cuentas del sector",
                       "qué cuentas se dejan fuera de la inversa"),
                 Fuente(_LHR, "3", 12, "Each cell shows the payment from the account of its column to the account",
                        "cómo se lee una MCS"),
                 Fuente(_SYD, "534", 553, "This system of equations is called the Leontief system", "el sistema lineal de partida")],
        graficos=[FuenteGrafica("deriva", Fuente(_SYD, "534", 553, "can expressed as", "el sistema que se resuelve"),
                                "(13.9.6)", ejes="cuentas endógenas en el horizontal e ingreso generado en el vertical",
                                como="una barra por componente de la solución y del sistema; las obras consultadas dan la MCS y sus "
                                     "multiplicadores en cuadros, no en figuras",
                                busqueda=[8862, 11505, 9818, 83, 8855])],
    ),
    escenarios=[
        Escenario("exportaciones_resto", "la inyección de 100 va al resto de actividades y no al agro", {"dxA": 0.0, "dxN": 100.0},
                  "El resto de actividades paga más capital y menos trabajo, y el capital tiene más fugas: se genera menos "
                  "ingreso de hogares por unidad inyectada, y una parte menor llega a los de menor ingreso.",
                  cadena=["↑ demanda del resto", "↑ pagos al capital más que al trabajo", "↑ fugas del capital", "↓ consumo inducido",
                          "↓ parte del ingreso que va a los hogares 1"],
                  fuente=_F927("repercusión de las variaciones exógenas en el gasto del gobierno y en el comercio")),
        Escenario("transferencia", "los 100 se entregan a los hogares de menor ingreso", {"dxA": 0.0, "dT": 100.0},
                  "La transferencia no es producción: entra como ingreso de los hogares, que al gastarla ponen en marcha "
                  "las actividades. El multiplicador de la producción es menor que el de una compra directa, pero los "
                  "hogares de menor ingreso se quedan con una parte mucho mayor.",
                  cadena=["↑ ingreso de los hogares 1", "↑ consumo de agro y resto", "↑ producción", "↑ salarios y utilidades",
                          "↑ ingreso de ambos grupos de hogares"],
                  fuente=_F927("también pueden estudiarse los efectos de distribución del ingreso")),
        Escenario("propensiones_marginales", "los hogares gastan menos de cada sol adicional (0,70 y 0,40)", {"c1": 0.7, "c2": 0.4},
                  "Si de cada sol adicional se gasta menos que del sol medio, cada vuelta es más corta y el multiplicador cae. "
                  "Usar las propensiones medias sobrestima el efecto.",
                  cadena=["↓ c₁ y c₂", "↑ fuga en cada vuelta", "↓ consumo inducido", "↓ producción", "↓ multiplicador"],
                  fuente=_F927("para llegar a las propensiones marginales en lugar de las propensiones")),
    ],
    verificaciones=[
        Verificacion("la inversa es la suma de las rondas de gasto", _v_rondas),
        Verificacion("la MCS completa queda balanceada: fila = columna", _v_balance),
        Verificacion("fugas = inyecciones, y las rondas se apagan", _v_fugas),
        Verificacion("sin consumo inducido, es la inversa de Leontief 2×2", _v_abierto),
        Verificacion("multiplicador de la MCS ≥ el del insumo-producto abierto", _v_mayor),
    ],
)
