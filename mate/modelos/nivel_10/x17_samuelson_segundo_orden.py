"""simuladores/mate/modelos/nivel_10/x17_samuelson_segundo_orden.py — segundo orden: multiplicador y acelerador (sección X).

¿Puede una economía oscilar sola, sin choques? Consumo con retardo e inversión que sigue al crecimiento:
  C_t = a + c·Y_{t−1},   I_t = b + v·(Y_{t−1} − Y_{t−2}),   Y_t = C_t + I_t
  ⇒ Y_{t+2} − (c + v)·Y_{t+1} + v·Y_t = a + b,   Ȳ = (a + b)/(1 − c)
  ecuación característica  x² − (c + v)x + v = 0:  estable ⇔ v < 1;  oscila ⇔ (c + v)² < 4v ⇔ c < 2√v − v
`vista` elige qué se dibuja: 1, la senda del ingreso; 2, el plano (v, c) con sus cuatro regiones.
Es la versión de Pemberton y Rau (la inversión sigue al ingreso); en la de Samuelson (1939) sigue al consumo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _raices(c, v):
    d = np.sqrt(complex((c + v) ** 2 - 4 * v))
    return (c + v + d) / 2, (c + v - d) / 2


def _region(c, v):
    if abs(v - 1) < 1e-9:
        return "oscila siempre con la misma amplitud" if (c + v) ** 2 < 4 * v else "en el límite de la estabilidad"
    return ("estable" if v < 1 else "explosiva") + (" con oscilaciones" if (c + v) ** 2 < 4 * v - 1e-12 else " sin oscilaciones")


def _estacionario(p):
    return p["G"] / (1 - p["c"])


def _senda(p, T):
    """Y_0 … Y_T: la economía estaba en Ȳ y en t = 1 el ingreso se desvía en dY."""
    Yb = _estacionario(p)
    Y = [Yb, Yb + p["dY"]]
    for _ in range(T - 1):
        Y.append((p["c"] + p["v"]) * Y[-1] - p["v"] * Y[-2] + p["G"])
    return np.array(Y)


def _resultados(p):
    r1, r2 = _raices(p["c"], p["v"])
    osc = abs(r1.imag) > 1e-9
    s, Yb = _senda(p, int(round(p["T"]))), _estacionario(p)
    return {"ingreso estacionario Ȳ": Yb, "multiplicador 1/(1 − c)": 1 / (1 - p["c"]), "parte real de la raíz mayor": r1.real,
            "parte imaginaria": abs(r1.imag), "módulo mayor": max(abs(r1), abs(r2)),
            "período del ciclo (0: no oscila)": 2 * np.pi / abs(np.angle(r1)) if osc else 0.0,
            "frontera de oscilación 2√v − v": 2 * np.sqrt(p["v"]) - p["v"], "ingreso final Y_T": float(s[-1]),
            "desvío máximo |Y − Ȳ|": float(np.max(np.abs(s - Yb)))}


def _curvas(p):
    c, v, T = p["c"], p["v"], int(round(p["T"]))
    r = _resultados(p)
    nota = (f"{_region(c, v)}\nmódulo mayor ${r['módulo mayor']:.3f}$\n"
            + (f"período ${r['período del ciclo (0: no oscila)']:.1f}$" if r["parte imaginaria"] > 1e-9 else "raíces reales"))
    if round(p["vista"]) == 2:
        z = np.linspace(0, 4, 300)
        return {"lineas": {"frontera de oscilación $c = 2\\sqrt{v} - v$": (z, 2 * np.sqrt(z) - z, config.AZUL2),
                           "frontera de estabilidad $v = 1$": (np.array([1.0, 1.0]), np.array([0.0, 1.0]), config.ROJO)},
                "puntos": [(v, c, "esta economía")], "anotacion": nota}
    t = np.arange(T + 1.0)
    return {"lineas": {"ingreso $Y_t$": (t, _senda(p, T), config.AZUL2),
                       "estacionario": (t, 0 * t + r["ingreso estacionario Ȳ"], config.GRIS)},
            "puntos": [(1.0, r["ingreso estacionario Ȳ"] + p["dY"], "choque")], "anotacion": nota}


def _ecuaciones_calibradas(p):
    r1, r2 = _raices(p["c"], p["v"])
    f = lambda z: f"{z.real:.3f}" + (f" {z.imag:+.3f}\\,i" if abs(z.imag) > 1e-9 else "")     # noqa: E731
    return [f"$Y_{{t+2}} - {p['c'] + p['v']:.2f}\\,Y_{{t+1}} + {p['v']:.2f}\\,Y_t = {p['G']:.0f}$",
            f"$x^2 - {p['c'] + p['v']:.2f}\\,x + {p['v']:.2f} = 0: \\quad x_1 = {f(r1)}, \\quad x_2 = {f(r2)}$",
            f"$(c + v)^2 = {(p['c'] + p['v']) ** 2:.3f}, \\quad 4v = {4 * p['v']:.3f}, \\quad 2\\sqrt{{v}} - v = {2 * np.sqrt(p['v']) - p['v']:.3f}$",
            f"$\\bar{{Y}} = {p['G']:.0f} / (1 - {p['c']:.2f}) = {_estacionario(p):.2f}$"]


_P0 = {"vista": 2.0, "c": 0.8, "v": 0.8, "G": 20.0, "dY": 10.0, "T": 40.0}


def _v_pemberton():
    """Pemberton y Rau, §26.3: con c = v = 0,8 hay oscilaciones amortiguadas; con c = 0,8 y v = 1,2, explosivas."""
    a, b = _region(0.8, 0.8), _region(0.8, 1.2)
    return a == "estable con oscilaciones" and b == "explosiva con oscilaciones", f"(0,8; 0,8): {a}; (0,8; 1,2): {b}"


def _v_estable():
    """El equilibrio es estable si y solo si v < 1: módulo de las raíces (numpy) en 20 000 pares (v, c)."""
    rng = np.random.default_rng(19)
    v, c = rng.uniform(0.01, 3, 20000), rng.uniform(0.01, 0.99, 20000)
    d = np.sqrt(((c + v) ** 2 - 4 * v).astype(complex))
    m = np.maximum(abs((c + v + d) / 2), abs((c + v - d) / 2))
    malos = int(np.sum((m < 1) != (v < 1)))
    return malos == 0, f"{malos} discrepancias"


def _v_senda():
    """La senda simulada es la solución con las raíces y las dos condiciones iniciales, en las cuatro regiones."""
    peor = 0.0
    for c, v in ((0.8, 0.8), (0.9, 0.2), (0.6, 1.3), (0.95, 1.7)):
        p = dict(_P0, c=c, v=v)
        x1, x2 = _raices(c, v)
        Yb = _estacionario(p)
        k = np.linalg.solve(np.array([[1, 1], [x1, x2]]), np.array([0, p["dY"]], complex))
        t = np.arange(31)
        f = np.real(k[0] * x1 ** t + k[1] * x2 ** t) + Yb
        s = _senda(p, 30)
        peor = max(peor, float(np.max(np.abs(f - s) / (1 + np.abs(s)))))
    return peor < 1e-8, f"diferencia relativa máxima {peor:.1e}"


def _v_frontera():
    """Sobre c = 2√v − v las raíces coinciden en √v (raíz doble)."""
    peor = 0.0
    for v in (0.1, 0.36, 0.81, 1.44):
        x1, x2 = _raices(2 * np.sqrt(v) - v, v)
        peor = max(peor, abs(x1 - np.sqrt(v)), abs(x2 - np.sqrt(v)))
    return peor < 1e-6, f"raíz doble √v (desvío {peor:.1e})"


def _v_periodo():
    """El período que da el argumento de la raíz es la distancia entre máximos de la senda (v = 1, oscilación regular)."""
    p = dict(_P0, v=1.0, c=0.8)
    s = _senda(p, 4000)
    k = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0]
    medio = (k[-1] - k[0]) / (len(k) - 1)
    per = _resultados(p)["período del ciclo (0: no oscila)"]
    return abs(medio - per) < 0.02, f"entre máximos {medio:.3f}; 2π/θ = {per:.3f}"


def _v_figura():
    """Figura 26.3: la curva vale 0 en v = 0 y v = 4 y 1 en v = 1; la senda cumple (26.19) período a período."""
    z, c, _a = list(_curvas(dict(_P0, vista=2.0))["lineas"].values())[0]
    Y = list(_curvas(dict(_P0, vista=1.0))["lineas"].values())[0][1]
    e = float(np.max(np.abs(Y[2:] - 1.6 * Y[1:-1] + 0.8 * Y[:-2] - 20)))
    return abs(c[0]) + abs(c[-1]) < 1e-12 and abs(np.interp(1.0, z, c) - 1) < 1e-4 and e < 1e-9, f"extremos 0 y 0, máximo 1 en v = 1; senda {e:.0e}"


MODELO = Modelo(
    id="x17", nivel=10, nombre="Segundo orden: el multiplicador y el acelerador de Samuelson",
    xlabel="Período $t$ (vista 1), o acelerador $v$ (vista 2)", ylabel="Ingreso $Y$ (vista 1), o propensión $c$ (vista 2)",
    parametros=[
        Parametro("vista", _P0["vista"], 1, 2, 1, "Qué se dibuja", grupo="qué se mira", unidad="",
                  definicion="1: la senda del ingreso; 2: el plano (v, c) con las regiones"),
        Parametro("c", _P0["c"], 0.3, 0.95, 0.05, "Propensión a consumir c", grupo="economía", unidad="",
                  definicion="parte del ingreso anterior que se consume; de ella sale el multiplicador 1/(1 − c)"),
        Parametro("v", _P0["v"], 0.05, 1.6, 0.05, "Acelerador v", grupo="economía", unidad="",
                  definicion="soles de inversión por cada sol que creció el ingreso"),
        Parametro("G", _P0["G"], 5, 50, 5, "Gasto autónomo a + b", grupo="economía", unidad="u.m.",
                  definicion="consumo e inversión que no dependen del ingreso"),
        Parametro("dY", _P0["dY"], -20, 20, 1, "Desvío inicial", grupo="choque", unidad="u.m.",
                  definicion="cuánto se aparta el ingreso de su estado estacionario en t = 1"),
        Parametro("T", _P0["T"], 10, 40, 2, "Períodos T", grupo="choque", unidad="períodos", definicion="cuántos períodos se siguen"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si la inversión responde al crecimiento y el consumo al ingreso, ¿un solo empujón se apaga, se convierte en ciclo o "
                 "se desboca?",
        contexto="Samuelson (1939) combinó el multiplicador de Keynes con el acelerador y mostró que los dos juntos bastan para generar "
                 "fluctuaciones sin choques. En la versión de Pemberton y Rau salen cuatro comportamientos según dos números, c y v.",
        autores="Samuelson (1939); la versión de la ficha es de Pemberton y Rau.",
        supuestos=["Precios y tasa de interés fijos.", "Consumo e inversión responden con un período de retardo.",
                   "Coeficientes constantes y sin choques después del primero.",
                   "La inversión sigue al crecimiento del ingreso (versión de Pemberton y Rau)."],
        variables=[("Y_t, C_t, I_t", "ingreso, consumo e inversión — endógenas"), ("c, v, G", "economía — exógenas")],
        ecuaciones=[Ecuacion(r"C_t = a + c\,Y_{t-1}, \quad I_t = b + v\,(Y_{t-1} - Y_{t-2}), \quad Y_t = C_t + I_t", "modelo",
                             "multiplicador y acelerador, cada uno con un período de retardo",
                             Fuente(9821, "590", 610, "A famous example of a second-order difference equation in macroeconomics occurs in"), "(26.18)", relacion="literal"),
                    Ecuacion(r"Y_{t+2} - (c + v)\,Y_{t+1} + v\,Y_t = a + b", "ecuación de segundo orden",
                             "el ingreso depende de los dos períodos anteriores",
                             Fuente(9821, "591", 611, "we have the following difference"), "(26.19)", relacion="literal",
                             notacion="a + b → G"),
                    Ecuacion(r"\bar{Y} = \frac{a + b}{1 - c}", "estado estacionario",
                             "gasto autónomo por el multiplicador keynesiano",
                             Fuente(9821, "591", 611, "is the product of autonomous spending on consumption and investment"), "s. n.", relacion="literal",
                             notacion="a + b → G"),
                    Ecuacion(r"x^2 - (c + v)\,x + v = 0", "ecuación característica",
                             "sus raíces son los factores con que crece o se apaga cada desvío; estable si y solo si v < 1",
                             Fuente(9821, "591", 611, "The characteristic equation corresponding to (26.19) is"), "s. n.", relacion="literal"),
                    Ecuacion(r"c = 2\sqrt{v} - v", "frontera de oscilación",
                             "por debajo de ella las raíces son complejas: el ingreso sube y baja",
                             Fuente(9821, "591", 611, "plane has the equation"), "s. n.", relacion="literal")],
        derivacion=[r"x_{1,2} = \frac{(c + v) \pm \sqrt{(c + v)^2 - 4v}}{2}",
                    r"x_1 + x_2 = c + v, \quad x_1 x_2 = v",
                    r"(1 - x_1)(1 - x_2) = 1 - (c + v) + v = 1 - c > 0",
                    r"(c + v)^2 < 4 v \Leftrightarrow c < 2\sqrt{v} - v"],
        intuicion="El acelerador empuja mientras el ingreso crece y frena en cuanto deja de crecer más deprisa: por eso se pasa de largo. "
                  "Con un acelerador débil, el desvío solo se apaga. Más fuerte, sube y baja cada vez menos. Por encima de 1, cada ola "
                  "es más alta que la anterior o, si además v es muy alto, el ingreso se aleja sin volver.",
        equilibrio="Ȳ = (a + b)/(1 − c), el del multiplicador. Es estable si y solo si v < 1, valga lo que valga c.",
        limitaciones=["Calibración ilustrativa.", "Las oscilaciones regulares solo aparecen con v exactamente 1: como explicación del ciclo "
                      "es frágil.", "Sin dinero, precios ni expectativas.", "Una senda explosiva deja de valer pronto: el modelo no le pone límites."],
        evolucion="Escrita como sistema de dos ecuaciones, sus raíces son los valores propios de una matriz 2×2 (x10, x19). El ciclo como "
                  "impulso y propagación es m17 de macro; el multiplicador estático, m04; la inversión de IS-LM, m10.",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "592", 612, "Classification of solutions to the multiplier-accelerator model"),
                                "Figure 26.3", ejes="vista 2: v en el horizontal y c en el vertical, como en la obra",
                                como="la curva c = 2√v − v entre 0 y 4 y la vertical v = 1, con la economía como punto"),
                  FuenteGrafica("deriva", Fuente(9821, "591", 611, "The difference equation (26.19) has the stationary solution"), "(26.19)",
                                ejes="vista 1: período e ingreso", como="la senda itera la ecuación desde el estado estacionario; la recta es Ȳ. "
                                "La figura 26.1 de la obra dibuja oscilaciones, pero de una ecuación diferencial",
                                busqueda=[9821, 9818, 313, 634, 9609, 9814, 9805])],
        fuentes=[Fuente(9821, "591", 611, "equilibrium income Y is stable if and only if", "estabilidad: v < 1"),
                 Fuente(9821, "590", 610, "Oscillations occur when the roots are complex", "raíces complejas y oscilación"),
                 Fuente(313, "595", 609, "a la variación del consumo en el período anterior", "la versión de Samuelson, con el consumo")],
    ),
    escenarios=[
        Escenario("sin_oscilar", "acelerador débil (v = 0,2)", {"v": 0.2},
                  "Raíces reales menores que 1: el desvío se apaga sin cambiar de signo.",
                  cadena=["↓v", "(c + v)² > 4v", "raíces reales < 1", "el desvío se apaga"],
                  fuente=Fuente(9821, "591", 611, "oscillations happen if and only if")),
        Escenario("explosiva", "acelerador de 1,2", {"v": 1.2},
                  "El módulo pasa de 1: cada ola es mayor que la anterior.",
                  cadena=["v > 1", "módulo √v > 1", "cada ciclo crece", "inestable"],
                  fuente=Fuente(9821, "591", 611, "explosive oscillations if c = 0.8 and v = 1.2")),
        Escenario("regular", "acelerador de exactamente 1", {"v": 1.0},
                  "Módulo 1: el ciclo se repite siempre con la misma amplitud. Un poco más o un poco menos y deja de pasar.",
                  cadena=["v = 1", "módulo 1", "ciclo permanente", "caso de filo de navaja"],
                  fuente=Fuente(9821, "591", 611, "Regular oscillations (neither damped nor explosive) occur in this model only if")),
        Escenario("senda", "la senda del ingreso de esta economía", {"vista": 1.0},
                  "Un desvío de 10 se convierte en olas cada vez más bajas en torno a 100: oscilaciones amortiguadas.",
                  cadena=["c = v = 0,8", "raíces complejas de módulo 0,89", "se pasa de largo y vuelve", "olas cada vez menores"],
                  fuente=Fuente(9821, "591", 611, "damped oscillations if c = v = 0.8")),
    ],
    verificaciones=[
        Verificacion("Pemberton y Rau, §26.3: casos amortiguado y explosivo", _v_pemberton),
        Verificacion("estable si y solo si v < 1", _v_estable),
        Verificacion("senda = solución con las raíces, en las cuatro regiones", _v_senda),
        Verificacion("raíz doble en la frontera de oscilación", _v_frontera),
        Verificacion("período del ciclo = distancia entre máximos", _v_periodo),
        Verificacion("la figura: la frontera de las regiones y la senda", _v_figura),
    ],
)
