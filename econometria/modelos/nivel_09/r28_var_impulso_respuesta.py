"""simuladores/econometria/modelos/nivel_09/r28_var_impulso_respuesta.py — VAR, impulso-respuesta y causalidad de Granger (sección IX).

VAR(1) bivariado de Enders (5.20) y (5.21): y_t = a₁₁y_{t−1} + a₁₂z_{t−1} + e₁t ;  z_t = a₂₁y_{t−1} + a₂₂z_{t−1} + e₂t.
Los errores e₁ y e₂ se correlacionan (ρ₁₂): para hablar de un choque a y o a z hay que identificarlos. La descomposición
de Choleski ordena las variables: con z primero, e₁ = ε_y + ρε_z y e₂ = ε_z. La función impulso-respuesta es φ_i = A₁^i·φ₀.
Y no causa a z en el sentido de Granger si a₂₁ = 0: sus rezagos no ayudan a predecirla.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_H, _T = 20, 100                     # horizonte de la figura y observaciones del contraste de Granger


def _A(p):
    return np.array([[p["a11"], p["a12"]], [p["a21"], p["a22"]]])


def _impacto(rho, orden):
    """φ₀: columnas ε_y y ε_z; con orden 1 manda z (b₂₁ = 0) y con orden 2, y (b₁₂ = 0)."""
    return np.array([[1.0, rho], [0.0, 1.0]]) if orden == 1 else np.array([[1.0, 0.0], [rho, 1.0]])


def _varianzas(rho, orden):
    """(σ_y², σ_z²) de los choques para que e₁ y e₂ tengan varianza uno y correlación ρ."""
    return (1 - rho ** 2, 1.0) if orden == 1 else (1.0, 1 - rho ** 2)


def _respuestas(p, H=_H):
    """φ (H+1, 2, 2): φ[i, j, k] es el efecto en la variable j, i periodos después, del choque k (0: ε_y; 1: ε_z)."""
    A, f = _A(p), [_impacto(p["rho"], int(round(p["orden"])))]
    for _ in range(H):
        f.append(A @ f[-1])
    return np.array(f)


def _descomposicion(p, n):
    """Parte de la varianza del error de predicción a n pasos debida a ε_z: (de y, de z)."""
    f = _respuestas(p, n)[:n]
    v = np.array(_varianzas(p["rho"], int(round(p["orden"]))))
    c = (f ** 2 * v).sum(axis=0)
    return c[0, 1] / c[0].sum(), c[1, 1] / c[1].sum()


@lru_cache(maxsize=64)
def _granger(a11, a12, a21, a22, rho, T, R=600, semilla=_mc.SEMILLA + 28):
    """Frecuencia con que el F de «z no causa a y» y el de «y no causa a z» rechazan al 5 % (VAR(1) con constante)."""
    rng = np.random.default_rng(semilla)
    u = rng.standard_normal((2, R, T + 1))
    e1, e2 = u[0], rho * u[0] + np.sqrt(1 - rho ** 2) * u[1]
    y, z = np.zeros((R, T + 1)), np.zeros((R, T + 1))
    for t in range(1, T + 1):
        y[:, t] = a11 * y[:, t - 1] + a12 * z[:, t - 1] + e1[:, t]
        z[:, t] = a21 * y[:, t - 1] + a22 * z[:, t - 1] + e2[:, t]
    c = lambda v: v - v.mean(axis=1, keepdims=True)                          # noqa: E731
    s = lambda a, b: np.einsum("ij,ij->i", a, b)                             # noqa: E731
    y1, z1 = c(y[:, :-1]), c(z[:, :-1])
    yy, zz, yz = s(y1, y1), s(z1, z1), s(y1, z1)
    det, sal, fc = yy * zz - yz ** 2, [], _mc.f_critico(1, T - 3)
    for dep, otro in ((c(y[:, 1:]), "z"), (c(z[:, 1:]), "y")):
        by, bz = (zz * s(y1, dep) - yz * s(z1, dep)) / det, (yy * s(z1, dep) - yz * s(y1, dep)) / det
        r = dep - by[:, None] * y1 - bz[:, None] * z1
        s2 = s(r, r) / (T - 3)
        F = bz ** 2 / (s2 * yy / det) if otro == "z" else by ** 2 / (s2 * zz / det)
        sal.append(float(np.mean(F > fc)))
    return tuple(sal)


def _resultados(p):
    A, f = _A(p), _respuestas(p)
    k = 1 if int(round(p["choque"])) == 1 else 0
    raiz = float(np.abs(np.linalg.eigvals(A)).max())
    g = _granger(p["a11"], p["a12"], p["a21"], p["a22"], p["rho"], _T)
    d1, d10 = _descomposicion(p, 1), _descomposicion(p, 10)
    return {"respuesta de y al impacto": float(f[0, 0, k]), "respuesta de z al impacto": float(f[0, 1, k]),
            "respuesta de y después de un periodo": float(f[1, 0, k]), "respuesta acumulada de y en 20 periodos": float(f[:, 0, k].sum()),
            "mayor raíz del sistema (módulo)": raiz, "varianza de y explicada por ε_z, 1 paso (%)": 100 * float(d1[0]),
            "varianza de y explicada por ε_z, 10 pasos (%)": 100 * float(d10[0]),
            "Granger: se halla que z causa a y (%)": 100 * g[0], "Granger: se halla que y causa a z (%)": 100 * g[1]}


def _curvas(p):
    f = _respuestas(p)
    k = 1 if int(round(p["choque"])) == 1 else 0
    t = np.arange(_H + 1, dtype=float)
    raiz = float(np.abs(np.linalg.eigvals(_A(p))).max())
    g = _granger(p["a11"], p["a12"], p["a21"], p["a22"], p["rho"], _T)
    nombre = "\\varepsilon_z" if k else "\\varepsilon_y"
    return {"lineas": {f"respuesta de y a un choque ${nombre}$": (t, f[:, 0, k], config.AZUL2),
                       f"respuesta de z a un choque ${nombre}$": (t, f[:, 1, k], config.ROJO)},
            "puntos": [(0.0, float(f[0, 0, k]), ""), (0.0, float(f[0, 1, k]), "")],
            "anotacion": (f"orden: {'z antes que y' if int(round(p['orden'])) == 1 else 'y antes que z'};  raíz mayor {raiz:.2f}\n"
                          f"$\\varepsilon_z$ explica {100 * _descomposicion(p, 10)[0]:.0f} % de la varianza de y a 10 pasos\n"
                          f"Granger: z → y {100 * g[0]:.0f} %;  y → z {100 * g[1]:.0f} %")}


def _ecuaciones_calibradas(p):
    r = p["rho"]
    id_ = (f"e_1 = \\varepsilon_y + {r:.2f}\\,\\varepsilon_z, \\quad e_2 = \\varepsilon_z" if int(round(p["orden"])) == 1
           else f"e_1 = \\varepsilon_y, \\quad e_2 = {r:.2f}\\,\\varepsilon_y + \\varepsilon_z")
    v = np.sort(np.abs(np.linalg.eigvals(_A(p))))
    return [f"y_t = {p['a11']:.2f}\\,y_{{t-1}} + {p['a12']:.2f}\\,z_{{t-1}} + e_{{1t}}",
            f"z_t = {p['a21']:.2f}\\,y_{{t-1}} + {p['a22']:.2f}\\,z_{{t-1}} + e_{{2t}}", id_,
            f"|\\lambda_1| = {v[1]:.3f}, \\quad |\\lambda_2| = {v[0]:.3f}"]


_P0 = {"a11": 0.7, "a12": 0.2, "a21": 0.2, "a22": 0.7, "rho": 0.8, "choque": 1.0, "orden": 1.0}


def _v_enders():
    """Enders (p. 296-297): impacto (0,8; 1), un periodo después (0,76; 0,86); con ε_y, (1; 0) y (0,7; 0,2); raíces 0,9 y 0,5."""
    f = _respuestas(_P0)
    v = np.sort(np.linalg.eigvals(_A(_P0)).real)
    m = [f[0, 0, 1] - 0.8, f[0, 1, 1] - 1, f[1, 0, 1] - 0.76, f[1, 1, 1] - 0.86, f[0, 0, 0] - 1, f[0, 1, 0], f[1, 0, 0] - 0.7, f[1, 1, 0] - 0.2,
         v[1] - 0.9, v[0] - 0.5]
    return max(abs(x) for x in m) < 1e-12, "impactos, primer periodo y raíces iguales a los publicados"


def _v_reversa():
    """Con A₁ simétrica, invertir el orden intercambia los papeles: ε_y responde como antes ε_z."""
    a, b = _respuestas(_P0), _respuestas(dict(_P0, orden=2.0))
    d = max(float(np.abs(b[:, 0, 0] - a[:, 1, 1]).max()), float(np.abs(b[:, 1, 0] - a[:, 0, 1]).max()),
            float(np.abs(b[:, 1, 1] - a[:, 0, 0]).max()))
    return d < 1e-12, f"diferencia máxima {d:.1e}"


def _v_simulacion():
    """φ_i por potencias de A₁, contra la diferencia de dos trayectorias simuladas con el mismo azar y un choque de más."""
    rng = np.random.default_rng(281)
    p = dict(_P0, a12=-0.15, a21=0.25, rho=0.5)
    A, f, peor = _A(p), _respuestas(p), 0.0
    ruido = rng.standard_normal((40, 2))
    for k in (0, 1):
        x = [np.zeros(2), np.zeros(2)]
        for t in range(_H + 1):
            for m in (0, 1):
                x[m] = A @ x[m] + ruido[t] + (f[0, :, k] if m == 1 and t == 0 else 0)
            peor = max(peor, float(np.abs(x[1] - x[0] - f[t, :, k]).max()))
    return peor < 1e-12, f"error máximo {peor:.1e} en 21 periodos y dos choques"


def _v_varianza():
    """φ₀·diag(σ²)·φ₀′ = Σ en los dos órdenes; con z primero, toda la varianza a un paso de z es de ε_z; sumas de partes = 1."""
    peor = 0.0
    for o in (1, 2):
        F, v = _impacto(0.8, o), _varianzas(0.8, o)
        peor = max(peor, float(np.abs(F @ np.diag(v) @ F.T - np.array([[1, 0.8], [0.8, 1]])).max()))
    d = _descomposicion(_P0, 1)
    d2 = _descomposicion(dict(_P0, orden=2.0), 1)
    return peor < 1e-12 and abs(d[1] - 1) < 1e-12 and abs(d[0] - 0.64) < 1e-12 and abs(d2[0]) < 1e-12, \
        f"z primero: ε_z explica {100 * d[1]:.0f} % de z y {100 * d[0]:.0f} % de y a un paso; y primero: {100 * d2[0]:.0f} % de y"


def _v_granger():
    """Tamaño ≈ 5 % con a₂₁ = 0 y potencia alta con 0,2; el F de un coeficiente es la t al cuadrado de MCO (comprobado con matrices)."""
    a = _granger(0.5, 0.2, 0.0, 0.5, 0.5, 200, 4000, 7)
    b = _granger(0.5, 0.2, 0.2, 0.5, 0.5, 200, 2000, 8)
    ee = _mc.ee_prop(0.05, 4000)
    return abs(a[1] - 0.05) < 4 * ee + 0.005 and b[1] > 0.6, f"a₂₁ = 0: {100 * a[1]:.1f} % de rechazos; a₂₁ = 0,2: {100 * b[1]:.0f} %"


def _v_estimacion():
    """MCO ecuación por ecuación y la Choleski de Σ estimada recuperan A₁ y el 0,8 de (5.40) (T = 20 000)."""
    rng = np.random.default_rng(282)
    T = 20000
    u = rng.standard_normal((T, 2))
    e = np.column_stack([0.8 * u[:, 1] + 0.6 * u[:, 0], u[:, 1]])
    x = np.zeros((T, 2))
    A = _A(_P0)
    for t in range(1, T):
        x[t] = A @ x[t - 1] + e[t]
    X, Y = np.column_stack([np.ones(T - 1), x[:-1]]), x[1:]
    B = np.linalg.solve(X.T @ X, X.T @ Y)
    r = Y - X @ B
    S = r.T @ r / (T - 4)
    return np.abs(B[1:].T - A).max() < 0.03 and abs(S[0, 1] / S[1, 1] - 0.8) < 0.02, \
        f"Â₁ = {B[1:].T.round(3).tolist()}; efecto de impacto estimado {S[0, 1] / S[1, 1]:.3f}"


_F57 = Fuente(9609, "297", 309, "The effects of a one-unit shock in", "la figura de impulso-respuesta")

MODELO = Modelo(
    id="r28", nivel=9, nombre="VAR: impulso-respuesta, orden de los choques y causalidad de Granger",
    xlabel="Periodos después del choque", ylabel="Respuesta",
    parametros=[
        Parametro("choque", _P0["choque"], 1, 2, 1, "Choque que se estudia", grupo="identificación", unidad="1 o 2",
                  definicion="1: choque unitario en ε_z; 2: choque unitario en ε_y"),
        Parametro("orden", _P0["orden"], 1, 2, 1, "Orden de Choleski", grupo="identificación", unidad="1 o 2",
                  definicion="1: z antes que y (ε_y no afecta a z en el mismo periodo); 2: y antes que z"),
        Parametro("rho", _P0["rho"], -0.9, 0.9, 0.1, "Correlación de los errores ρ₁₂", grupo="identificación", unidad="—",
                  definicion="correlación entre los errores de las dos ecuaciones; con 0 el orden no importa"),
        Parametro("a11", _P0["a11"], 0.0, 0.8, 0.05, "a₁₁: y pasada en y", grupo="dinámica", unidad="—", definicion="persistencia propia de y"),
        Parametro("a12", _P0["a12"], -0.25, 0.25, 0.05, "a₁₂: z pasada en y", grupo="dinámica", unidad="—",
                  definicion="con 0, z no causa a y en el sentido de Granger"),
        Parametro("a21", _P0["a21"], -0.25, 0.25, 0.05, "a₂₁: y pasada en z", grupo="dinámica", unidad="—",
                  definicion="con 0, y no causa a z en el sentido de Granger"),
        Parametro("a22", _P0["a22"], 0.0, 0.8, 0.05, "a₂₂: z pasada en z", grupo="dinámica", unidad="—", definicion="persistencia propia de z"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos variables se influyen mutuamente, ¿qué le pasa a cada una después de un golpe en la otra, y quién decide qué es "
                 "un golpe «en» cada una?",
        contexto="Sims (1980) propuso tratar todas las variables por igual, sin decidir de antemano cuál es exógena. Un VAR describe y "
                 "predice; para contar una historia con choques hace falta un supuesto más, y el más simple es ordenar las variables.",
        autores="Sims (1980); Granger (1969); exposición y calibración de Enders.",
        supuestos=["Dos variables, un rezago y sin constante.", "Errores normales de varianza uno con correlación ρ₁₂.",
                   "Choques identificados por orden (Choleski)."],
        variables=[("y_t, z_t, \\phi_i", "las variables y sus respuestas — endógenas"), ("\\varepsilon_y, \\varepsilon_z", "choques puros — exógenos"),
                   ("a_{jk}, \\rho_{12}", "dinámica y correlación — exógenas"), ("orden", "el supuesto de identificación")],
        ecuaciones=[
            Ecuacion("y_t = a_{10} + a_{11}y_{t-1} + a_{12}z_{t-1} + e_{1t}", "ecuación de y", "VAR en forma estándar: solo pasado a la derecha",
                     Fuente(9609, "286", 298, "Using this new notation, we can rewrite (5.19) in the equivalent form"), "(5.20)", relacion="literal"),
            Ecuacion("z_t = a_{20} + a_{21}y_{t-1} + a_{22}z_{t-1} + e_{2t}", "ecuación de z", "la otra variable, tratada igual",
                     Fuente(9609, "286", 298, "Using this new notation, we can rewrite (5.19) in the equivalent form"), "(5.21)", relacion="literal"),
            Ecuacion("e_{1t} = \\varepsilon_{yt} + 0.8\\,\\varepsilon_{zt}, \\quad e_{2t} = \\varepsilon_{zt}", "orden de Choleski",
                     "el choque de z llega a y en el mismo periodo; el de y no llega a z",
                     Fuente(9609, "296", 308, "the decomposed errors can be represented by"), "(5.40)", relacion="literal", notacion="0,8 → ρ₁₂"),
            Ecuacion("x_t = \\mu + \\sum_{i=0}^{\\infty}\\phi_i\\,\\varepsilon_{t-i}", "media móvil de choques", "los φ son la función impulso-respuesta",
                     Fuente(9609, "295", 307, "The moving average representation is an especially useful tool to examine the"), "(5.37)", relacion="literal"),
            Ecuacion("\\frac{\\sigma_z^2[\\phi_{12}(0)^2 + \\cdots + \\phi_{12}(n-1)^2]}{\\sigma_y(n)^2}", "descomposición de la varianza",
                     "qué parte del error al predecir y a n pasos viene del choque de z",
                     Fuente(9609, "302", 314, "step-ahead forecast error variance into the proportions due to each shock"), "s. n.", relacion="literal"),
            Ecuacion("a_{21}(1) = a_{21}(2) = \\cdots = a_{21}(p) = 0", "y no causa a z (Granger)", "los rezagos de y no ayudan a predecir z: un contraste F",
                     Fuente(9609, "306", 318, "use a standard F-test of the restriction"), "s. n.", relacion="literal"),
        ],
        derivacion=["x_t = A_1x_{t-1} + e_t = \\sum_{i=0}^{\\infty}A_1^i\\,e_{t-i}",
                    "e_t = \\phi_0\\,\\varepsilon_t \\Rightarrow x_t = \\sum A_1^i\\phi_0\\,\\varepsilon_{t-i}, \\quad \\phi_i = A_1^i\\,\\phi_0",
                    "\\lambda^2 - (a_{11}+a_{22})\\lambda + a_{11}a_{22} - a_{12}a_{21} = 0: \\quad 0.9 \\; y \\; 0.5",
                    "x_{t+n} - E_tx_{t+n} = \\sum_{i=0}^{n-1}\\phi_i\\,\\varepsilon_{t+n-i}"],
        intuicion="Si las dos variables saltan juntas cada periodo, los datos no dicen quién empujó a quién. El orden lo decide: la primera "
                  "se lleva el crédito de lo común. Después ya no hay supuestos: el golpe se propaga por la dinámica estimada y se apaga si "
                  "el sistema es estable.",
        equilibrio="El sistema es estable si las dos raíces son menores que uno: toda respuesta vuelve a cero. El orden no importa si ρ₁₂ = 0.",
        limitaciones=["El orden es un supuesto; otro orden cuenta otra historia con los mismos datos.",
                      "Que z ayude a predecir y no significa que intervenir sobre z cambie a y.",
                      "Con raíces unitarias el contraste F habitual no vale en niveles (r26, r27).",
                      "Granger se contrasta con 100 observaciones simuladas.", "Calibración del autor (modelos 1 y 2); otros valores son ilustrativos."],
        evolucion="Generaliza los AR y prepara la corrección de errores (r27). Con previa de Minnesota, r40; si cambia la varianza, r30.",
        fuentes=[_F57, Fuente(9609, "296", 308, "The key point is that the decomposition forces a potentially important asymmetry", "el papel del orden"),
                 Fuente(9609, "305", 317, "improve the forecasting performance of", "causalidad de Granger")],
        graficos=[FuenteGrafica("reproduce", _F57, "FIGURE 5.7", "periodos en el horizontal, respuestas de y y de z en el vertical",
                                "las respuestas de y y de z a un choque unitario: el panel (a) en la base, el (b) con el choque de y, y el (c) con el modelo 2")],
    ),
    escenarios=[
        Escenario("choque_y", "el choque es de y (ε_y)", {"choque": 2.0},
                  "y salta uno y z no se mueve en ese periodo: lo impone el orden. Después z sube porque depende de la y pasada, y todo se apaga. Es el panel (b).",
                  cadena=["ε_y = 1", "y = 1, z = 0", "un periodo después (0,7; 0,2)", "vuelta a cero"],
                  fuente=Fuente(9609, "297", 309, "there is no contemporaneous effect on the value of")),
        Escenario("modelo_2", "los efectos cruzados son negativos (a₁₂ = a₂₁ = −0,2)", {"a12": -0.2, "a21": -0.2},
                  "Tras el impacto, cada variable empuja a la otra hacia abajo: las dos respuestas caen deprisa y la de y cambia de signo. Es el panel (c).",
                  cadena=["a₁₂, a₂₁ < 0", "z alta baja y", "la respuesta de y cruza cero"],
                  fuente=Fuente(9609, "297", 309, "Legend: Solid line")),
        Escenario("orden_inverso", "y antes que z, con el choque de y", {"orden": 2.0, "choque": 2.0},
                  "Como la matriz es simétrica, el choque de y hace ahora exactamente lo que hacía el de z: el mismo VAR, otra historia.",
                  cadena=["otro orden", "lo común se atribuye a y", "se intercambian las respuestas"],
                  fuente=Fuente(9609, "297", 309, "The only difference would be that the solid line would represent the")),
        Escenario("sin_granger", "los rezagos de y no entran en z (a₂₁ = 0)", {"a21": 0.0},
                  "El contraste de que y causa a z rechaza cerca del 5 % de las veces (7,7 % en estas 600 muestras de 100 datos, por ser una muestra corta), aunque las dos series sigan correlacionadas en el mismo periodo: no es lo mismo que exogeneidad.",
                  cadena=["a₂₁ = 0", "y pasada no predice z", "F rechaza ≈ 5 %", "la correlación contemporánea sigue"],
                  fuente=Fuente(9609, "306", 318, "Note that Granger causality is something quite different from a test for exogeneity")),
    ],
    verificaciones=[
        Verificacion("impulso-respuesta publicado por Enders", _v_enders),
        Verificacion("invertir el orden intercambia las respuestas", _v_reversa),
        Verificacion("φ = diferencia entre dos trayectorias", _v_simulacion),
        Verificacion("identificación y descomposición de varianza", _v_varianza),
        Verificacion("tamaño y potencia de Granger", _v_granger),
        Verificacion("MCO y Choleski recuperan el VAR", _v_estimacion),
    ],
)
