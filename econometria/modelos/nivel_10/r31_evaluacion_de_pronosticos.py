"""simuladores/econometria/modelos/nivel_10/r31_evaluacion_de_pronosticos.py — evaluación de pronósticos fuera de la muestra (sección X).

Serie AR(2) simulada (la de Enders, figura 2.2: a1 = 0,7 y a2 = −0,49) de 150 datos; se reservan los últimos H y se pronostica
un paso adelante reestimando cada vez con todo lo anterior, con un AR(1) (modelo 1) y con un AR(p) (modelo 2). Se comparan
con el ECMP, Granger y Newbold (2.60), Diebold y Mariano (2.62) con la pérdida |e|^g, Clark y West (modelos anidados) y la
regresión de insesgadez y = a0 + a1·f. `salto` cambia la constante justo al empezar la reserva.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_T, _QUEMA = 150, 100


def _series(a1, a2, salto, H, R, semilla):
    """R series de T datos (con 100 de arranque que se descartan)."""
    e = np.random.default_rng(semilla).standard_normal((R, _T + _QUEMA))
    y = np.zeros((R, _T + _QUEMA))
    for t in range(2, _T + _QUEMA):
        y[:, t] = a1 * y[:, t - 1] + a2 * y[:, t - 2] + e[:, t] + (salto if t >= _QUEMA + _T - H else 0.0)
    return y[:, _QUEMA:]


def _pronosticos(y, p, H):
    """Pronósticos un paso adelante de las últimas H observaciones con un AR(p) con constante reestimado cada vez (R×H)."""
    R, T = y.shape
    X = np.stack([np.ones((R, T - p))] + [y[:, p - j:T - j] for j in range(1, p + 1)], axis=2)     # regresores de y_p…y_{T−1}
    z = y[:, p:]
    XX = np.cumsum(X[:, :, :, None] * X[:, :, None, :], axis=1)
    Xz = np.cumsum(X * z[:, :, None], axis=1)
    i = np.arange(T - H, T) - p                                                                      # fila de cada pronóstico
    b = np.linalg.solve(XX[:, i - 1], Xz[:, i - 1][..., None])[..., 0]
    return np.sum(b * X[:, i], axis=2)


def _gn(r, H):
    """Granger y Newbold (2.60): t de la correlación entre la suma y la diferencia de los errores."""
    return r / math.sqrt((1 - r ** 2) / (H - 1))


def _dm(dbar, gamma0, H):
    """Diebold y Mariano (2.62) sin autocovarianzas (un paso adelante)."""
    return dbar / math.sqrt(gamma0 / (H - 1))


def _t_media(z):
    """t de la media (regresión sobre una constante)."""
    return np.mean(z, axis=-1) / np.sqrt(np.var(z, axis=-1, ddof=1) / z.shape[-1])


def _mz(y, f):
    """F de a0 = 0 y a1 = 1 en y = a0 + a1·f + v."""
    H = len(y)
    X = np.column_stack([np.ones(H), f])
    v = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    s1, s0 = float(v @ v), float(np.sum((y - f) ** 2))
    return (s0 - s1) / 2 / (s1 / (H - 2))


@lru_cache(maxsize=64)
def _ganador(a1, a2, salto, p, H, R=150):
    """(% de muestras en que el AR(1) tiene menor ECMP, % en que Clark y West rechazan)."""
    y = _series(a1, a2, salto, H, R, _mc.SEMILLA + 31)
    r, f1, f2 = y[:, -H:], _pronosticos(y, 1, H), _pronosticos(y, p, H)
    e1, e2 = r - f1, r - f2
    z = e1 ** 2 - (e2 ** 2 - (f1 - f2) ** 2)
    return 100 * float(np.mean(np.mean(e1 ** 2, 1) < np.mean(e2 ** 2, 1))), 100 * float(np.mean(_t_media(z) > 1.645))


def _caso(p):
    H, k = int(round(p["H"])), int(round(p["p"]))
    y = _series(p["a1"], p["a2"], p["salto"], H, 1, _mc.SEMILLA + 3100 + int(round(p["muestra"])))
    return y[0, -H:], _pronosticos(y, 1, H)[0], _pronosticos(y, k, H)[0], H, k


def _resultados(p):
    y, f1, f2, H, k = _caso(p)
    e1, e2, g = y - f1, y - f2, p["g"]
    x, z = e1 + e2, e1 - e2
    r = float(np.sum(x * z) / math.sqrt(np.sum(x * x) * np.sum(z * z)))
    d = np.abs(e1) ** g - np.abs(e2) ** g
    gan = _ganador(float(p["a1"]), float(p["a2"]), float(p["salto"]), k, H)
    return {"ECMP del AR(1)": float(np.mean(e1 ** 2)), "ECMP del AR(p)": float(np.mean(e2 ** 2)), "error medio del AR(p)": float(np.mean(e2)),
            "Granger-Newbold: t": _gn(r, H), "Diebold-Mariano": _dm(float(d.mean()), float(d.var()), H),
            "Clark-West: t": float(_t_media(e1 ** 2 - (e2 ** 2 - (f1 - f2) ** 2))), "F de insesgadez del AR(p)": _mz(y, f2),
            "el AR(1) pronostica mejor (% de las muestras)": gan[0], "Clark-West rechaza (% de las muestras)": gan[1]}


def _curvas(p):
    y, f1, f2, H, k = _caso(p)
    r = _resultados(p)
    t = np.arange(_T - H + 1, _T + 1)
    return {"lineas": {"errores de predicción": _mc.palitos(t, y, f2) + (config.GRIS,), "serie registrada": (t, y, config.AZUL2),
                       f"predicción del AR({k})": (t, f2, config.ROJO)},
            "anotacion": (f"ECMP: AR(1) {r['ECMP del AR(1)']:.2f}; AR({k}) {r['ECMP del AR(p)']:.2f}\n"
                          f"Diebold-Mariano {r['Diebold-Mariano']:.2f}; Clark-West {r['Clark-West: t']:.2f}\n"
                          f"el AR(1) gana en {r['el AR(1) pronostica mejor (% de las muestras)']:.0f} % de las muestras")}


def _ecuaciones_calibradas(p):
    y, f1, f2, H, k = _caso(p)
    r = _resultados(p)
    return [f"y_t = {p['a1']:.2f}\\,y_{{t-1}} {p['a2']:+.2f}\\,y_{{t-2}} + \\varepsilon_t",
            f"ECMP_1 = \\frac{{1}}{{{H}}}\\sum e_{{1i}}^2 = {r['ECMP del AR(1)']:.3f}, \\quad ECMP_2 = {r['ECMP del AR(p)']:.3f}",
            f"DM = {r['Diebold-Mariano']:.2f} \\quad (g(e) = |e|^{{{p['g']:.0f}}}, \\; H - 1 = {H - 1})",
            f"t_{{CW}} = {r['Clark-West: t']:.2f} \\quad (1.645)"]


_P0 = {"a1": 0.7, "a2": -0.49, "p": 4.0, "H": 50.0, "g": 2.0, "salto": 0.0, "muestra": 1.0}


def _v_publicados():
    """Enders (p. 95): Granger-Newbold 1,69 con r = 0,234 y Diebold-Mariano 2,441, con H = 50."""
    a, b = _gn(0.234, 50), _dm(0.01732, 0.002466, 50)
    pv = 1 - _mc.cdf_t(2.441, 49)
    return abs(a - 1.69) < 0.006 and abs(b - 2.441) < 2e-3 and abs(2 * pv - 0.01829) < 3e-4, f"GN = {a:.3f}; DM = {b:.4f}; valor-p {2 * pv:.5f} (1,829 %)"


def _v_recursivo():
    """Los pronósticos por sumas acumuladas, contra mínimos cuadrados con los datos anteriores a cada fecha."""
    y = _series(0.7, -0.49, 0.5, 20, 2, 3101)
    peor = 0.0
    for p in (1, 3, 6):
        f = _pronosticos(y, p, 20)[1]
        z = y[1]
        for h in range(20):
            n = _T - 20 + h
            X = np.column_stack([np.ones(n - p)] + [z[p - j:n - j] for j in range(1, p + 1)])
            b = np.linalg.lstsq(X, z[p:n], rcond=None)[0]
            peor = max(peor, abs(b @ np.concatenate([[1.0], z[n - p:n][::-1]]) - f[h]))
    return peor < 1e-8, f"60 pronósticos, error máximo {peor:.1e}"


def _v_ecmp():
    """El error de un paso del modelo verdadero es la innovación (2.57): con muchos datos, ECMP ≈ 1 y el del AR(1), el de su mejor predictor lineal."""
    y = _series(0.7, -0.49, 0.0, 75, 400, 3102)
    r = y[:, -75:]
    m2, m1 = (float(np.mean((r - _pronosticos(y, k, 75)) ** 2)) for k in (2, 1))
    g0 = (1 + 0.49) / ((1 - 0.49) * ((1 + 0.49) ** 2 - 0.7 ** 2))
    t1 = g0 * (1 - (0.7 / 1.49) ** 2)
    return abs(m2 - 1.03) < 0.04 and abs(m1 / t1 - 1) < 0.05, f"AR(2): {m2:.3f} (1 más la incertidumbre de los coeficientes); AR(1): {m1:.3f} (límite {t1:.3f})"


def _v_anidados():
    """Con un AR(1) verdadero, Diebold-Mariano se inclina contra el modelo grande y Clark-West rechaza como mucho ≈ 5 %."""
    R = 1500
    y = _series(0.7, 0.0, 0.0, 50, R, 3103)
    r, f1, f2 = y[:, -50:], _pronosticos(y, 1, 50), _pronosticos(y, 4, 50)
    e1, e2 = r - f1, r - f2
    d = e1 ** 2 - e2 ** 2
    dm = float(np.mean(np.mean(d, 1) / np.sqrt(np.var(d, 1) / 49)))
    cw = float(np.mean(_t_media(d + (f1 - f2) ** 2) > 1.645))
    alto = float(np.mean(np.mean(d, 1) > 0))
    return dm < -0.3 and cw < 0.05 + 4 * _mc.ee_prop(0.05, R) and alto < 0.4, \
        f"DM medio {dm:.2f}; el AR(4) gana {100 * alto:.0f} %; Clark-West rechaza {100 * cw:.1f} %"


def _v_signos():
    """El signo de Granger-Newbold es el de ECMP₁ − ECMP₂, y con pérdida cuadrática también el de Diebold-Mariano."""
    ok = True
    for s in range(1, 21):
        r = _resultados(dict(_P0, a2=-0.1, muestra=float(s)))
        s0 = r["ECMP del AR(1)"] - r["ECMP del AR(p)"]
        ok &= s0 * r["Granger-Newbold: t"] > 0 and s0 * r["Diebold-Mariano"] > 0
    return bool(ok), "20 muestras: los tres signos coinciden"


_F146 = Fuente(319, "410", 445, "su predicción pseudo fuera de la muestra, es decir, las diferencias entre las dos líneas", "la serie y sus predicciones fuera de la muestra")

MODELO = Modelo(
    id="r31", nivel=10, nombre="Evaluación de pronósticos: el mejor ajuste no es el mejor pronóstico",
    xlabel="Periodo", ylabel="Valor de la serie",
    parametros=[
        Parametro("a1", _P0["a1"], -0.5, 0.95, 0.05, "Coeficiente del primer rezago a₁", grupo="proceso generador", unidad="—",
                  definicion="cuánto depende la serie de su valor anterior"),
        Parametro("a2", _P0["a2"], -0.9, 0.0, 0.01, "Coeficiente del segundo rezago a₂", grupo="proceso generador", unidad="—",
                  definicion="cuánto depende de hace dos periodos; con 0 el AR(1) es el modelo verdadero"),
        Parametro("salto", _P0["salto"], -2, 2, 0.1, "Salto de la constante en la reserva", grupo="proceso generador", unidad="desviaciones del error",
                  definicion="cambio de la constante justo cuando empiezan los pronósticos"),
        Parametro("p", _P0["p"], 2, 7, 1, "Rezagos del modelo grande p", grupo="modelos", unidad="rezagos",
                  definicion="el modelo 2 es un AR(p); el modelo 1, un AR(1)"),
        Parametro("H", _P0["H"], 10, 75, 5, "Observaciones reservadas H", grupo="evaluación", unidad="periodos",
                  definicion="cuántos datos del final se pronostican; la serie tiene 150"),
        Parametro("g", _P0["g"], 1, 4, 1, "Exponente de la pérdida", grupo="evaluación", unidad="potencia",
                  definicion="la pérdida es el valor absoluto del error elevado a este número: 1 absoluto, 2 cuadrático, 4 castiga los errores grandes"),
        Parametro("muestra", _P0["muestra"], 1, 20, 1, "Muestra simulada", grupo="muestra", unidad="número",
                  definicion="qué sorteo de errores se usa; cambia la serie, no el proceso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se juzga un pronóstico antes de conocer el futuro, y por qué un modelo demasiado simple puede pronosticar mejor que el "
                 "verdadero?",
        contexto="Un buen ajuste dentro de la muestra no garantiza un buen pronóstico. Granger y Newbold (1976) y Diebold y Mariano (1995) "
                 "dieron contrastes para comparar dos pronósticos; Clark y West (2007), uno para modelos anidados.",
        autores="Granger y Newbold (1976); Diebold y Mariano (1995); Clark y West (2007); exposición de Enders y de Stock y Watson.",
        supuestos=["El proceso es un AR(2) con errores normales de varianza uno.", "Los pronósticos son de un paso adelante, con los coeficientes reestimados cada periodo.",
                   "Los errores de un paso no están autocorrelacionados (Diebold-Mariano sin autocovarianzas)."],
        variables=[("ECMP, GN, DM, CW", "medidas y contrastes — endógenos"), ("a_1, a_2, salto", "proceso generador — exógenos"), ("p, H, g", "los elige quien pronostica")],
        ecuaciones=[
            Ecuacion("e_T(1) = y_{T+1} - \\hat a_0 - \\hat a_1y_T - \\ldots - \\hat a_py_{T+1-p}", "error de un paso", "incluye lo imprevisible y el error de estimar los coeficientes",
                     Fuente(9609, "83", 95, "and the one-step-ahead forecast error will be"), "s. n.", relacion="algebra",
                     pasos="de la expresión del error con coeficientes estimados, para un modelo con p rezagos y sin medias móviles"),
            Ecuacion("ECMP = \\frac{1}{H}\\sum_{i=1}^H e_{1i}^2", "error cuadrático medio de predicción", "el promedio de los errores al cuadrado en los datos reservados",
                     Fuente(9609, "84", 96, "with the smallest mean square prediction error"), "s. n.", relacion="literal", notacion="MSPE → ECMP"),
            Ecuacion("\\frac{r_{xz}}{\\sqrt{(1 - r_{xz}^2)/(H-1)}}, \\quad x_i = e_{1i} + e_{2i}, \\; z_i = e_{1i} - e_{2i}", "Granger y Newbold",
                     "si los dos modelos pronostican igual, la suma y la diferencia de los errores no se relacionan",
                     Fuente(9609, "85", 97, "overcome the problem of contemporaneously correlated forecast errors"), "(2.60)", relacion="literal",
                     notacion="r_xz se calcula sin restar las medias, porque el contraste supone errores de media cero (supuesto 1 de la obra)"),
            Ecuacion("DM = \\frac{\\bar d}{\\sqrt{\\gamma_0/(H-1)}}, \\quad \\bar d = \\frac{1}{H}\\sum_{i=1}^H[g(e_{1i}) - g(e_{2i})]", "Diebold y Mariano",
                     "la diferencia media de pérdidas, con cualquier función de pérdida",
                     Fuente(9609, "86", 98, "Under the null hypothesis of equal forecast accuracy, the value of"), "(2.62)", relacion="algebra",
                     pasos="(2.62) con γ₁ = … = γ_q = 0 (errores de un paso) y la media (2.61) sustituida"),
            Ecuacion("z_i = e_{1i}^2 - [e_{2i}^2 - (f_{1i} - f_{2i})^2]", "Clark y West", "quita del modelo grande el error que agrega estimar parámetros de más; se contrasta su media",
                     Fuente(9609, "87", 99, "Clark and West (2007) develop a simple procedure to adjust the forecast errors"), "s. n.", relacion="literal"),
            Ecuacion("y_{T-H+i} = a_0 + a_1f_{i} + v_{i}, \\quad a_0 = 0, \\; a_1 = 1", "pronóstico insesgado", "lo que pasó frente a lo que se pronosticó: la recta debe ser la de 45°",
                     Fuente(9609, "84", 96, "If the forecasts are unbiased"), "s. n.", relacion="algebra",
                     pasos="y₁₀₀₊ᵢ = a₀ + a₁f₁ᵢ + v₁ᵢ (p. 83) con T = 150 y H = 50 escritos en general", notacion="f₁ᵢ → f_i; v₁ᵢ → v_i"),
        ],
        derivacion=["\\rho_{xz}: \\; E(x_iz_i) = E(e_{1i}^2 - e_{2i}^2)",
                    "ECMP_1 = ECMP_2 \\Rightarrow E(x_iz_i) = 0, \\quad E(\\bar d) = 0 \\text{ con } g(e) = e^2",
                    "t_{CW}: \\quad \\bar z > 0 \\text{ si el modelo 2 agrega información}, \\quad \\text{rechaza si } t > 1.645"],
        intuicion="Cada coeficiente que se estima trae su error y lo lleva al pronóstico. Si el segundo rezago importa poco, ignorarlo cuesta "
                  "menos que estimarlo. Por eso se guardan datos, se pronostican como si no se conocieran y se comparan los errores.",
        equilibrio="Si a₂ = 0, el AR(1) gana en la mayoría de las muestras. Si a₂ es grande, gana el modelo con más rezagos.",
        limitaciones=["Con pocos datos reservados las diferencias casi nunca son significativas.",
                      "Granger-Newbold y Diebold-Mariano no siguen una t cuando un modelo contiene al otro: para eso está Clark-West.",
                      "Con varios pasos adelante los errores se solapan y Diebold-Mariano necesita autocovarianzas.",
                      "El AR(2) es el de Enders; el salto y el número de rezagos son ilustrativos."],
        evolucion="Completa los modelos AR y la selección por AIC y BIC (r09); los cambios estructurales que arruinan los pronósticos se buscan en r29.",
        fuentes=[_F146, Fuente(9609, "62", 74, "The fourth panel on the left-hand side of Figure 2.2 shows the ACF", "el AR(2) con 0,7 y −0,49"),
                 Fuente(9609, "83", 95, "contains a total of 150 observations and that you are unsure", "150 datos y 50 reservados"),
                 Fuente(9609, "95", 107, "Given that there are 50 observations in the", "los estadísticos publicados")],
        graficos=[FuenteGrafica("reproduce", _F146, "FIGURA 14.6", "el tiempo en el horizontal y la variable en el vertical",
                                "la serie registrada y las predicciones pseudo fuera de la muestra del AR(p), y la distancia entre ambas (los errores de predicción); "
                                "con la serie simulada")],
    ),
    escenarios=[
        Escenario("modelo_chico_verdadero", "el segundo rezago no importa (a₂ = 0) y se usan siete", {"a2": 0.0, "p": 7.0},
                  "El modelo grande contiene al verdadero, pero carga con el error de estimar seis coeficientes inútiles: el AR(1) gana en la mayoría de las muestras.",
                  cadena=["a₂ = 0", "coeficientes de más", "↑ error de estimación", "ECMP del AR(7) mayor"],
                  fuente=Fuente(9609, "87", 99, "contain some extra error as it contains unnecessary parameters")),
        Escenario("parsimonia", "el segundo rezago importa poco (a₂ = −0,05)", {"a2": -0.05},
                  "El AR(1) ya no es el modelo verdadero y aun así gana muchas veces: lo que pierde por ignorar el rezago es menos que lo que el otro pierde por estimarlo.",
                  cadena=["a₂ pequeño", "poco que ganar", "estimar cuesta", "el modelo falso pronostica mejor"],
                  fuente=Fuente(9609, "83", 95, "forecasts than models consistent with the actual data-generating process")),
        Escenario("salto_en_la_reserva", "la constante sube 1,5 al empezar los pronósticos", {"salto": 1.5},
                  "Los dos modelos, estimados con el pasado, se quedan cortos: los errores dejan de tener media cero y la prueba de insesgadez rechaza.",
                  cadena=["cambio de la constante", "coeficientes del pasado", "errores con media positiva", "F de insesgadez alto"],
                  fuente=Fuente(319, "403", 438, "la muestra, y esto llevaría a malas predicciones")),
        Escenario("pocos_reservados", "solo se reservan diez datos", {"H": 10.0},
                  "El AR(4) es el mejor modelo, pero con diez errores el AR(1) le gana en una de cada cuatro muestras (en esta, también) y los contrastes casi no tienen potencia para distinguirlos.",
                  cadena=["↓H", "↓ potencia", "diferencias no significativas"],
                  fuente=Fuente(9609, "84", 96, "very large samples are often necessary to reveal a significant difference between the")),
        Escenario("perdida_a_la_cuarta", "los errores grandes cuestan muchísimo (potencia 4)", {"g": 4.0},
                  "La pérdida que se elige puede cambiar el veredicto: con la cuarta potencia, unos pocos errores grandes deciden la diferencia media.",
                  cadena=["g = 4", "pesan los errores grandes", "cambia DM", "el ECMP no cambia"],
                  fuente=Fuente(9609, "95", 107, "illustrate the use of the DM test, suppose that the cost of")),
    ],
    verificaciones=[
        Verificacion("Granger-Newbold y Diebold-Mariano publicados", _v_publicados),
        Verificacion("pronósticos recursivos contra MCO", _v_recursivo),
        Verificacion("ECMP teórico del AR(2) y del AR(1)", _v_ecmp),
        Verificacion("modelos anidados: DM y Clark-West", _v_anidados),
        Verificacion("signos de los contrastes", _v_signos),
    ],
)
