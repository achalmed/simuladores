"""simuladores/estadistica/modelos/nivel_12/e150_apalancamiento.py — apalancamiento, residuo e influencia (sección XII).

Ocho datos (Anderson et al., tabla 15.10) y una recta; se mueve el octavo.
  h_i = 1/n + (x_i − x̄)²/Σ(x_j − x̄)²           residuo estandarizado = e_i/(s√(1−h_i))
  D_i = e_i² h_i/[(p+1) s² (1−h_i)²] (Cook)     β̂^(i) − β̂ = −(X'X)⁻¹ x_i e_i/(1−h_i) al quitar el dato i
Reúne los temas e144 (análisis de residuos), e149 (estudentizados), e150 y e151 (distancia de Cook) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_X7 = np.array([1, 1, 2, 3, 4, 4, 5], float)
_Y7 = np.array([18, 21, 22, 21, 23, 24, 26], float)


def diagnostico(x, y):
    """dict con b0, b1, e, s, h, residuos estandarizados, estudentizados (quitando el dato) y distancia de Cook."""
    n, mx = len(x), float(x.mean())
    sxx = float(((x - mx) ** 2).sum())
    b1 = float(((x - mx) * (y - y.mean())).sum() / sxx)
    b0 = float(y.mean() - b1 * mx)
    e = y - b0 - b1 * x
    sce = float((e ** 2).sum())
    s2 = sce / (n - 2)
    h = 1 / n + (x - mx) ** 2 / sxx
    s2i = np.maximum((sce - e ** 2 / (1 - h)) / (n - 3), 1e-300)
    return {"b0": b0, "b1": b1, "e": e, "s": math.sqrt(s2), "h": h, "est": e / np.sqrt(s2 * (1 - h)),
            "stud": e / np.sqrt(s2i * (1 - h)), "cook": e ** 2 * h / (2 * s2 * (1 - h) ** 2)}


def _datos(p):
    return np.append(_X7, p["x8"]), np.append(_Y7, p["y8"])


_SIN = diagnostico(_X7, _Y7)                                   # la recta de los siete datos fijos


def _resultados(p):
    d = diagnostico(*_datos(p))
    return {"apalancamiento h del dato 8": float(d["h"][-1]), "residuo del dato 8": float(d["e"][-1]),
            "residuo estandarizado": float(d["est"][-1]), "residuo estudentizado (sin el dato)": float(d["stud"][-1]),
            "distancia de Cook": float(d["cook"][-1]), "pendiente con el dato": d["b1"], "pendiente sin el dato": _SIN["b1"],
            "error estándar de la regresión s": d["s"]}


def _curvas(p):
    x, y = _datos(p)
    r, d = _resultados(p), diagnostico(x, y)
    g = np.array([0.0, max(16.0, p["x8"] + 1)])
    return {"lineas": {"recta con el dato 8": (g, d["b0"] + d["b1"] * g, config.AZUL2),
                       "recta sin el dato 8": (g, _SIN["b0"] + _SIN["b1"] * g, config.GRIS)},
            "puntos": [(float(u), float(v), "") for u, v in zip(_X7, _Y7)] + [(p["x8"], p["y8"], "dato 8")],
            "anotacion": (f"apalancamiento h = {r['apalancamiento h del dato 8']:.2f}  (media 2/8 = 0.25)\n"
                          f"residuo {r['residuo del dato 8']:.2f};  estandarizado {r['residuo estandarizado']:.2f}\n"
                          f"distancia de Cook = {r['distancia de Cook']:.2f}")}


def _ecuaciones_calibradas(p):
    x, y = _datos(p)
    r, d = _resultados(p), diagnostico(x, y)
    h, e, s = r["apalancamiento h del dato 8"], r["residuo del dato 8"], d["s"]
    return [f"h_8 = \\frac{{1}}{{8}} + \\frac{{({p['x8']:g} - {x.mean():.3f})^2}}{{{((x - x.mean()) ** 2).sum():.2f}}} = {h:.4f}",
            f"\\frac{{y_8 - \\hat y_8}}{{s\\,\\sqrt{{1-h_8}}}} = \\frac{{{e:.3f}}}{{{s:.3f}\\,\\sqrt{{{1 - h:.4f}}}}} = {r['residuo estandarizado']:.3f}",
            f"D_8 = \\frac{{({e:.3f})^2\\,({h:.4f})}}{{2\\,({s:.3f})^2\\,({1 - h:.4f})^2}} = {r['distancia de Cook']:.3f}",
            f"\\hat y = {d['b0']:.2f} + {d['b1']:.3f}\\,x \\quad \\text{{sin el dato 8:}} \\quad {_SIN['b0']:.2f} + {_SIN['b1']:.3f}\\,x"]


_P0 = {"x8": 15.0, "y8": 39.0}


def _v_anderson():
    """La tabla 15.10 y las dos rectas de la figura 15.11."""
    x, y = _datos(_P0)
    d = diagnostico(x, y)
    ok = np.allclose(d["h"], [.204170, .204170, .164205, .138141, .125977, .125977, .127715, .909644], atol=1e-6)
    return ok and abs(d["b0"] - 18.2) < 0.05 and abs(d["b1"] - 1.39) < 5e-3 and abs(_SIN["b0"] - 18.1) < 0.05 and abs(_SIN["b1"] - 1.42) < 6e-3, \
        f"los ocho apalancamientos coinciden; con el dato {d['b0']:.1f} + {d['b1']:.2f}x, sin él {_SIN['b0']:.1f} + {_SIN['b1']:.2f}x"


def _v_minitab():
    """Tabla 14.11 (atípico: residuo estandarizado 2,67) y tabla 14.12 (apalancamiento 0,94; 1,91)."""
    a = diagnostico(np.array([1, 1, 2, 3, 3, 3, 4, 4, 5, 6.]), np.array([45, 55, 50, 75, 40, 45, 30, 35, 25, 15.]))
    b = diagnostico(np.array([10, 10, 15, 20, 20, 25, 70.]), np.array([125, 130, 120, 115, 120, 110, 100.]))
    ok = abs(a["est"][3] - 2.67) < 5e-3 and abs(a["b1"] + 7.331) < 5e-4 and abs(a["s"] - 12.6704) < 1e-3
    return ok and abs(b["h"][6] - 0.94) < 5e-3 and abs(b["est"][6] - 1.91) < 5e-3 and abs(b["b1"] + 0.42507) < 1e-5, \
        f"dato 4: residuo estandarizado {a['est'][3]:.2f}; dato 7: h = {b['h'][6]:.2f} y residuo estandarizado {b['est'][6]:.2f}"


def _v_quitar():
    """Lo que dicen las fórmulas frente a quitar cada dato y volver a estimar."""
    x, y = _datos({"x8": 12.0, "y8": 22.0})
    d, peor = diagnostico(x, y), 0.0
    X = np.column_stack([np.ones(8), x])
    inv = np.linalg.inv(X.T @ X)
    for i in range(8):
        q = np.arange(8) != i
        dq = diagnostico(x[q], y[q])
        delta = -inv @ X[i] * d["e"][i] / (1 - d["h"][i])
        cook = float(np.sum((X @ (np.array([dq["b0"], dq["b1"]]) - np.array([d["b0"], d["b1"]]))) ** 2) / (2 * d["s"] ** 2))
        stud = d["e"][i] / (dq["s"] * math.sqrt(1 - d["h"][i]))
        peor = max(peor, abs(dq["b0"] - d["b0"] - delta[0]), abs(dq["b1"] - d["b1"] - delta[1]), abs(cook - d["cook"][i]), abs(stud - d["stud"][i]))
    return peor < 1e-9, f"(2.64), estudentizados y Cook frente a ocho reestimaciones: diferencia máxima {peor:.0e}"


def _v_butler():
    """Butler Trucking (dos regresores): apalancamientos y distancias de Cook de la tabla 15.9, con álgebra matricial."""
    X = np.column_stack([np.ones(10), [100, 50, 100, 100, 50, 80, 75, 65, 90, 90], [4, 3, 4, 2, 2, 2, 3, 4, 3, 2]]).astype(float)
    y = np.array([9.3, 4.8, 8.9, 6.5, 4.2, 6.2, 7.4, 6.0, 7.6, 6.1])
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    e, h = y - H @ y, np.diag(H)
    s2 = float(e @ e) / 7
    D8 = e ** 2 * h / (3 * s2 * (1 - h) ** 2)
    return abs(h[7] - 0.382657) < 1e-6 and abs(D8[7] - 0.650029) < 1e-5 and abs(h.sum() - 3) < 1e-9, \
        f"dato 8: h = {h[7]:.4f} y D = {D8[7]:.4f} (tabla 15.9: 0,382657 y 0,650029); Σh = {h.sum():.0f} = número de coeficientes"


def _v_cotas():
    bien = True
    for x8 in (1.0, 3.0, 8.0, 25.0):
        h = diagnostico(*_datos({"x8": x8, "y8": 20.0}))["h"]
        bien = bien and abs(h.sum() - 2) < 1e-12 and h.min() > 0 and h.max() < 1
    return bien, "0 < h < 1 y la suma de los apalancamientos es 2, esté donde esté el dato 8"


MODELO = Modelo(
    id="e150", nivel=12, nombre="Apalancamiento, residuos e influencia",
    xlabel="$x$", ylabel="$y$",
    parametros=[
        Parametro("x8", _P0["x8"], 1, 25, 0.5, "x del dato 8", grupo="dato 8", unidad="", definicion="posición horizontal del dato que se mueve; los otros siete van de 1 a 5"),
        Parametro("y8", _P0["y8"], 5, 60, 1, "y del dato 8", grupo="dato 8", unidad="", definicion="altura del dato que se mueve"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un solo dato puede mover la recta entera: ¿cuándo, y cómo se distingue un dato raro de uno que manda?",
        contexto="En mínimos cuadrados cada coeficiente es una media ponderada de las y, y los pesos dependen de las x. Un dato alejado en x tiene capacidad de arrastrar la recta; "
                 "que la use o no depende de su y.",
        autores="Cook da nombre a la distancia que combina residuo y apalancamiento. Exposición de Anderson et al. y de Davidson y MacKinnon.",
        supuestos=["Regresión lineal simple por mínimos cuadrados.", "Errores con varianza constante.", "Se quita un dato por vez."],
        variables=[("h_i", "apalancamiento del dato i — depende solo de las x"), ("e_i, s", "residuo y error estándar — endógenas"), ("D_i", "distancia de Cook — endógena"),
                   ("x₈, y₈", "posición del dato que se mueve — exógenas")],
        ecuaciones=[
            Ecuacion("h_i = \\frac{1}{n} + \\frac{(x_i - \\bar x)^2}{\\sum (x_i - \\bar x)^2}", "apalancamiento", "cuánto puede pesar el dato por su posición en x",
                     Fuente(896, "617", 651, "es claro que entre más alejada se encuentre", "apalancamiento"), "(14.33)", relacion="literal", notacion="la obra lo llama influencia de la observación i"),
            Ecuacion("\\frac{y_i - \\hat y_i}{s\\,\\sqrt{1-h_i}}", "residuo estandarizado", "un residuo en un punto con mucho apalancamiento varía menos: se corrige",
                     Fuente(896, "676", 710, "A continuación se presenta la fórmu", "residuo estandarizado"), "(15.23)", relacion="algebra",
                     pasos="de (15.23), el residuo entre su desviación estándar, con la de (15.24): s√(1 − h_i)"),
            Ecuacion("D_i = \\frac{(y_i - \\hat y_i)^2}{(p+1)\\,s^2}\\,\\left[\\frac{h_i}{(1-h_i)^2}\\right]", "distancia de Cook", "grande si el residuo o el apalancamiento lo son; por encima de 1, conviene mirar el dato",
                     Fuente(896, "681", 715, "Si el residual o la influencia son grandes, la medida de la distancia de Cook", "distancia de Cook"), "(15.25)", relacion="literal"),
            Ecuacion("\\hat\\beta^{(t)} - \\hat\\beta = \\frac{-1}{1-h_t}\\,(X^\\top X)^{-1} X_t^\\top\\,\\hat u_t", "qué cambia al quitar un dato", "el cambio es grande si lo es el residuo, el apalancamiento o los dos",
                     Fuente(455, "80", 79, "makes it clear that, when either", "cambio al quitar un dato"), "(2.64)", relacion="literal", notacion="t → i; û → e"),
            Ecuacion("0 \\leq h_t \\leq 1, \\qquad \\frac{1}{n}\\,\\sum_t h_t = \\frac{k}{n}", "cotas y media del apalancamiento", "con k coeficientes, la media es k/n: aquí 2/8",
                     Fuente(455, "81", 80, "In a regression with n observations and k regressors, the average of the", "media del apalancamiento"), "s. n.", relacion="literal")],
        derivacion=["\\hat\\beta = (X^\\top X)^{-1}X^\\top y, \\qquad \\hat y = P_X\\,y, \\qquad h_t = (P_X)_{tt}",
                    "X = [1,\\, x] \\quad \\Rightarrow \\quad h_t = \\frac{1}{n} + \\frac{(x_t - \\bar x)^2}{\\sum (x_s - \\bar x)^2}",
                    "y = X\\beta + \\alpha e_t + u \\quad \\Rightarrow \\quad \\hat\\alpha = \\frac{\\hat u_t}{1 - h_t}",
                    "X(\\hat\\beta^{(t)} - \\hat\\beta) = -\\hat\\alpha\\,P_X e_t \\quad \\Rightarrow \\quad \\hat\\beta^{(t)} - \\hat\\beta = \\frac{-1}{1-h_t}\\,(X^\\top X)^{-1}X_t^\\top \\hat u_t",
                    "D_i = \\frac{\\|X(\\hat\\beta^{(i)} - \\hat\\beta)\\|^2}{(p+1)\\,s^2} = \\frac{e_i^2}{(p+1)\\,s^2}\\,\\frac{h_i}{(1-h_i)^2}"],
        intuicion="La x le da al dato la palanca; la y decide si la usa. Lejos en x y sobre la tendencia de los demás, confirma la recta; lejos en x y fuera de la tendencia, la "
                  "arrastra y encima deja un residuo pequeño, porque la recta va hacia él.",
        equilibrio="El apalancamiento no depende de y₈; el residuo crece en línea recta con y₈. La distancia de Cook crece con él, pero no sin límite: s también sube, y D₈ no pasa de 6·h₈/[2(1 − h₈)], que en x₈ = 15 es 30,2.",
        limitaciones=["Con varios datos raros a la vez, quitarlos de uno en uno puede no descubrirlos.", "Un dato influyente no es un dato equivocado: primero se verifica.",
                      "Las reglas (h grande, D > 1, residuo fuera de ±2) son orientaciones."],
        evolucion="Los atípicos de una sola variable son e33. En vez de quitar datos se les puede dar menos peso: la regresión robusta (e148). El apalancamiento es el término que "
                  "ensancha el intervalo de e137.",
        fuentes=[Fuente(455, "78", 77, "Thus it is the x coordinate that gives the point its position", "la x da la palanca"),
                 Fuente(896, "680", 714, "únicamente la influencia para identificar las observaciones influyentes puede llevar a", "apalancamiento no es influencia"),
                 Fuente(896, "678", 712, "es posible sortear esta dificultad empleando una forma de los residuales", "estudentizados")],
        graficos=[FuenteGrafica("reproduce", Fuente(455, "77", 76, "Regression line with point excluded", "las dos rectas"),
                                "Figure 2.14", "x en el horizontal e y en el vertical",
                                "la nube, el punto de apalancamiento y las dos rectas, con él y sin él; los datos son los ocho de la tabla 15.10 de Anderson et al."),
                  FuenteGrafica("reproduce", Fuente(896, "680", 714, "Diagrama de dispersión obtenido con el conjunto de datos de la tabla 15.10", "los ocho datos"),
                                "FIGURA 15.11", "x en el horizontal e y en el vertical",
                                "los ocho datos con su recta y la recta que queda al quitar (15, 39), que la obra da en la nota")],
    ),
    escenarios=[
        Escenario("influyente", "lejos en x y fuera de la tendencia (15, 22)", {"y8": 22.0},
                  "El apalancamiento es el mismo, 0,91, pero ahora la recta se tumba: la pendiente baja de 1,42 a 0,14 y la distancia de Cook pasa de 20. Su residuo, −1,6, en cambio, es "
                  "pequeño: la recta fue hacia él.",
                  cadena=["misma x: mismo apalancamiento", "↓y₈: fuera de la tendencia", "la recta se inclina hacia el dato", "residuo pequeño, Cook enorme"],
                  fuente=Fuente(455, "78", 77, "exert a good deal of leverage on the regression line, pulling it down toward itself", "punto influyente")),
        Escenario("atipico_al_centro", "un atípico en y, en medio de las x (3, 36)", {"x8": 3.0, "y8": 36.0},
                  "Sin apalancamiento (h = 0,13) el dato apenas cambia la pendiente; lo que delata es el residuo estandarizado, por encima de 2, y el error estándar, que sube.",
                  cadena=["x cerca de la media", "↓ apalancamiento", "la recta casi no gira", "residuo grande: atípico"],
                  fuente=Fuente(455, "78", 77, "If the x coordinate were smaller, putting", "x en la nube")),
        Escenario("mas_lejos", "sobre la tendencia y más lejos (25, 53)", {"x8": 25.0, "y8": 53.0},
                  "El apalancamiento sube a 0,97, pero el dato sigue sobre la recta de los otros: apalancamiento no es influencia.",
                  cadena=["↑ distancia a x̄", "↑h", "y sobre la tendencia", "las dos rectas casi coinciden"],
                  fuente=Fuente(455, "80", 79, "A leverage point is not necessarily influential, but it", "apalancamiento sin influencia")),
    ],
    verificaciones=[
        Verificacion("tabla 15.10 y figura 15.11 de Anderson et al.", _v_anderson),
        Verificacion("salidas de Minitab de las tablas 14.11 y 14.12", _v_minitab),
        Verificacion("las fórmulas frente a quitar cada dato", _v_quitar),
        Verificacion("Butler Trucking: tabla 15.9", _v_butler),
        Verificacion("0 < h < 1 y suma 2", _v_cotas),
    ],
)
