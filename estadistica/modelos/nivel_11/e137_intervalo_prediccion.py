"""simuladores/estadistica/modelos/nivel_11/e137_intervalo_prediccion.py — predicción con la recta estimada (sección XI).

Armand's Pizza Parlors (Anderson et al., sección 14.6): ŷ_p = b₀ + b₁x_p
  confianza para la media:   ŷ_p ± t·s·√(1/n + (x_p − x̄)²/Σ(x_i − x̄)²)
  predicción de un valor:    ŷ_p ± t·s·√(1 + 1/n + (x_p − x̄)²/Σ(x_i − x̄)²)
con n − 2 grados de libertad. `rep` repite el diseño, `ruido` multiplica los residuos y `disp` separa las x de su media; ninguno
de los tres mueve la recta.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_X = np.array([2, 6, 8, 8, 12, 16, 20, 20, 22, 26], float)                   # población de estudiantes, miles (tabla 14.1)
_Y = np.array([58, 105, 88, 118, 117, 137, 157, 169, 149, 202], float)       # ventas trimestrales, miles de dólares


def ajuste(x, y):
    """(b0, b1, s, n, x̄, Sxx) por mínimos cuadrados."""
    n, mx = len(x), float(x.mean())
    sxx = float(((x - mx) ** 2).sum())
    b1 = float(((x - mx) * (y - y.mean())).sum() / sxx)
    b0 = float(y.mean() - b1 * mx)
    e = y - b0 - b1 * x
    return b0, b1, math.sqrt(float((e ** 2).sum()) / (n - 2)), n, mx, sxx


_B0, _B1, _S, _N, _MX, _SXX = ajuste(_X, _Y)
_E = _Y - _B0 - _B1 * _X


def _datos(p):
    """Los diez restaurantes con las x separadas de su media y los residuos agrandados; la recta no cambia."""
    x = _MX + p["disp"] * (_X - _MX)
    return x, _B0 + _B1 * x + p["ruido"] * _E


def _leer(p):
    x, y = _datos(p)
    m = int(round(p["rep"]))
    return ajuste(np.tile(x, m), np.tile(y, m)), p["xp"], p["conf"] / 100


def _margenes(a, xp, c):
    """(t, margen de confianza, margen de predicción) en xp."""
    _b0, _b1, s, n, mx, sxx = a
    t = D.cuantil_t((1 + c) / 2, n - 2)
    h = 1 / n + (np.asarray(xp, float) - mx) ** 2 / sxx
    return t, t * s * np.sqrt(h), t * s * np.sqrt(1 + h)


def _resultados(p):
    a, xp, c = _leer(p)
    b0, b1, s, n, mx, sxx = a
    t, mc, mp = _margenes(a, xp, c)
    h = 1 / n + (xp - mx) ** 2 / sxx
    return {"predicción ŷ en x_p": b0 + b1 * xp, "error estándar de la regresión s": s, "valor crítico t": t,
            "desviación de la media estimada": s * math.sqrt(h), "desviación de un valor individual": s * math.sqrt(1 + h),
            "margen de confianza": float(mc), "margen de predicción": float(mp)}


def _curvas(p):
    a, xp, c = _leer(p)
    b0, b1, _s, n, _mx, _sxx = a
    dx, dy = _datos(p)
    x = np.linspace(min(2.0, xp, dx.min()), max(26.0, xp, dx.max()), 160)
    _t, mc, mp = _margenes(a, x, c)
    y = b0 + b1 * x
    r = _resultados(p)
    nan = [np.nan]
    xp2 = np.concatenate([x, nan, x])
    return {"lineas": {"recta estimada": (x, y, config.DORADO),
                       "límites de confianza de la media": (xp2, np.concatenate([y - mc, nan, y + mc]), config.AZUL2),
                       "límites de predicción de un valor": (xp2, np.concatenate([y - mp, nan, y + mp]), config.ROJO)},
            "puntos": [(float(u), float(v), "") for u, v in zip(dx, dy)] + [(xp, r["predicción ŷ en x_p"], f"{r['predicción ŷ en x_p']:.1f}")],
            "anotacion": (f"$x_p$ = {xp:g},  n = {n},  s = {r['error estándar de la regresión s']:.2f}\n"
                          f"media: ±{r['margen de confianza']:.2f}\n"
                          f"un valor: ±{r['margen de predicción']:.2f}")}


def _ecuaciones_calibradas(p):
    a, xp, c = _leer(p)
    b0, b1, s, n, mx, sxx = a
    r = _resultados(p)
    return [f"\\hat y_p = {b0:.2f} + {b1:.2f}\\,({xp:g}) = {r['predicción ŷ en x_p']:.2f}",
            f"s_{{\\hat y_p}} = {s:.3f}\\,\\sqrt{{\\frac{{1}}{{{n}}} + \\frac{{({xp:g} - {mx:g})^2}}{{{sxx:.0f}}}}} = {r['desviación de la media estimada']:.2f}",
            f"s_{{ind}} = {s:.3f}\\,\\sqrt{{1 + \\frac{{1}}{{{n}}} + \\frac{{({xp:g} - {mx:g})^2}}{{{sxx:.0f}}}}} = {r['desviación de un valor individual']:.2f}",
            f"{r['predicción ŷ en x_p']:.1f} \\pm {r['valor crítico t']:.3f} \\times {r['desviación de un valor individual']:.2f} = {r['predicción ŷ en x_p']:.1f} \\pm {r['margen de predicción']:.2f}"]


_P0 = {"xp": 10.0, "conf": 95.0, "rep": 1.0, "ruido": 1.0, "disp": 1.0}


def _v_armand():
    r = _resultados(_P0)
    ok = abs(_B0 - 60) < 1e-9 and abs(_B1 - 5) < 1e-9 and abs(_S - 13.829) < 1e-3 and abs(_SXX - 568) < 1e-9
    ok = ok and abs(r["desviación de la media estimada"] - 4.95) < 5e-3 and abs(r["desviación de un valor individual"] - 14.69) < 5e-3
    ok = ok and abs(r["margen de confianza"] - 11.415) < 0.02 and abs(r["margen de predicción"] - 33.875) < 0.02
    return ok, f"ŷ = 60 + 5x, s = {_S:.3f}; en 10: 110 ± {r['margen de confianza']:.2f} y 110 ± {r['margen de predicción']:.2f} (Anderson et al.: 11,415 y 33,875)"


def _v_cobertura():
    """Simulando muestras nuevas de y con la recta verdadera 60 + 5x: los dos intervalos cubren el 95% de lo suyo."""
    g, reps = np.random.default_rng(137), 20000
    y = 60 + 5 * _X + g.normal(0, 13.829, (reps, 10))
    b1 = ((_X - _MX) * y).sum(1) / _SXX
    b0 = y.mean(1) - b1 * _MX
    s = np.sqrt(((y - b0[:, None] - b1[:, None] * _X) ** 2).sum(1) / 8)
    t, h = D.cuantil_t(0.975, 8), 1 / 10 + 16 / 568
    yh = b0 + 10 * b1
    nuevo = 110 + g.normal(0, 13.829, reps)
    cm, cv = float(np.mean(np.abs(yh - 110) <= t * s * np.sqrt(h))), float(np.mean(np.abs(yh - nuevo) <= t * s * np.sqrt(1 + h)))
    mal = float(np.mean(np.abs(yh - nuevo) <= t * s * np.sqrt(h)))
    tol = 4 * math.sqrt(0.0475 / reps)
    return abs(cm - 0.95) < tol and abs(cv - 0.95) < tol and mal < 0.65, \
        f"cubren: media {100 * cm:.1f}%, valor nuevo {100 * cv:.1f}%; el de la media solo contiene al valor nuevo el {100 * mal:.0f}%"


def _v_minimo():
    """El margen es menor en x̄: se busca en una malla; y crece a los dos lados."""
    a, _xp, c = _leer(_P0)
    x = np.linspace(0, 40, 4001)
    _t, mc, mp = _margenes(a, x, c)
    i, j = x[int(np.argmin(mc))], x[int(np.argmin(mp))]
    return abs(i - 14) < 0.011 and abs(j - 14) < 0.011 and np.all(np.diff(mc[x >= 14]) > 0), f"margen mínimo en x = {i:.2f} y {j:.2f}; x̄ = 14"


def _v_recta_fija():
    """`rep`, `ruido` y `disp` no mueven la recta, y hacen con s y Sxx lo que dice el álgebra."""
    peor = 0.0
    for m, k, d in ((3, 1.0, 1.0), (1, 1.7, 1.0), (1, 1.0, 0.6), (4, 0.5, 1.4)):
        (b0, b1, s, n, _mx, sxx), _q, _c = _leer({"xp": 10, "conf": 95, "rep": m, "ruido": k, "disp": d})
        peor = max(peor, abs(b0 - 60), abs(b1 - 5), abs(sxx - m * d * d * 568), abs(s - k * _S * math.sqrt(8 * m / (10 * m - 2))), abs(n - 10 * m))
    return peor < 1e-9, f"b₀ = 60 y b₁ = 5 en las cuatro combinaciones; s y Σ(x − x̄)² como el álgebra (error {peor:.0e})"


def _v_limite():
    """Con muchos datos el margen de la media se va a cero y el de predicción se queda en z·σ."""
    a, _xp, c = _leer(dict(_P0, rep=4000.0))
    _t, mc, mp = _margenes(a, 10.0, c)
    return float(mc) < 0.2 and abs(float(mp) - 1.96 * a[2]) < 0.1, f"n = 40 000: ±{float(mc):.2f} para la media y ±{float(mp):.2f} para un valor (z·s = {1.96 * a[2]:.2f})"


MODELO = Modelo(
    id="e137", nivel=11, nombre="Predicción: intervalo para la media y para un valor",
    xlabel="Población de estudiantes (miles)", ylabel="Ventas trimestrales (miles de dólares)",
    parametros=[
        Parametro("xp", _P0["xp"], 0, 40, 1, "Valor x_p", grupo="predicción", unidad="miles de estudiantes", definicion="valor de x para el que se predice; los datos van de 2 a 26"),
        Parametro("conf", _P0["conf"], 50, 99, 1, "Confianza", grupo="predicción", unidad="%", definicion="probabilidad de que el intervalo contenga lo que promete"),
        Parametro("rep", _P0["rep"], 1, 20, 1, "Veces que se repite el diseño", grupo="datos", unidad="veces", definicion="cuántas veces se tienen los diez restaurantes: n = 10 por este número"),
        Parametro("ruido", _P0["ruido"], 0.25, 2, 0.05, "Tamaño de los residuos", grupo="datos", unidad="veces", definicion="por cuánto se multiplican las distancias de los datos a la recta"),
        Parametro("disp", _P0["disp"], 0.5, 1.5, 0.05, "Separación de las x", grupo="datos", unidad="veces", definicion="por cuánto se multiplica la distancia de cada x a la media"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="La recta da el mismo número para la media de muchos restaurantes y para uno solo: ¿por qué el intervalo de uno solo es mucho más ancho?",
        contexto="Una cadena de pizzerías estima sus ventas trimestrales a partir del tamaño del campus cercano. Con la misma recta se puede estimar la venta media de todos los "
                 "locales de un campus de 10 000 estudiantes o predecir la de un local concreto.",
        autores="Ejemplo de Armand's Pizza Parlors, de Anderson et al.",
        supuestos=["La relación es lineal en el rango de los datos.", "Errores independientes, normales, de media 0 y varianza constante.", "El valor que se predice sale del mismo modelo."],
        variables=[("ŷ_p", "predicción — endógena"), ("s, x̄, Σ(x_i − x̄)²", "resumen de los datos"), ("x_p, n, confianza", "exógenas")],
        ecuaciones=[
            Ecuacion("s^2_{\\hat y_p} = s^2\\left[\\frac{1}{n} + \\frac{(x_p - \\bar x)^2}{\\sum (x_i - \\bar x)^2}\\right]", "varianza de la media estimada", "lo que no se sabe de la recta: crece al alejarse de x̄",
                     Fuente(896, "595", 629, "La fórmula para estimar la varianza de", "varianza de la media"), "(14.22)", relacion="literal"),
            Ecuacion("\\hat y_p \\pm t_{\\alpha/2}\\,s_{\\hat y_p}", "intervalo de confianza para la media", "n − 2 grados de libertad",
                     Fuente(896, "595", 629, "A continuación se presenta la fórmula general para obtener un intervalo de confianza", "intervalo de confianza"), "(14.24)", relacion="literal"),
            Ecuacion("s^2_{ind} = s^2\\left[1 + \\frac{1}{n} + \\frac{(x_p - \\bar x)^2}{\\sum (x_i - \\bar x)^2}\\right]", "varianza de un valor individual", "la de la recta más la de los datos alrededor de ella",
                     Fuente(896, "597", 631, "Para obtener un intervalo de predicción, es necesario determinar primero la varianza", "varianza de un valor"), "(14.25)", relacion="literal"),
            Ecuacion("\\hat y_p \\pm t_{\\alpha/2}\\,s_{ind}", "intervalo de predicción", "siempre más ancho que el de la media",
                     Fuente(896, "597", 631, "La fórmula general para un intervalo de predicción es la siguiente", "intervalo de predicción"), "(14.27)", relacion="literal")],
        derivacion=["\\hat y_p - E(y_p) = (\\bar y - E(\\bar y)) + (b_1 - \\beta_1)\\,(x_p - \\bar x)",
                    "Var(\\hat y_p) = \\frac{\\sigma^2}{n} + (x_p - \\bar x)^2\\,\\frac{\\sigma^2}{\\sum (x_i - \\bar x)^2}",
                    "Var(y_p - \\hat y_p) = \\sigma^2 + Var(\\hat y_p) = \\sigma^2\\left[1 + \\frac{1}{n} + \\frac{(x_p - \\bar x)^2}{\\sum (x_i - \\bar x)^2}\\right]"],
        intuicion="Hay dos dudas: dónde está la recta y a qué distancia de ella caerá el nuevo dato. Más datos resuelven la primera; la segunda es del fenómeno y no baja de s.",
        equilibrio="Las dos bandas son más estrechas en x̄ y se abren a los lados; al crecer n, la de la media se cierra y la de predicción se queda en ±t·s.",
        limitaciones=["Fuera del rango de los datos la fórmula sigue dando un intervalo, pero nada asegura que la recta valga.",
                      "Si la varianza no es constante, la banda de predicción engaña.",
                      "`rep`, `ruido` y `disp` son experimentos sobre los datos de la obra, no datos nuevos (calibración ilustrativa)."],
        evolucion="Es el intervalo de e91 llevado a una recta. Qué datos mandan sobre la recta lo dice el apalancamiento (e150): el término entre corchetes de la media es el "
                  "apalancamiento de x_p.",
        fuentes=[Fuente(896, "598", 632, "ferencia refleja el hecho de que se puede estimar con más precisión la media", "por qué es más ancho"),
                 Fuente(896, "566", 600, "Diagrama de dispersión de la población de estudiantes y ventas", "los datos")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "598", 632, "Intervalos de confianza y de predicción para las ventas y que corresponden a valores dados", "las dos bandas"),
                                "FIGURA 14.9", "población de estudiantes en el horizontal y ventas trimestrales en el vertical",
                                "la recta estimada, los límites de confianza y los de predicción; se añaden los diez datos y el punto de la predicción")],
    ),
    escenarios=[
        Escenario("mas_datos", "diez veces el mismo diseño (n = 100)", {"rep": 10.0},
                  "El margen de la media baja de 11,4 a 2,8; el de predicción, solo de 33,9 a 25,0, porque la dispersión de los restaurantes sigue ahí.",
                  cadena=["↑n", "la recta se conoce mejor", "↓ margen de la media", "el margen de predicción no baja de t·s"],
                  fuente=Fuente(715, "469", 493, "Manteniéndose todo lo demás constante, cuanto mayor es el tamaño de la muestra", "tamaño de muestra")),
        Escenario("lejos_de_la_media", "un campus de 40 000 estudiantes", {"xp": 40.0},
                  "Ningún dato pasa de 26: el intervalo se ensancha y, además, se está suponiendo que la recta sigue siendo válida ahí.",
                  cadena=["↑ distancia a x̄", "↑ (x_p − x̄)²", "↑ los dos márgenes", "extrapolación: la recta puede no valer"],
                  fuente=Fuente(715, "469", 493, "No se recomienda extrapolar la ecuación de regresión fuera del rango de los datos", "extrapolación")),
        Escenario("mas_dispersion", "residuos el doble de grandes", {"ruido": 2.0},
                  "s se duplica y los dos márgenes con él: cuanto más lejos caen los datos de la recta, más imprecisa es toda la inferencia.",
                  cadena=["↑ residuos", "↑s", "↑ margen de la media", "↑ margen de predicción"],
                  fuente=Fuente(715, "469", 493, "más imprecisa será nuestra inferencia", "varianza del error")),
        Escenario("x_mas_juntas", "campus de tamaños parecidos (la mitad de separación)", {"disp": 0.5},
                  "Con las x apretadas la pendiente se conoce peor y las bandas se abren al alejarse de 14: en x_p = 10 el margen de la media sube de 11,4 a 14,7.",
                  cadena=["↓ separación de las x", "↓ Σ(x_i − x̄)²", "pendiente menos precisa", "↑ márgenes lejos de x̄"],
                  fuente=Fuente(715, "469", 493, "rango de valores de esta variable, lo que nos permite hacer estimaciones más preci", "separación de las x")),
    ],
    verificaciones=[
        Verificacion("Armand's Pizza Parlors, cifra a cifra", _v_armand),
        Verificacion("cobertura de los dos intervalos por simulación", _v_cobertura),
        Verificacion("el margen es mínimo en x̄", _v_minimo),
        Verificacion("los experimentos no mueven la recta", _v_recta_fija),
        Verificacion("límite con muchos datos", _v_limite),
    ],
)
