"""simuladores/econometria/modelos/nivel_01/r01_mco_geometria.py — mínimos cuadrados ordinarios y su geometría (sección I).

Una muestra de y = β₀ + β₁x + u. Los coeficientes de MCO minimizan S(b) = (y − Xb)'(y − Xb):
  ecuaciones normales  X'X b = X'y,   solución  b = (X'X)⁻¹X'y,   residuos con X'e = 0
Geometría: ŷ = Py es la proyección ortogonal de y sobre el espacio de las columnas de X y e = My lo que queda fuera;
Pitágoras da SST = SSE + SSR y R² = cos²θ. El alumno propone otra pendiente y ve cuánto sube la suma de cuadrados:
S(b) = SSR + (b − b₁)²·Σ(x − x̄)². La notación SST, SSE, SSR es la de Wooldridge (Greene llama SSR a la suma explicada).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_B0, _XM, _NMAX = 2.0, 10.0, 60
_rng = np.random.default_rng(_mc.SEMILLA + 7)
_Z, _E = _rng.standard_normal(_NMAX), _rng.standard_normal(_NMAX)

# Tabla 3.1 de Greene (p. 29): inversión real, tendencia, PNB real, tasa de interés, inflación.
_GREENE = np.array([
    [.161, 1, 1.058, 5.16, 4.40], [.172, 2, 1.088, 5.87, 5.15], [.158, 3, 1.086, 5.95, 5.37], [.173, 4, 1.122, 4.88, 4.99],
    [.195, 5, 1.186, 4.50, 4.16], [.217, 6, 1.254, 6.44, 5.75], [.199, 7, 1.246, 7.83, 8.82], [.163, 8, 1.232, 6.25, 9.31],
    [.195, 9, 1.298, 5.50, 5.21], [.231, 10, 1.370, 5.46, 5.83], [.257, 11, 1.439, 7.46, 7.40],
    [.259, 12, 1.479, 10.28, 8.64], [.225, 13, 1.474, 11.77, 9.31], [.241, 14, 1.503, 13.42, 9.44],
    [.204, 15, 1.475, 11.02, 5.99]])


def _mco(X, y):
    """b = (X'X)⁻¹X'y por las ecuaciones normales, y los residuos."""
    b = np.linalg.solve(X.T @ X, X.T @ y)
    return b, y - X @ b


def _muestra(p):
    n = int(round(p["n"]))
    x = _XM + p["dx"] * _Z[:n]
    return x, _B0 + p["beta1"] * x + p["sigma"] * _E[:n]


def _resultados(p):
    x, y = _muestra(p)
    b, e = _mco(np.column_stack([np.ones_like(x), x]), y)
    yc = y - y.mean()
    sst, ssr = float(yc @ yc), float(e @ e)
    sxx = float(np.sum((x - x.mean()) ** 2))
    r2 = 1 - ssr / sst
    return {"ordenada b₀": float(b[0]), "pendiente b₁ (MCO)": float(b[1]), "SST = Σ(y − ȳ)²": sst,
            "SSE (explicada)": sst - ssr, "SSR (residuos)": ssr, "R²": r2,
            "ángulo θ entre y − ȳ y ŷ − ȳ (grados)": float(np.degrees(np.arccos(np.sqrt(min(1.0, max(0.0, r2)))))),
            "SSR con la pendiente propuesta": ssr + (p["bc"] - float(b[1])) ** 2 * sxx}


def _curvas(p):
    x, y = _muestra(p)
    b, e = _mco(np.column_stack([np.ones_like(x), x]), y)
    r = _resultados(p)
    malla = np.linspace(x.min(), x.max(), 60)
    prop = y.mean() + p["bc"] * (malla - x.mean())
    return {"lineas": {"residuos $e_i$": (*_mc.palitos(x, b[0] + b[1] * x, y), config.GRIS),
                       "recta de MCO": (malla, b[0] + b[1] * malla, config.AZUL2),
                       "recta propuesta": (malla, prop, config.ROJO)},
            "puntos": [(float(a), float(c), "") for a, c in zip(x, y)] + [(float(x.mean()), float(y.mean()), "$(\\bar x, \\bar y)$")],
            "anotacion": (f"$b_1 = {b[1]:.3f}$  (verdadera {p['beta1']:.2f}),  $R^2 = {r['R²']:.3f}$\n"
                          f"SSR: MCO {r['SSR (residuos)']:.1f};  propuesta {r['SSR con la pendiente propuesta']:.1f}\n"
                          f"SST $= {r['SST = Σ(y − ȳ)²']:.1f}$ = SSE + SSR")}


def _ecuaciones_calibradas(p):
    x, y = _muestra(p)
    b, e = _mco(np.column_stack([np.ones_like(x), x]), y)
    n = len(x)
    return [f"y = {_B0:.0f} + {p['beta1']:.2f}\\,x + u, \\quad \\sigma = {p['sigma']:.2f}, \\quad n = {n}",
            f"\\hat y = {b[0]:.3f} + {b[1]:.3f}\\,x",
            f"S(b) = {float(e @ e):.2f} + {float(np.sum((x - x.mean()) ** 2)):.2f}\\,(b - {b[1]:.3f})^2",
            f"R^2 = 1 - \\frac{{{float(e @ e):.2f}}}{{{float(np.sum((y - y.mean()) ** 2)):.2f}}} = {1 - float(e @ e) / float(np.sum((y - y.mean()) ** 2)):.3f}"
            f" = \\cos^2({_resultados(p)['ángulo θ entre y − ȳ y ŷ − ȳ (grados)']:.1f}°)"]


_P0 = {"n": 25.0, "beta1": 0.8, "sigma": 2.0, "dx": 2.5, "bc": 0.0}


def _v_greene():
    """Ejemplo resuelto de Greene: ecuación de inversión con los datos de su tabla 3.1 (pp. 28-30)."""
    u, y = np.ones(15), _GREENE[:, 0]
    b3, _ = _mco(np.column_stack([u, _GREENE[:, 1:3]]), y)
    b5, _ = _mco(np.column_stack([u, _GREENE[:, 1:]]), y)
    ok = (np.allclose(b3, [-0.500639, -0.0171984, 0.653723], atol=6e-6)
          and np.allclose(b5, [-0.50907, -0.01658, 0.67038, -0.002326, -0.00009401], atol=6e-6))
    return ok, (f"tres regresores: {np.array2string(b3, precision=5)}; cinco: {np.array2string(b5, precision=5)} — "
                "los de Greene con todas sus cifras")


def _v_proyeccion():
    x, y = _muestra(_P0)
    X = np.column_stack([np.ones_like(x), x, x ** 2])
    P = X @ np.linalg.solve(X.T @ X, X.T)
    M = np.eye(len(x)) - P
    b, e = _mco(X, y)
    peor = max(np.abs(P - P.T).max(), np.abs(P @ P - P).max(), np.abs(P @ X - X).max() / np.abs(X).max(),
               abs(np.trace(P) - 3), np.abs(P @ y - X @ b).max(), np.abs(M @ y - e).max())
    ortog = np.abs(X.T @ e).max() / np.abs(X.T @ y).max()
    return peor < 1e-7 and ortog < 1e-10, \
        f"P simétrica e idempotente, PX = X, traza 3, Py = Xb, My = e (error {peor:.0e}); X'e relativo {ortog:.0e}"


def _v_minimo():
    """Se busca el mínimo sin usar la fórmula: malla fina de pendientes y ordenadas."""
    x, y = _muestra(_P0)
    b, e = _mco(np.column_stack([np.ones_like(x), x]), y)
    d0, d1 = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-0.2, 0.2, 201))
    s = np.mean((y[:, None, None] - (b[0] + d0) - (b[1] + d1) * x[:, None, None]) ** 2, axis=0) * len(x)
    k = np.unravel_index(np.argmin(s), s.shape)
    identidad = abs(_resultados(_P0)["SSR con la pendiente propuesta"]
                    - float(np.sum((y - y.mean() - _P0["bc"] * (x - x.mean())) ** 2)))
    ok = abs(d0[k]) < 1e-9 and abs(d1[k]) < 1e-9 and s.min() >= e @ e - 1e-9 and identidad < 1e-8
    return ok, (f"en 40 401 rectas la mejor es la de MCO (SSR {s.min():.4f} = {float(e @ e):.4f}); "
                f"S(b) = SSR + (b − b₁)²Sxx (error {identidad:.0e})")


def _v_pitagoras():
    peor = 0.0
    for sigma in (0.5, 2.0, 6.0):
        p = dict(_P0, sigma=sigma)
        x, y = _muestra(p)
        b, e = _mco(np.column_stack([np.ones_like(x), x]), y)
        aj = b[0] + b[1] * x
        r = _resultados(p)
        cos = float((y - y.mean()) @ (aj - y.mean())
                    / np.sqrt(((y - y.mean()) @ (y - y.mean())) * ((aj - y.mean()) @ (aj - y.mean()))))
        peor = max(peor, abs(r["SST = Σ(y − ȳ)²"] - float(np.sum((aj - y.mean()) ** 2)) - float(e @ e)),
                   abs(r["R²"] - cos ** 2), abs(r["R²"] - np.corrcoef(y, aj)[0, 1] ** 2),
                   abs(np.cos(np.radians(r["ángulo θ entre y − ȳ y ŷ − ȳ (grados)"])) - cos))
    return peor < 1e-9, f"SST = SSE + SSR y R² = cos²θ = corr(y, ŷ)² con σ = 0,5, 2 y 6 (error {peor:.0e})"


MODELO = Modelo(
    id="r01", nivel=1, nombre="Mínimos cuadrados: ecuaciones normales, proyección y R²",
    xlabel="Regresor ($x$)", ylabel="Variable dependiente ($y$)",
    parametros=[
        Parametro("n", _P0["n"], 5, _NMAX, 1, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="número de pares (x, y) observados"),
        Parametro("beta1", _P0["beta1"], -2, 2, 0.1, "Pendiente verdadera β₁", grupo="proceso generador",
                  unidad="u. de y por u. de x", definicion="cuánto sube la media de y por cada unidad más de x"),
        Parametro("sigma", _P0["sigma"], 0.2, 6, 0.2, "Desviación del error σ", grupo="proceso generador",
                  unidad="u. de y", definicion="tamaño típico de lo que x no explica"),
        Parametro("dx", _P0["dx"], 0.5, 4, 0.25, "Dispersión de x", grupo="muestra", unidad="u. de x",
                  definicion="desviación estándar con que se generan los valores del regresor"),
        Parametro("bc", _P0["bc"], -3, 3, 0.1, "Pendiente que propones", grupo="tu recta",
                  unidad="u. de y por u. de x",
                  definicion="pendiente de una recta cualquiera que pasa por las medias; con 0 su SSR es la SST"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="De todas las rectas posibles, ¿por qué la de mínimos cuadrados deja residuos que no se parecen en nada "
                 "a los regresores, y qué mide entonces R²?",
        contexto="Legendre publicó el método en 1805 para resolver sistemas con más ecuaciones que incógnitas, un "
                 "problema corriente en las mediciones astronómicas; Gauss, que lo publicó en 1809, lo derivó del modelo "
                 "de regresión con errores normales. La lectura geométrica, que lo "
                 "resume en una proyección, hace evidentes propiedades que con sumatorias parecen casualidades.",
        autores="Legendre (1805); Gauss (1809). Notación matricial moderna: la de Greene y Davidson y MacKinnon.",
        supuestos=["X tiene rango completo de columnas: ningún regresor es combinación exacta de los demás.",
                   "X incluye la constante: sin ella los residuos no suman cero y SST = SSE + SSR no se cumple.",
                   "El ajuste minimiza la suma de cuadrados de los residuos verticales.",
                   "Aquí no se usa ningún supuesto sobre el error: son propiedades algebraicas de cualquier muestra."],
        variables=[("y, X", "datos: variable dependiente y regresores (con constante)"),
                   ("b", "coeficientes de mínimos cuadrados"),
                   ("e, \\hat y", "residuos y valores ajustados"),
                   ("SST, SSE, SSR", "suma de cuadrados total, explicada y residual"),
                   ("\\theta", "ángulo entre la desviación de y y la de su ajuste")],
        ecuaciones=[
            Ecuacion("S(b_0) = (y - Xb_0)'(y - Xb_0)", "criterio",
                     "suma de los cuadrados de los residuos que deja un vector de coeficientes cualquiera",
                     Fuente(955, "27", 69, "the sum of squares in (3-1) requires us to choose b0 to"), "(3-2)", relacion="literal"),
            Ecuacion("X'X\\,b = X'y", "ecuaciones normales",
                     "condición de primer orden: los residuos son ortogonales a cada regresor",
                     Fuente(955, "28", 70, "b satisfies the least squares normal equations"), "(3-5)", relacion="literal"),
            Ecuacion("b = (X'X)^{-1}X'y", "solución", "existe y es única si X tiene rango completo de columnas",
                     Fuente(955, "28", 70, "which follows from the full column rank assumption"), "(3-6)", relacion="literal"),
            Ecuacion("\\hat y = X(X'X)^{-1}X'y = Py", "proyección",
                     "el ajuste es la sombra de y sobre el espacio de las columnas de X",
                     Fuente(955, "31", 73, "The matrix P is a projection matrix"), "(3-16)", relacion="literal"),
            Ecuacion("R^2 = 1 - \\frac{e'e}{y'M^0y}", "bondad de ajuste",
                     "parte de la variación de y alrededor de su media que recogen los regresores",
                     Fuente(955, "41", 83, "We can now obtain a measure of how well the regression line fits the data"), "(3-26)", relacion="literal",
                     notacion="e'e → SSR; y'M⁰y → SST (Greene llama SSR a la suma explicada)"),
            Ecuacion("R^2 = \\frac{\\Vert P_Xy \\Vert^2}{\\Vert y \\Vert^2} = \\cos^2\\theta", "coseno al cuadrado",
                     "con las variables en desviaciones, θ es el ángulo entre y y su ajuste",
                     Fuente(455, "75", 74, "is the angle between y and"), "(2.54)", relacion="literal",
                     notacion="aquí y se toma en desviaciones de su media: es el R² centrado (2.56) de la misma obra"),
        ],
        derivacion=["S(b) = y'y - 2\\,y'Xb + b'X'X\\,b",
                    "\\frac{\\partial S}{\\partial b} = -2X'y + 2X'X\\,b = 0",
                    "b = (X'X)^{-1}X'y, \\quad X'e = 0",
                    "y - Xb_0 = e + X(b - b_0) \\;\\Rightarrow\\; S(b_0) = e'e + (b - b_0)'X'X(b - b_0)",
                    "b_0: \\mathrm{\\ recta\\ por\\ } (\\bar x, \\bar y): \\; S = SSR + (b_1 - b_{10})^2\\sum (x - \\bar x)^2",
                    "y = Py + My, \\quad M = I - P, \\quad (Py)'(My) = 0",
                    "\\mathrm{con\\ constante:}\\; \\Vert y - \\bar y \\Vert^2 = \\Vert \\hat y - \\bar y \\Vert^2 + \\Vert e \\Vert^2"],
        intuicion="El vector y apunta a un lugar al que los regresores no llegan. Lo mejor que pueden hacer es llegar "
                  "justo debajo: la sombra de y sobre su espacio. Lo que queda, el residuo, es perpendicular; si no lo "
                  "fuera, todavía habría algo que aprovechar moviendo los coeficientes.",
        equilibrio="El mínimo es único si X tiene rango completo: la matriz 2X'X de segundas derivadas es definida "
                   "positiva y S(b) es un paraboloide.",
        limitaciones=["El álgebra no dice que b estime bien β: para eso hacen falta supuestos sobre el error (r03, r04).",
                      "R² nunca baja al añadir regresores: no sirve para elegir entre modelos de distinto tamaño (r09).",
                      "Un solo dato extremo puede mover mucho la recta, porque los residuos entran al cuadrado.",
                      "Datos simulados con calibración ilustrativa (ordenada 2, media de x igual a 10)."],
        evolucion="Con varios regresores cada coeficiente es una pendiente entre residuos (r02); su distribución en el "
                  "muestreo está en r03, r04 y r05.",
        fuentes=[Fuente(955, "27", 69, "The least squares coefficient vector minimizes the sum of squared residuals",
                        "el criterio S(b)"),
                 Fuente(955, "28", 70, "b satisfies the least squares normal equations",
                        "X'Xb = X'y, unicidad y el ejemplo de inversión (tabla 3.1)"),
                 Fuente(455, "61", 60, "represented by a right-angled triangle, with y as the hypotenuse",
                        "la descomposición ortogonal y Pitágoras"),
                 Fuente(1674, "65", 74, "it creates the fitted values in a least-squares regression",
                        "la matriz de proyección P (matriz sombrero)"),
                 Fuente(1674, "61", 70, "The method of least-squares was first published in 1805 by the French",
                        "Legendre y el problema de las ecuaciones sobrantes"),
                 Fuente(1674, "76", 85, "proposed the normal regression model, and derived the least squares estimator",
                        "Gauss: publicado en 1809")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1208, "28", 52, "Fitted values and residuals"), "Figure 2.4",
                          "x en el horizontal, y en el vertical",
                          "los puntos, la recta de MCO y los residuos verticales; la recta propuesta es el valor hipotético"
                          " de los coeficientes de Hayashi (p. 15), que pasa por las medias"),
        ],
    ),
    escenarios=[
        Escenario("tu_mejor_recta", "propones justo la pendiente verdadera (0,8)", {"bc": 0.8},
                  "La SSR de la pendiente verdadera es mayor que la de MCO: en esta muestra, MCO se ajusta al ruido"
                  " mejor que la propia verdad. El estimado depende de la muestra y solo por casualidad coincide "
                  "con β.",
                  cadena=["b = β₁", "b ≠ b₁ por el ruido", "S(b) = SSR + (b − b₁)²Sxx", "SSR mayor que la mínima"],
                  fuente=Fuente(513, "15", 14, "the OLS estimate b is in general different from the true value")),
        Escenario("mas_ruido", "el error se triplica (σ de 2 a 6)", {"sigma": 6.0},
                  "Los puntos quedan lejos de la recta: los residuos crecen, la sombra de y sobre el espacio de x "
                  "se acorta y R² cae aunque la relación verdadera sea la misma.",
                  cadena=["↑σ", "residuos más dispersos", "↑SSR", "↑ángulo θ", "↓R² = cos²θ"],
                  fuente=Fuente(1785, "48", 74, "The larger this quantity is, the more dispersed are the residuals")),
        Escenario("poca_variacion", "x apenas varía (dispersión de 2,5 a 0,5)", {"dx": 0.5},
                  "La varianza de la pendiente es σ²/Σ(x − x̄)²: con x concentrada la recta se apoya en muy poco y "
                  "b₁ queda lejos de la pendiente verdadera, con el mismo ruido.",
                  cadena=["↓dispersión de x", "↓Σ(x − x̄)²", "↑varianza de b₁", "b₁ más lejos de β₁", "↓R²"],
                  fuente=Fuente(955, "59", 101, "The greater the variation in x, the smaller this variance")),
    ],
    verificaciones=[
        Verificacion("ejemplo resuelto de Greene (ecuación de inversión)", _v_greene),
        Verificacion("P es proyección ortogonal y X'e = 0", _v_proyeccion),
        Verificacion("MCO es el mínimo de S(b), buscado en malla", _v_minimo),
        Verificacion("Pitágoras: SST = SSE + SSR y R² = cos²θ", _v_pitagoras),
    ],
)
