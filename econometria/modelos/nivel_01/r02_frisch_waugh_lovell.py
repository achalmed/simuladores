"""simuladores/econometria/modelos/nivel_01/r02_frisch_waugh_lovell.py — teorema de Frisch, Waugh y Lovell (sección I).

y = β₁x₁ + β₂x₂ + u con corr(x₁, x₂) = ρ. El coeficiente de x₁ en la regresión múltiple es la pendiente entre los residuos
de y y los de x₁, ambos tras regresarlos sobre x₂ (y la constante):  b₁ = (X₁'M₂X₁)⁻¹X₁'M₂y.
La pendiente simple difiere en b₂·δ₁, con δ₁ la pendiente de x₂ sobre x₁ (Wooldridge 3.23). La figura superpone la nube
original (en desviaciones) y la de los residuos: el alumno ve cómo «descontar» x₂ cambia la recta, y hasta su signo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_01.r01_mco_geometria import _GREENE, _mco
import config

_NMAX = 120
_rng = np.random.default_rng(_mc.SEMILLA + 2)
_Z1, _Z2, _E = (_rng.standard_normal(_NMAX) for _ in range(3))


def _muestra(p):
    n, r = int(round(p["n"])), p["rho"]
    x1 = _Z1[:n] - _Z1[:n].mean()
    x1 = x1 / x1.std()
    v = _Z2[:n] - _Z2[:n].mean()
    v = v - (v @ x1) / (x1 @ x1) * x1                  # ortogonal a x₁: la correlación muestral es exactamente ρ
    x2 = r * x1 + np.sqrt(1 - r * r) * v / v.std()
    return x1, x2, p["beta1"] * x1 + p["beta2"] * x2 + p["sigma"] * _E[:n]


def _partes(p):
    """(residuos de x₁ y de y tras x₂, b₁, b₂, pendiente simple, δ₁)."""
    x1, x2, y = _muestra(p)
    u = np.ones_like(x1)
    Q = np.column_stack([u, x2])
    rx, ry = _mco(Q, x1)[1], _mco(Q, y)[1]
    b, _ = _mco(np.column_stack([u, x1, x2]), y)
    simple = _mco(np.column_stack([u, x1]), y)[0][1]
    delta = _mco(np.column_stack([u, x1]), x2)[0][1]
    return rx, ry, float(b[1]), float(b[2]), float(simple), float(delta)


def _resultados(p):
    rx, ry, b1, b2, simple, delta = _partes(p)
    x1, x2, y = _muestra(p)
    fwl = float(rx @ ry / (rx @ rx))
    e = ry - fwl * rx
    return {"b₁ de la regresión múltiple": b1, "b₁ con los residuos (FWL)": fwl, "b₁ de la regresión simple": simple,
            "b₂ de la regresión múltiple": b2, "δ₁ (pendiente de x₂ sobre x₁)": delta, "simple − múltiple = b₂·δ₁": simple - b1,
            "correlación parcial de y y x₁": float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry))),
            "variación de x₁ que queda tras x₂ (%)": float(100 * (rx @ rx) / np.sum((x1 - x1.mean()) ** 2)),
            "error estándar de b₁": float(np.sqrt(e @ e / (len(e) - 3) / (rx @ rx)))}


def _curvas(p):
    rx, ry, b1, b2, simple, delta = _partes(p)
    x1, x2, y = _muestra(p)
    xc, yc = x1 - x1.mean(), y - y.mean()
    ancho, alto = np.ptp(xc), np.ptp(yc)
    m1, m2 = np.array([xc.min(), xc.max()]), np.array([rx.min(), rx.max()])
    return {"lineas": {"datos (en desviaciones)": (*_mc.cruces(xc, yc, 0.005 * ancho, 0.008 * alto), config.GRIS),
                       "residuos tras descontar $x_2$": (*_mc.cruces(rx, ry, 0.005 * ancho, 0.008 * alto), config.AZUL2),
                       "pendiente simple": (m1, simple * m1, config.ROJO),
                       "pendiente parcial (FWL)": (m2, b1 * m2, config.VERDE)},
            "anotacion": (f"simple {simple:.3f};  parcial $b_1 = {b1:.3f}$  (verdadera {p['beta1']:.2f})\n"
                          f"diferencia $= b_2\\,\\delta_1 = {b2:.3f} \\times {delta:.3f} = {b2 * delta:.3f}$\n"
                          f"queda {100 * float(rx @ rx) / float(xc @ xc):.0f} % de la variación de $x_1$")}


def _ecuaciones_calibradas(p):
    rx, ry, b1, b2, simple, delta = _partes(p)
    return [f"y = {p['beta1']:.2f}\\,x_1 + {p['beta2']:.2f}\\,x_2 + u, \\quad \\rho_{{12}} = {p['rho']:.2f}",
            f"b_1 = \\frac{{\\sum \\tilde x_1 \\tilde y}}{{\\sum \\tilde x_1^2}} = "
            f"\\frac{{{float(rx @ ry):.2f}}}{{{float(rx @ rx):.2f}}} = {b1:.3f}",
            f"{simple:.3f} = {b1:.3f} + {b2:.3f} \\times ({delta:.3f})"]


_P0 = {"n": 60.0, "beta1": -0.8, "beta2": 1.5, "rho": 0.7, "sigma": 0.6}


def _v_teorema():
    """Igualdad exacta de coeficientes y de residuos con K₁ = 2 y K₂ = 4 regresores, en 200 diseños al azar."""
    rng = np.random.default_rng(1)
    peor = 0.0
    for _ in range(200):
        X1 = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
        X2 = rng.normal(size=(30, 2)) + 0.8 * X1[:, 1:3]
        y = rng.normal(size=30) * 3
        b, e = _mco(np.column_stack([X1, X2]), y)
        Xt = np.column_stack([_mco(X1, X2[:, j])[1] for j in range(2)])
        g, et = _mco(Xt, _mco(X1, y)[1])
        peor = max(peor, np.abs(b[4:] - g).max(), np.abs(e - et).max())
    return peor < 1e-10, f"mismos coeficientes y mismos residuos en 200 diseños (error máximo {peor:.0e})"


def _v_greene():
    """Greene (p. 29): la pendiente del PNB pasa de 0,184078 (sola) a 0,653723 al descontar la tendencia."""
    y, t, g = _GREENE[:, 0], _GREENE[:, 1], _GREENE[:, 2]
    u = np.ones(15)
    Q = np.column_stack([u, t])
    rg, ry = _mco(Q, g)[1], _mco(Q, y)[1]
    parcial = float(rg @ ry / (rg @ rg))
    simple = _mco(np.column_stack([u, g]), y)[0][1]
    byt = _mco(Q, y)[0][1]
    ok = abs(parcial - 0.653723) < 2e-6 and abs(simple - 0.184078) < 2e-6 and abs(byt - 0.0057286) < 1e-6
    return ok, f"parcial {parcial:.6f} (Greene 0,653723); simple {simple:.6f} (0,184078); tendencia sola {byt:.7f} (0,0057286)"


def _v_identidad():
    peor = 0.0
    for rho in (-0.9, 0.0, 0.4, 0.95):
        for b2 in (-2.0, 0.0, 1.5):
            _rx, _ry, m1, m2, simple, delta = _partes(dict(_P0, rho=rho, beta2=b2))
            peor = max(peor, abs(simple - m1 - m2 * delta))
    return peor < 1e-11, f"simple = b₁ + b₂·δ₁ en 12 combinaciones (error máximo {peor:.0e})"


def _v_error_estandar():
    """El error estándar de la regresión de residuos, con n − K grados de libertad, es el de (X'X)⁻¹."""
    x1, x2, y = _muestra(_P0)
    X = np.column_stack([np.ones_like(x1), x1, x2])
    b, e = _mco(X, y)
    directo = float(np.sqrt(e @ e / (len(y) - 3) * np.linalg.inv(X.T @ X)[1, 1]))
    r = _resultados(_P0)["error estándar de b₁"]
    ingenuo = r * np.sqrt((len(y) - 3) / (len(y) - 1))
    return abs(directo - r) < 1e-12 and ingenuo < r, \
        f"ee(b₁) = {directo:.5f} por las dos vías; contando n − 1 grados de libertad saldría {ingenuo:.5f}, menor que el correcto"


def _v_ortogonal():
    """Con X₁'X₂ = 0 la regresión simple ya da el coeficiente múltiple (teorema 3.1 de Greene)."""
    x1, x2, y = _muestra(_P0)
    Q = np.column_stack([np.ones_like(x1), x1])
    x2o = _mco(Q, x2)[1]
    b, _ = _mco(np.column_stack([Q, x2o]), y)
    s, _ = _mco(Q, y)
    return np.abs(b[:2] - s).max() < 1e-11, f"con x₂ ortogonal a x₁: múltiple {b[1]:.4f} = simple {s[1]:.4f}"


MODELO = Modelo(
    id="r02", nivel=1, nombre="Frisch-Waugh-Lovell: qué mide un coeficiente parcial",
    xlabel="$x_1$ (en desviaciones, o su residuo tras $x_2$)", ylabel="$y$ (en desviaciones, o su residuo)",
    parametros=[
        Parametro("beta1", _P0["beta1"], -2, 2, 0.1, "Efecto verdadero de x₁, β₁", grupo="proceso generador",
                  unidad="u. de y por u. de x₁", definicion="cambio de la media de y por una unidad de x₁ con x₂ fijo"),
        Parametro("beta2", _P0["beta2"], -2, 2, 0.1, "Efecto verdadero de x₂, β₂", grupo="proceso generador",
                  unidad="u. de y por u. de x₂", definicion="cambio de la media de y por una unidad de x₂ con x₁ fijo"),
        Parametro("rho", _P0["rho"], -0.95, 0.95, 0.05, "Correlación entre regresores ρ", grupo="diseño", unidad="—",
                  definicion="correlación de x₁ y x₂ en la muestra (el diseño la fija exacta)"),
        Parametro("n", _P0["n"], 15, _NMAX, 5, "Tamaño de la muestra n", grupo="diseño", unidad="observaciones",
                  definicion="número de observaciones de la muestra"),
        Parametro("sigma", _P0["sigma"], 0.1, 3, 0.1, "Desviación del error σ", grupo="proceso generador",
                  unidad="u. de y", definicion="tamaño típico de lo que no explican los regresores"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué hace exactamente una regresión múltiple cuando dice «manteniendo constante x₂», si nadie mantuvo "
                 "constante nada en los datos?",
        contexto="Frisch y Waugh (1933) notaron que con series de tiempo da lo mismo incluir la tendencia como regresor "
                 "que quitarla antes de regresar. El teorema, que lleva también el nombre de Lovell (1963), vale para "
                 "cualquier grupo de regresores.",
        autores="Frisch y Waugh (1933); Lovell (1963).",
        supuestos=["Las dos regresiones usan la misma muestra y la misma constante.",
                   "x₁ no es combinación exacta de x₂ (rango completo).",
                   "Es álgebra: no supone nada del error ni de la causalidad."],
        variables=[("b_1, b_2", "coeficientes de la regresión múltiple"),
                   ("\\tilde x_1 = \\hat r_1, \\; \\tilde y", "residuos de x₁ y de y tras regresarlos sobre x₂ y la constante"),
                   ("\\delta_1", "pendiente de x₂ sobre x₁"),
                   ("\\beta_1, \\beta_2, \\rho, \\sigma", "proceso generador — exógenos")],
        ecuaciones=[
            Ecuacion("y = X_1\\beta_1 + X_2\\beta_2 + \\varepsilon", "regresión particionada",
                     "dos grupos de regresores: el que interesa y los controles",
                     Fuente(955, "32", 74, "Suppose that the regression involves two sets of variables"), "s. n.", relacion="literal",
                     notacion="ε → u"),
            Ecuacion("b_1 = (X_1'M_2X_1)^{-1}(X_1'M_2y)", "coeficiente parcial", "M₂ deja solo lo que x₂ no explica",
                     Fuente(1674, "70", 79, "These are algebraic expressions for the sub-coefficient estimates from"), "(3.34)", relacion="literal"),
            Ecuacion("b_1 = \\frac{\\sum \\hat r_{i1} y_i}{\\sum \\hat r_{i1}^2}", "regresión de residuos",
                     "r̂ es el residuo de x₁ sobre x₂: la pendiente de la nube azul de la figura (con ỹ en vez de y sale la misma)",
                     Fuente(1208, "69", 93, "the OLS residuals from a simple regression of x1 on x2"), "(3.22)", relacion="literal"),
            Ecuacion("\\tilde b_1 = b_1 + b_2\\,\\tilde\\delta_1", "simple y múltiple",
                     "lo que la regresión simple atribuye a x₁ pero es de x₂; δ₁ es la pendiente de x₂ sobre x₁",
                     Fuente(1208, "69", 93, "is the slope coefficient from the simple regression of xi2 on xi1"), "(3.23)", relacion="literal"),
        ],
        derivacion=["X_1'X_1 b_1 + X_1'X_2 b_2 = X_1'y",
                    "X_2'X_1 b_1 + X_2'X_2 b_2 = X_2'y \\;\\Rightarrow\\; b_2 = (X_2'X_2)^{-1}X_2'(y - X_1b_1)",
                    "X_1'(I - P_2)X_1\\,b_1 = X_1'(I - P_2)\\,y",
                    "M_2 = I - P_2, \\quad M_2 = M_2M_2 = M_2'",
                    "b_1 = \\left[(M_2X_1)'(M_2X_1)\\right]^{-1}(M_2X_1)'(M_2y)"],
        intuicion="Controlar por x₂ es comparar solo la parte de x₁ que x₂ no predice con la parte de y que x₂ no "
                  "predice. Si x₁ y x₂ van muy juntas, queda poca variación propia de x₁ y todo el coeficiente se apoya "
                  "en esa poca. La nube original y la de residuos pueden tener pendientes de signo contrario.",
        equilibrio="Simple y múltiple coinciden solo si b₂ = 0 o si x₁ y x₂ son ortogonales en la muestra (δ₁ = 0).",
        limitaciones=["«Manteniendo constante» es una operación algebraica, no un experimento: si falta otra variable, "
                      "el coeficiente parcial también está sesgado (r06).",
                      "Al regresar residuos a mano, el programa cuenta mal los grados de libertad del error estándar.",
                      "Regresar solo x₁ sobre x₂ y usar y sin depurar da el mismo b₁, pero no los mismos residuos.",
                      "Datos simulados con calibración ilustrativa."],
        evolucion="Es la base del sesgo por variable omitida (r06), de la inflación de la varianza (r10) y de los "
                  "efectos fijos, que son un FWL con una dicótoma por individuo.",
        fuentes=[Fuente(955, "33", 75, "the subvector b2 is the set of coefficients obtained when the residuals from",
                        "el teorema 3.2 (Frisch-Waugh-Lovell)"),
                 Fuente(955, "34", 76, "noted that in a time-series setting, the same results were obtained whether",
                        "el origen: la tendencia como regresor o quitada antes"),
                 Fuente(1208, "69", 93, "the part of xi1 that is uncorrelated with xi2",
                        "qué son los residuos y la ecuación (3.23)"),
                 Fuente(1674, "70", 79, "may be equivalently computed by either the OLS regression (3.32) or via",
                        "teorema 3.15.1: coeficientes y residuos iguales")],
        graficos=[
            FuenteGrafica("deriva", Fuente(1208, "69", 93, "we can then do a simple regression of y"), "(3.22)",
                          "residuo de x₁ tras x₂ (o x₁ en desviaciones) en el horizontal; residuo de y (o y en "
                          "desviaciones) en el vertical",
                          "la nube y la recta de residuos salen de (3.22) y la de la regresión simple de (3.23); ninguna "
                          "obra consultada dibuja la regresión parcial (Davidson y MacKinnon, figuras 2.12 y 2.13, dibujan "
                          "los vectores)",
                          busqueda=[1208, 1203, 955, 1674, 455, 319, 865, 1785, 726, 513, 340]),
        ],
    ),
    escenarios=[
        Escenario("regresores_ortogonales", "x₁ y x₂ no se correlacionan (ρ = 0)", {"rho": 0.0},
                  "Las dos nubes tienen la misma pendiente: sin correlación en la muestra, la regresión simple no "
                  "le atribuye a x₁ nada que sea de x₂. Descontar x₂ solo quita ruido vertical.",
                  cadena=["ρ = 0", "δ₁ = 0", "b₂·δ₁ = 0", "simple = múltiple"],
                  fuente=Fuente(955, "33", 75, "two sets of variables are orthogonal, then the separate coefficient vectors")),
        Escenario("casi_gemelos", "x₁ y x₂ casi iguales (ρ = 0,95)", {"rho": 0.95},
                  "Queda apenas una décima parte de la variación de x₁: la pendiente parcial se apoya en una nube "
                  "muy estrecha y su error estándar pasa de 0,11 a 0,24.",
                  cadena=["↑ρ", "↓variación propia de x₁", "↓Σx̃₁²", "↑error estándar de b₁"],
                  fuente=Fuente(1208, "84", 108, "a high degree of linear relationship between x1 and x2 can lead to large variances")),
        Escenario("control_irrelevante", "x₂ no afecta a y (β₂ = 0)", {"beta2": 0.0},
                  "Descontar x₂ mueve poco la pendiente (de −0,82 a −0,72): b₂ es cercano a cero (−0,14) y la diferencia "
                  "b₂·δ₁ baja de 0,95 a −0,10. No es cero exacto porque b₂ se estima con ruido.",
                  cadena=["β₂ = 0", "b₂ cerca de 0", "b₂·δ₁ cerca de 0", "la simple no confunde"],
                  fuente=Fuente(1208, "69", 93, "The partial effect of x2 on y^ is zero in the sample")),
        Escenario("confusion_contraria", "correlación negativa (ρ = −0,7)", {"rho": -0.7},
                  "Ahora lo que la regresión simple arrastra de x₂ empuja hacia abajo: con ρ = 0,7 la simple tenía "
                  "el signo contrario al de la parcial; con ρ = −0,7 tiene el mismo y la exagera.",
                  cadena=["ρ < 0", "δ₁ < 0", "b₂·δ₁ < 0", "simple por debajo de la parcial"],
                  fuente=Fuente(955, "30", 72, "can be quite different. They need not even have the same sign")),
    ],
    verificaciones=[
        Verificacion("teorema FWL exacto con varios regresores", _v_teorema),
        Verificacion("ejemplo resuelto de Greene (inversión, PNB y tendencia)", _v_greene),
        Verificacion("simple = múltiple + b₂·δ₁ (Wooldridge 3.23)", _v_identidad),
        Verificacion("mismo error estándar con n − K grados de libertad", _v_error_estandar),
        Verificacion("regresores ortogonales: simple = múltiple", _v_ortogonal),
    ],
)
