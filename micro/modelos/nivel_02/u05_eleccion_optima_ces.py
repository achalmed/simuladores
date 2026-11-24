"""simuladores/micro/modelos/nivel_02/u05_eleccion_optima_ces.py — elección óptima del consumidor con utilidad CES (sección II).

Ejemplo 1.1 de Jehle y Reny:
  max (x1^ρ + x2^ρ)^(1/ρ)   sujeto a  p1·x1 + p2·x2 ≤ y,   0 ≠ ρ < 1
  demandas:  x_i = p_i^(r−1)·y / (p1^r + p2^r),   r = ρ/(ρ − 1)        (E.10) y (E.11)
σ = 1/(1 − ρ) es la elasticidad de sustitución: ρ → −∞ da proporciones fijas, ρ → 0 la Cobb-Douglas y ρ → 1 los
sustitutos perfectos. Reúne restricción presupuestaria, curvas de indiferencia, TMS, Lagrange y complementarios y
sustitutos como escenarios. El deslizador de ρ no pasa por 0, donde la forma no está definida.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p1, p2, y, rho):
    r = rho / (rho - 1)
    D = p1 ** r + p2 ** r
    return p1 ** (r - 1) * y / D, p2 ** (r - 1) * y / D


def _utilidad(x1, x2, rho):
    return (x1 ** rho + x2 ** rho) ** (1 / rho)


def _indiferencia(u, x1, rho):
    """x2 de la curva de nivel u (nan donde la curva no existe)."""
    with np.errstate(all="ignore"):
        k = u ** rho - x1 ** rho
        return np.where(k > 0, np.abs(k) ** (1 / rho), np.nan)


def _resultados(p):
    p1, p2, y, rho = p["p1"], p["p2"], p["y"], p["rho"]
    x1, x2 = _demanda(p1, p2, y, rho)
    U, w, s = _utilidad(x1, x2, rho), p1 * x1 / y, 1 / (1 - rho)
    return {"cantidad x1*": x1, "cantidad x2*": x2, "parte del gasto en el bien 1": w,
            "TMS en el óptimo": (x1 / x2) ** (rho - 1), "precio relativo p1/p2": p1 / p2,
            "utilidad": U, "multiplicador λ (utilidad por un sol más)": U / y,
            "elasticidad de sustitución σ": s, "elasticidad-precio compensada de x1": -(1 - w) * s}


def _curvas(p):
    p1, p2, y, rho = p["p1"], p["p2"], p["y"], p["rho"]
    x1, x2 = _demanda(p1, p2, y, rho)
    mx, my = y / p1, y / p2
    x = np.concatenate([np.linspace(0.004, 0.3, 160), np.linspace(0.3, 1.25, 160)[1:]]) * mx
    recortar = lambda c: np.where(c <= 1.25 * my, c, np.nan)
    U, Um = _utilidad(x1, x2, rho), _utilidad(mx / 2, my / 2, rho)
    t = np.linspace(0, 1, 50)
    return {"lineas": {"restricción presupuestaria": (mx * t, my * (1 - t), config.AZUL2),
                       "$U_2$: la del óptimo": (x, recortar(_indiferencia(U, x, rho)), config.ROJO),
                       "$U_1$: la de gastar a medias": (x, recortar(_indiferencia(Um, x, rho)), config.GRIS),
                       "$U_3$: inalcanzable": (x, recortar(_indiferencia(1.2 * U, x, rho)), config.VERDE)},
            "equilibrio": (x1, x2), "puntos": [(mx / 2, my / 2, "mitad y mitad")],
            "anotacion": (f"TMS $= p_1/p_2 = {p1 / p2:.2f}$\ngasto en el bien 1: {100 * p1 * x1 / y:.0f} %\n"
                          f"$\\sigma = {1 / (1 - rho):.2f}$")}


def _ecuaciones_calibradas(p):
    x1, x2 = _demanda(p["p1"], p["p2"], p["y"], p["rho"])
    return [f"${p['p1']:.1f}\\,x_1 + {p['p2']:.1f}\\,x_2 = {p['y']:.0f}$",
            f"$(x_1/x_2)^{{{p['rho'] - 1:.2f}}} = {p['p1'] / p['p2']:.2f}, \\quad r = {p['rho'] / (p['rho'] - 1):.2f}, \\quad \\sigma = {1 / (1 - p['rho']):.2f}$",
            f"$x_1^* = {x1:.2f}, \\quad x_2^* = {x2:.2f}$"]


_P0 = {"p1": 2.0, "p2": 1.0, "y": 100.0, "rho": 0.5}


def _v_nicholson():
    """Ejemplo 4.2 de Nicholson: δ = 0,5 (4.32) y δ = −1 (4.36)."""
    peor = 0.0
    for px, py in ((1.0, 4.0), (3.0, 2.0), (0.5, 0.9)):
        I = 8.0
        peor = max(peor, abs(_demanda(px, py, I, .5)[0] - I / (px * (1 + px / py))),
                   abs(_demanda(px, py, I, -1.0)[0] - I / (px * (1 + (py / px) ** .5))))
    return peor < 1e-12, f"error máximo frente a (4.32) y (4.36): {peor:.1e}"


def _v_busqueda():
    """Ninguna cesta de la recta presupuestaria (400 000 puntos) da más utilidad que la fórmula."""
    peor, d = -1e9, 0.0
    for rho in (-4.9, -1.0, -0.1, 0.5, 0.8):
        x1, x2 = _demanda(2.0, 1.0, 100.0, rho)
        g = np.linspace(1e-3, 50 - 1e-3, 400001)
        u = _utilidad(g, 100 - 2 * g, rho)
        peor, d = max(peor, float(u.max() / _utilidad(x1, x2, rho) - 1)), max(d, abs(float(g[int(np.argmax(u))]) - x1))
    return peor < 1e-12 and d < 2e-3, f"mejora máxima {peor:.1e}; distancia al máximo de la malla {d:.1e}"


def _v_lagrange():
    """Las condiciones (E.2) y (E.3) con λ = U/y, y λ como derivada numérica de la utilidad máxima."""
    peor = 0.0
    for rho in (-1.0, 0.2, 0.8):
        x1, x2 = _demanda(2.0, 1.0, 100.0, rho)
        lam, k = _utilidad(x1, x2, rho) / 100, (x1 ** rho + x2 ** rho) ** (1 / rho - 1)
        V = lambda y: _utilidad(*_demanda(2.0, 1.0, y, rho), rho)
        peor = max(peor, abs(k * x1 ** (rho - 1) / (2 * lam) - 1), abs(k * x2 ** (rho - 1) / lam - 1),
                   abs((V(100.5) - V(99.5)) / lam - 1))
    return peor < 1e-9, f"error relativo máximo {peor:.1e}"


def _v_elasticidades():
    """Compensada −(1 − s1)σ (Nicholson, 5.56) y σ = 1/(1 − ρ), frente a diferencias numéricas."""
    peor, h = 0.0, 1e-5
    for rho in (-1.0, 0.2, 0.5):
        x = lambda q: _demanda(q, 1.0, 100.0, rho)
        rr = _resultados(dict(_P0, rho=rho))
        num = (np.log(x(2 * np.exp(h))[0]) - np.log(x(2 * np.exp(-h))[0])) / (2 * h)       # sin compensar
        razon = lambda q: np.log(x(q)[1] / x(q)[0])
        peor = max(peor, abs(num + rr["parte del gasto en el bien 1"] - rr["elasticidad-precio compensada de x1"]),
                   abs((razon(2 * np.exp(h)) - razon(2 * np.exp(-h))) / (2 * h) - rr["elasticidad de sustitución σ"]))
    return peor < 1e-8, f"error máximo {peor:.1e}"


def _v_lineas():
    """Cada curva dibujada tiene utilidad constante (U, la de gastar a medias y 1,2·U), y U2 no baja de la restricción."""
    peor = 0.0
    for rho in (-1.0, 0.2, 0.5):
        c = _curvas(dict(_P0, rho=rho))
        U = _utilidad(*c["equilibrio"], rho)
        for etq, nivel in (("$U_2$: la del óptimo", U), ("$U_1$: la de gastar a medias", _utilidad(25.0, 50.0, rho)),
                           ("$U_3$: inalcanzable", 1.2 * U)):
            x, y, _c = c["lineas"][etq]
            v = np.isfinite(y)
            peor = max(peor, float(np.max(np.abs(_utilidad(x[v], y[v], rho) / nivel - 1))))
        x, y, _c = c["lineas"]["$U_2$: la del óptimo"]
        v = np.isfinite(y)
        peor = max(peor, float(np.max(100 - 2 * x[v] - y[v])) / 100)
    return peor < 1e-9, f"error relativo máximo {peor:.1e}"


MODELO = Modelo(
    id="u05", nivel=2, nombre="Elección óptima del consumidor con utilidad CES",
    xlabel="Cantidad del bien 1 ($x_1$)", ylabel="Cantidad del bien 2 ($x_2$)",
    parametros=[
        Parametro("p1", _P0["p1"], 0.5, 5, 0.1, "Precio del bien 1", grupo="restricción", unidad="S/",
                  definicion="lo que cuesta una unidad del bien 1"),
        Parametro("p2", _P0["p2"], 0.5, 5, 0.1, "Precio del bien 2", grupo="restricción", unidad="S/",
                  definicion="lo que cuesta una unidad del bien 2"),
        Parametro("y", _P0["y"], 40, 200, 5, "Ingreso y", grupo="restricción", unidad="S/",
                  definicion="lo que el consumidor puede gastar en los dos bienes"),
        Parametro("rho", _P0["rho"], -4.9, 0.8, 0.3, "Parámetro de sustitución ρ", grupo="preferencias",
                  definicion="cuanto mayor, más fácil es reemplazar un bien por otro: σ = 1/(1 − ρ)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con un ingreso dado, ¿qué combinación de bienes conviene, y cuánto depende la respuesta de lo fácil que sea "
                 "cambiar un bien por otro?",
        contexto="Los marginalistas de la década de 1870 explicaron el valor con la utilidad de la última unidad; Slutsky (1915) y Hicks "
                 "(1939) rehicieron la teoría de la demanda sin una utilidad medible. La forma CES la introdujeron Arrow y sus "
                 "compañeros en 1961, como función de producción.",
        autores="Slutsky (1915) y Hicks (1939), según Jehle y Reny; Arrow, Chenery, Minhas y Solow (1961), según Nicholson.",
        supuestos=["Preferencias monótonas y convexas, representadas por una utilidad CES.",
                   "El consumidor gasta todo el ingreso y toma los precios como dados.",
                   "Bienes perfectamente divisibles; sin ahorro ni incertidumbre.",
                   "Preferencias homotéticas: la proporción consumida no depende del ingreso."],
        variables=[("x_1, x_2, λ", "cantidades y utilidad marginal del ingreso — endógenas"),
                   ("p_1, p_2, y", "precios e ingreso — exógenas"), ("ρ", "sustitución — preferencias")],
        ecuaciones=[
            Ecuacion("\\max_{x_1, x_2}\\ (x_1^{\\rho} + x_2^{\\rho})^{1/\\rho} \\quad s.t. \\quad p_1 x_1 + p_2 x_2 - y \\leq 0", "problema del consumidor",
                     "la utilidad CES y lo que se puede pagar",
                     Fuente(1654, "25", 42, "The consumer’s problem is to find a non-negative consumption bundle solving"), "(E.1)", relacion="literal"),
            Ecuacion("(x_1^{\\rho} + x_2^{\\rho})^{(1/\\rho)-1}\\,x_1^{\\rho-1} - \\lambda\\,p_1 = 0", "condición de primer orden del bien 1",
                     "la utilidad marginal por sol es λ; lo mismo para el bien 2 en (E.3)",
                     Fuente(1654, "25", 42, "the following equations must hold at the solution values"), "(E.2)", relacion="literal"),
            Ecuacion("x_1(p, y) = \\frac{p_1^{r-1}\\,y}{p_1^r + p_2^r}", "demanda del bien 1",
                     "con r = ρ/(ρ − 1); la del bien 2 es (E.11)",
                     Fuente(1654, "26", 43, "can simplify (E.8) and (E.9) and write the Marshallian demands as"), "(E.10)", relacion="literal"),
            Ecuacion("\\sigma = \\frac{1}{1-\\delta}", "elasticidad de sustitución",
                     "cuánto cambia la proporción consumida por cada 1 % de precio relativo",
                     Fuente(794, "104", 122, "Una forma de medir la posibilidad de sustitución es mediante la elasticidad de sustitución"), "s. n.", relacion="literal",
                     notacion="δ → ρ")],
        derivacion=["\\frac{x_1^{\\rho-1}}{x_2^{\\rho-1}} = \\frac{p_1}{p_2} \\quad (\\mathrm{E.2\\ entre\\ E.3})",
                    "x_1 = x_2\\,(\\frac{p_1}{p_2})^{1/(\\rho-1)}",
                    "y = p_1 x_1 + p_2 x_2 = x_2\\,[p_1^{\\rho/(\\rho-1)} + p_2^{\\rho/(\\rho-1)}]\\,p_2^{-1/(\\rho-1)}",
                    "r = \\frac{\\rho}{\\rho-1} \\quad\\Rightarrow\\quad x_1 = \\frac{p_1^{r-1}\\,y}{p_1^r + p_2^r}"],
        intuicion="Si el último sol gastado en el bien 1 diera más satisfacción que en el bien 2, convendría pasar gasto de uno "
                  "a otro. El óptimo es donde ya no hay nada que ganar moviendo un sol. Lo que cambia con σ es cuánto se "
                  "mueve la cesta cuando cambian los precios: casi nada con complementarios, de golpe con sustitutos.",
        equilibrio="El punto de tangencia es único porque la curva de indiferencia es estrictamente convexa. La cesta «mitad y "
                   "mitad» del gráfico cuesta lo mismo y está en una curva más baja (salvo que coincida con el óptimo).",
        limitaciones=["La CES es homotética: no puede dar bienes inferiores ni lujos (véase u07).",
                      "Los dos bienes pesan lo mismo y hay un solo σ para todos los precios e ingresos.",
                      "Calibración ilustrativa."],
        evolucion="u06 separa el efecto de un cambio de precio en sustitución e ingreso; u07 deriva demandas con bienes "
                  "inferiores; u08 pregunta qué elecciones son compatibles con esta teoría; u11 usa la misma forma en la empresa.",
        fuentes=[Fuente(1654, "25", 42, "You can easily verify that this utility function represents preferences",
                        "el ejemplo 1.1: utilidad CES y su lagrangiano"),
                 Fuente(1654, "26", 43, "the solutions to the consumer’s problem (E.1), are the consumer’s Marshallian demand functions",
                        "las demandas CES"),
                 Fuente(794, "104", 122, "Una forma de medir la posibilidad de sustitución es mediante la elasticidad de sustitución",
                        "σ = 1/(1 − δ) y los casos δ = 0,5 y δ = −1 del ejemplo 4.2"),
                 Fuente(794, "145", 163, "casos basados en la función de utilidad con CES tienen una elasticidad ingreso unitaria",
                        "elasticidades-precio de la CES")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "97", 115, "El punto C representa el nivel de utilidad más alto que puede alcanzar el individuo"), "FIGURA 4.2",
                                ejes="cantidad de x (aquí x1) en el horizontal y de y (aquí x2) en el vertical",
                                como="la restricción y U1, U2 y U3; U2 es tangente, U1 pasa por la cesta de gastar a medias y U3 da 20 % más")],
    ),
    escenarios=[
        Escenario("menos_sustitucion", "menos sustitución que la Cobb-Douglas (ρ = −1, σ = 0,5)", {"rho": -1.0},
                  "Es el caso 2 de Nicholson: la demanda responde menos al precio y el gasto en el bien caro pesa más.",
                  cadena=["↓ρ", "↓σ", "la proporción responde menos al precio", "↑ gasto en el bien caro"],
                  fuente=Fuente(794, "104", 122, "una función de demanda con menos posibilidad de sustitución que la Cobb-Douglas")),
        Escenario("casi_fijas", "casi proporciones fijas (ρ = −4,9)", {"rho": -4.9},
                  "La curva de indiferencia es casi una escuadra: los bienes se consumen casi en la misma cantidad.",
                  cadena=["ρ muy negativo", "σ cerca de 0", "curva en escuadra", "x₁ cerca de x₂"],
                  fuente=Fuente(794, "85", 103, "y en el caso de las proporciones fijas")),
        Escenario("casi_sustitutos", "casi sustitutos perfectos (ρ = 0,8, σ = 5)", {"rho": 0.8},
                  "La curva de indiferencia es casi recta: con el bien 1 al doble de precio, casi todo el gasto se va al bien 2.",
                  cadena=["ρ cerca de 1", "↑σ", "curva casi recta", "↓x₁ y ↑x₂", "el gasto huye del bien caro"],
                  fuente=Fuente(794, "85", 103, "Es evidente que el caso de los sustitutos perfectos corresponde al caso limitante")),
        Escenario("alza_precio", "el precio del bien 1 sube de 2 a 3", {"p1": 3.0},
                  "Con σ = 2, cuanto más alto es el precio relativo del bien 1, menor es la porción del ingreso que se gasta en él.",
                  cadena=["↑p₁", "recta más inclinada", "TMS sube hasta p₁/p₂", "↓x₁, ↑x₂", "↓ gasto en el bien 1"],
                  fuente=Fuente(794, "104", 122, "tanto menor será la porción de los ingresos que gaste en ese bien")),
    ],
    verificaciones=[
        Verificacion("demandas de Nicholson (ejemplo 4.2, casos 1 y 2)", _v_nicholson),
        Verificacion("ninguna cesta de la recta supera al óptimo (malla)", _v_busqueda),
        Verificacion("condiciones (E.2) y (E.3) y λ", _v_lagrange),
        Verificacion("elasticidad-precio y de sustitución por diferencias", _v_elasticidades),
        Verificacion("las curvas dibujadas son de utilidad constante y U2 es tangente", _v_lineas),
    ],
)
