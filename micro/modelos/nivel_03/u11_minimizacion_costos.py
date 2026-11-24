"""simuladores/micro/modelos/nivel_03/u11_minimizacion_costos.py — minimización de costos con CES (sección III).

  min v·k + w·l   sujeto a  q = (k^ρ + l^ρ)^(1/ρ),     σ = 1/(1 − ρ)       (Nicholson, ejemplos 8.1 y 8.2, con γ = 1)
  óptimo:  TTS = w/v   y   k/l = (w/v)^σ                                    (8.5) y (8.15)
  costo:   C(v, w, q) = q·(v^(1−σ) + w^(1−σ))^(1/(1−σ))                     (8.26)
Reúne isocuanta, isocosto, tasa técnica de sustitución, senda de expansión, demandas condicionadas, lema de Shephard y
elasticidad de sustitución entre factores. El deslizador de ρ no pasa por 0, donde la forma no está definida.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _unitario(w, v, rho):
    """Costo mínimo de una unidad de producto (8.26)."""
    r = rho / (rho - 1)                                      # = 1 − σ
    return (v ** r + w ** r) ** (1 / r)


def _factores(w, v, q, rho):
    """(l, k) que producen q al menor costo (Jehle y Reny, E.3 y E.4)."""
    r = rho / (rho - 1)
    D = (v ** r + w ** r) ** (-1 / rho)
    return q * w ** (r - 1) * D, q * v ** (r - 1) * D


def _producir(l, k, rho):
    return (k ** rho + l ** rho) ** (1 / rho)


def _isocuanta(q, l, rho):
    with np.errstate(all="ignore"):
        z = q ** rho - l ** rho
        return np.where(z > 0, np.abs(z) ** (1 / rho), np.nan)


def _igual(p):
    """Cantidad de cada factor si se usan k = l: q = (2·l^ρ)^(1/ρ)."""
    return p["q"] * 2 ** (-1 / p["rho"])


def _resultados(p):
    w, v, q, rho = p["w"], p["v"], p["q"], p["rho"]
    l, k = _factores(w, v, q, rho)
    C = w * l + v * k
    return {"trabajo l*": l, "capital k*": k, "capital por trabajador": k / l, "costo mínimo": C,
            "costo promedio = costo marginal": C / q, "parte del trabajo en el costo": w * l / C,
            "elasticidad de sustitución σ": 1 / (1 - rho), "sobrecosto con la técnica k = l (%)": 100 * ((w + v) * _igual(p) / C - 1)}


def _curvas(p):
    w, v, q, rho = p["w"], p["v"], p["q"], p["rho"]
    l, k = _factores(w, v, q, rho)
    C, n = w * l + v * k, _igual(p)
    Cq = (w + v) * n
    ancho, alto = 1.1 * max(Cq / w, 1.6 * n, 1.5 * l), 1.1 * max(Cq / v, 1.3 * n)
    x = np.concatenate([np.linspace(.002, .15, 200), np.linspace(.15, 1, 240)[1:]]) * ancho
    iso = _isocuanta(q, x, rho)
    e = min(ancho / l, alto / k) * np.array([0, 1.0])
    return {"lineas": {f"isocuanta $q = {q:.0f}$": (x, np.where(iso <= alto, iso, np.nan), config.ROJO),
                       "isocosto mínimo": (np.array([0, C / w]), np.array([C / v, 0]), config.AZUL2),
                       "isocosto de la técnica $k = l$": (np.array([0, Cq / w]), np.array([Cq / v, 0]), config.GRIS),
                       "senda de expansión": (l * e, k * e, config.VERDE)},
            "equilibrio": (l, k), "puntos": [(n, n, "técnica $k = l$")],
            "anotacion": (f"TTS $= w/v = {w / v:.2f}$\ncosto mínimo: {C:.0f}\ncon $k = l$: {Cq:.0f}")}


def _ecuaciones_calibradas(p):
    w, v, q, rho = p["w"], p["v"], p["q"], p["rho"]
    l, k = _factores(w, v, q, rho)
    return [f"$C = {v:.1f}\\,k + {w:.1f}\\,l$",
            f"$k/l = ({w / v:.2f})^{{{1 / (1 - rho):.2f}}} = {k / l:.2f}$",
            f"$l^* = {l:.2f}, \\quad k^* = {k:.2f}$",
            f"$C = {q:.0f}\\,({v:.1f}^{{{rho / (rho - 1):.2f}}} + {w:.1f}^{{{rho / (rho - 1):.2f}}})^{{{(rho - 1) / rho:.2f}}} = {w * l + v * k:.1f}$"]


_P0 = {"w": 12.0, "v": 3.0, "q": 40.0, "rho": -1.0}


def _v_nicholson():
    """k/l = (w/v)^σ con w/v = 4: 2 si σ = 0,5 y 16 si σ = 2; cuando ρ → 0 da 4, la Cobb-Douglas del ejemplo 8.1."""
    f = lambda rho: np.divide(*_factores(12.0, 3.0, 40.0, rho)[::-1])
    cd = (f(-1e-3) + f(1e-3)) / 2
    return np.allclose([f(-1.0), f(.5)], [2, 16]) and abs(cd - 4) < 1e-3, f"σ = 0,5: {f(-1.0):.0f}; σ = 2: {f(.5):.0f}; σ → 1: {cd:.3f}"


def _v_busqueda():
    """El costo (8.26) frente a la búsqueda a lo largo de la isocuanta."""
    peor = 0.0
    for rho in (-2.5, -1.0, 0.2, 0.5):
        l, k = _factores(12.0, 3.0, 40.0, rho)
        x = np.geomspace(l / 30, l * 30, 400001)
        g = 12 * x + 3 * _isocuanta(40.0, x, rho)
        peor = max(peor, abs(float(np.nanmin(g)) / (40 * _unitario(12.0, 3.0, rho)) - 1), abs(_producir(l, k, rho) / 40 - 1))
    return peor < 1e-9, f"error relativo máximo {peor:.1e}"


def _v_shephard():
    """Las demandas condicionadas son las derivadas del costo respecto de los precios de los factores."""
    peor, h = 0.0, 1e-5
    for rho in (-2.5, -0.1, 0.5):
        C = lambda w, v: 40 * _unitario(w, v, rho)
        l, k = _factores(12.0, 3.0, 40.0, rho)
        peor = max(peor, abs((C(12 + h, 3) - C(12 - h, 3)) / (2 * h) / l - 1), abs((C(12, 3 + h) - C(12, 3 - h)) / (2 * h) / k - 1))
    return peor < 1e-7, f"error relativo máximo {peor:.1e}"


def _v_sigma():
    """d ln(k/l)/d ln(w/v) = σ, y el costo es homogéneo de grado uno en precios."""
    peor, h = 0.0, 1e-5
    for rho in (-4.0, -0.1, 0.8):
        f = lambda w: np.log(np.divide(*_factores(w, 3.0, 40.0, rho)[::-1]))
        peor = max(peor, abs((f(12 * np.exp(h)) - f(12 * np.exp(-h))) / (2 * h) - 1 / (1 - rho)),
                   abs(_unitario(24.0, 6.0, rho) / _unitario(12.0, 3.0, rho) - 2))
    return peor < 1e-7, f"error máximo {peor:.1e}"


def _v_lineas():
    """La isocuanta dibujada produce q, los isocostos cuestan lo que dicen y la senda es óptima en otros productos."""
    peor = 0.0
    for rho in (-1.0, 0.2, 0.5):
        p = dict(_P0, rho=rho)
        L = list(_curvas(p)["lineas"].values())
        x, y, _c = L[0]
        v = np.isfinite(y)
        C, n = _resultados(p)["costo mínimo"], _curvas(p)["puntos"][0][0]
        peor = max(peor, float(np.max(np.abs(_producir(x[v], y[v], rho) / 40 - 1))), abs(_producir(n, n, rho) / 40 - 1),
                   float(np.max(np.abs(12 * L[1][0] + 3 * L[1][1] - C))) / C, float(np.max(np.abs(12 * L[2][0] + 3 * L[2][1] - 15 * n))) / C)
        l, k = _factores(12.0, 3.0, 17.0, rho)
        peor = max(peor, abs(k / l / (L[3][1][1] / L[3][0][1]) - 1), max(0.0, float(np.max(C - 12 * x[v] - 3 * y[v]))) / C)
    return peor < 1e-9, f"error relativo máximo {peor:.1e}"


MODELO = Modelo(
    id="u11", nivel=3, nombre="Minimización de costos: isocuanta, isocosto y elasticidad de sustitución",
    xlabel="Trabajo ($l$)", ylabel="Capital ($k$)",
    parametros=[
        Parametro("w", _P0["w"], 2, 20, 0.5, "Salario w", grupo="precios", unidad="S/ por hora",
                  definicion="lo que cuesta una hora de trabajo"),
        Parametro("v", _P0["v"], 1, 12, 0.5, "Alquiler del capital v", grupo="precios", unidad="S/ por hora",
                  definicion="lo que cuesta una hora de máquina"),
        Parametro("q", _P0["q"], 10, 80, 5, "Producto q", grupo="tecnología", unidad="unidades",
                  definicion="cantidad que hay que producir"),
        Parametro("rho", _P0["rho"], -4.9, 0.8, 0.3, "Parámetro de sustitución ρ", grupo="tecnología",
                  definicion="cuanto mayor, más fácil es reemplazar trabajo por capital: σ = 1/(1 − ρ)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Para producir lo mismo hay muchas combinaciones de trabajo y máquinas: ¿cuál es la más barata, y qué hace la "
                 "empresa cuando sube el salario?",
        contexto="La función de producción CES la introdujeron Arrow, Chenery, Minhas y Solow en 1961, según cuenta Nicholson. El lema de "
                 "Shephard da las demandas de factores como derivadas del costo.",
        autores="Arrow, Chenery, Minhas y Solow (1961); Shephard, para el lema; ejemplos de Nicholson y de Jehle y Reny.",
        supuestos=["La empresa toma los precios de los factores como dados.",
                   "Rendimientos constantes a escala: la senda de expansión es una recta.",
                   "Los dos factores se ajustan sin costo (largo plazo).",
                   "La cantidad q está decidida; aquí solo se elige cómo producirla."],
        variables=[("l, k, C", "factores y costo mínimo — endógenas"), ("w, v, q", "precios de los factores y producto — exógenas"),
                   ("ρ", "tecnología — exógena")],
        ecuaciones=[
            Ecuacion("q = f(k, l) = (k^{\\rho} + l^{\\rho})^{\\gamma/\\rho}", "función de producción CES",
                     "su curva de nivel es la isocuanta; aquí γ = 1",
                     Fuente(794, "219", 237, "De nueva cuenta escribimos la expresión lagrangiana"), "s. n.", relacion="literal",
                     notacion="γ → 1 (rendimientos constantes)"),
            Ecuacion("\\frac{w}{v} = TTS\\ (l\\ \\mathrm{para}\\ k)", "condición de mínimo",
                     "lo que el capital puede ceder por una hora más de trabajo es lo que el mercado paga por ella",
                     Fuente(794, "215", 233, "la empresa que minimiza los costos debe igualar la TTS"), "(8.5)", relacion="literal"),
            Ecuacion("\\frac{w}{v} = (\\frac{k}{l})^{1/\\sigma}", "razón de factores",
                     "o k/l = (w/v)^σ: no depende de cuánto se produce",
                     Fuente(794, "220", 238, "Al dividir las dos primeras ecuaciones quedará descartada una gran cantidad de símbolos"), "(8.15)", relacion="literal"),
            Ecuacion("C(v, w, q) = q^{1/\\gamma}\\,(v^{1-\\sigma} + w^{1-\\sigma})^{1/(1-\\sigma)}", "función de costo",
                     "con γ = 1, proporcional al producto",
                     Fuente(794, "225", 243, "Para derivar la función del costo total emplearemos la condición de la minimización"), "(8.26)", relacion="literal",
                     notacion="γ → 1"),
            Ecuacion("x_1 = y\\,w_1^{1/(\\rho-1)}\\,(w_1^{\\rho/(\\rho-1)} + w_2^{\\rho/(\\rho-1)})^{-1/\\rho}", "demanda condicionada",
                     "lo que se contrata de cada factor para producir y",
                     Fuente(1654, "137", 154, "conditional input demands"), "(E.3)", relacion="literal",
                     notacion="x1 → l; w1 → w; w2 → v; y → q")],
        derivacion=["L = v\\,k + w\\,l + \\lambda\\,[q_0 - (k^{\\rho} + l^{\\rho})^{1/\\rho}]",
                    "\\frac{w}{v} = (\\frac{l}{k})^{\\rho-1} = (\\frac{k}{l})^{1-\\rho}",
                    "\\frac{k}{l} = (\\frac{w}{v})^{\\sigma}, \\quad \\sigma = \\frac{1}{1-\\rho}",
                    "C = q\\,(v^{1-\\sigma} + w^{1-\\sigma})^{1/(1-\\sigma)}"],
        intuicion="Si una hora de trabajo cuesta cuatro veces lo que una de máquina, en el óptimo tiene que rendir cuatro veces más "
                  "en el margen; si rindiera menos, convendría cambiar trabajo por máquinas. σ dice cuánto se puede cambiar: con "
                  "σ pequeña la empresa paga el alza casi entera; con σ grande la esquiva.",
        equilibrio="La tangencia de la isocuanta con el isocosto más bajo que la toca. Es única porque la isocuanta es convexa. Con "
                   "rendimientos constantes el costo medio es constante e igual al marginal (λ).",
        limitaciones=["A corto plazo el capital no se ajusta: el costo es mayor (u12).",
                      "Con rendimientos constantes no hay tamaño óptimo de empresa.",
                      "Los precios y el producto son los del ejemplo 8.1; los dos factores pesan lo mismo."],
        evolucion="Es el problema de u05 con otros nombres; u10 da la tecnología, u12 fija un factor y u13 usa el costo para decidir "
                  "cuánto producir.",
        fuentes=[Fuente(794, "215", 233, "la empresa que minimiza los costos debe igualar la TTS", "condición de primer orden"),
                 Fuente(794, "219", 237, "factores que minimiza los costos es l = 20, k = 80", "el ejemplo numérico 8.1"),
                 Fuente(794, "228", 246, "una definición alternativa y más intuitiva de la elasticidad de sustitución",
                        "σ como respuesta de k/l a w/v"),
                 Fuente(1654, "137", 154, "Suppose the firm’s technology is the two-input CES form", "demandas condicionadas CES")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "216", 234, "es decir, si elegimos los factores k* y l*, los costos son mínimos en C1"), "FIGURA 8.1",
                                ejes="l por periodo en el horizontal y k por periodo en el vertical",
                                como="la isocuanta q0 y dos isocostos: el mínimo, tangente, y uno mayor, el de la técnica k = l"),
                  FuenteGrafica("reproduce", Fuente(794, "217", 235, "La senda de expansión de la empresa es la recta donde se ubica"), "FIGURA 8.2",
                                ejes="los mismos", como="la senda de expansión, recta por los rendimientos constantes")],
    ),
    escenarios=[
        Escenario("salario_alto", "el salario sube de 12 a 18", {"w": 18.0},
                  "Un incremento de w/v se ve compensado por un incremento de k/l: la empresa usa más máquinas y menos trabajo.",
                  cadena=["↑w", "↑ w/v", "isocosto más inclinado", "↑ k/l", "↑ costo"],
                  fuente=Fuente(794, "228", 246, "un incremento de w/v se verá compensado por un incremento de k/l")),
        Escenario("sigma_dos", "σ = 2 (ρ = 0,5)", {"rho": 0.5},
                  "Es la pregunta del ejemplo 8.1: con w/v = 4, k/l pasa de 2 a 16. Con σ alta la empresa cambia sustancialmente la "
                  "proporción de factores.",
                  cadena=["↑σ", "isocuanta más recta", "↑ respuesta de k/l", "casi todo son máquinas"],
                  fuente=Fuente(794, "220", 238, "¿Cómo cambiaría el valor en caso de que X = 2 o X = 0.5")),
        Escenario("factores_rigidos", "σ = 0,2 (ρ = −4)", {"rho": -4.0},
                  "Con σ baja los cambios de precios tienen un efecto pequeño: k/l queda cerca de 1 aunque el trabajo cueste cuatro veces más.",
                  cadena=["↓σ", "isocuanta en escuadra", "k/l cerca de 1", "↑ peso del trabajo en el costo"],
                  fuente=Fuente(794, "228", 246, "los cambios de los precios de los factores tienen un efecto relativamente pequeño")),
        Escenario("mas_producto", "producir 60 en vez de 40", {"q": 60.0},
                  "La proporción de factores no depende del producto: los dos crecen 50 % por la senda de expansión.",
                  cadena=["↑q", "isocuanta hacia fuera", "misma razón k/l", "↑l y ↑k en 50 %", "mismo costo promedio"],
                  fuente=Fuente(794, "220", 238, "es independiente del nivel de la producción")),
    ],
    verificaciones=[
        Verificacion("razones de factores del ejemplo 8.1", _v_nicholson),
        Verificacion("costo mínimo = búsqueda sobre la isocuanta", _v_busqueda),
        Verificacion("lema de Shephard por diferencias", _v_shephard),
        Verificacion("elasticidad de sustitución y homogeneidad", _v_sigma),
        Verificacion("las líneas dibujadas cumplen sus ecuaciones", _v_lineas),
    ],
)
