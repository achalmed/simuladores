"""simuladores/micro/modelos/nivel_13/u48_gravedad.py — la ecuación de gravedad y el efecto frontera (sección XIII).

Feenstra, capítulo 5, y Krugman, Obstfeld y Melitz, capítulo 2. Dos países que suman el PIB mundial Yw; s es la parte del país 1:
  comercio sin fricciones   X12 = s2·Y1 = Y1·Y2/Yw                                    (5.14)
  gravedad                  T = A·Y1·Y2/D                                             (2.1), con A = f/Yw
La frontera deja pasar la fracción f y la distancia D divide: el comercio entre países se multiplica por f/D y el resto se vende dentro.
  efecto frontera aparente de un país = (comercio interno con frontera/sin ella) ÷ (comercio exterior con frontera/sin ella)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _pasa(p):
    return p["f"] / p["D"]


def _exporta(p, s):
    """Exportaciones, como parte del PIB, de un país que es la fracción s del mundo."""
    return _pasa(p) * (1 - s)


def _aparente(p, s):
    return (1 - _exporta(p, s)) / s / _pasa(p)


def _resultados(p):
    s = p["s"]
    return {"exportaciones del país 1": 100 * _exporta(p, s), "ventas internas del país 1": 100 * (1 - _exporta(p, s)),
            "exportaciones del país 2": 100 * _exporta(p, 1 - s), "ventas internas del país 2": 100 * (1 - _exporta(p, 1 - s)),
            "comercio entre los dos": 2 * _pasa(p) * s * (1 - s) * p["Yw"], "el mismo sin frontera ni distancia": 2 * s * (1 - s) * p["Yw"],
            "reducción verdadera del comercio (veces)": 1 / _pasa(p), "efecto frontera que muestra el país 1 (veces)": _aparente(p, s),
            "efecto frontera que muestra el país 2 (veces)": _aparente(p, 1 - s)}


def _curvas(p):
    x = np.linspace(0, 1, 201)
    s = p["s"]
    return {"lineas": {"exporta sin fricciones": (100 * x, 100 * (1 - x), config.GRIS), "vende dentro sin fricciones": (100 * x, 100 * x, config.AZUL2),
                       "exporta con frontera y distancia": (100 * x, 100 * _exporta(p, x), config.ROJO),
                       "vende dentro con frontera y distancia": (100 * x, 100 * (1 - _exporta(p, x)), config.VERDE)},
            "puntos": [(100 * s, 100 * _exporta(p, s), "país 1"), (100 * (1 - s), 100 * _exporta(p, 1 - s), "país 2")],
            "anotacion": f"el comercio se divide de verdad por {1 / _pasa(p):.2f}\nparece dividirse por {_aparente(p, s):.1f} en el 1 y por {_aparente(p, 1 - s):.1f} en el 2"}


def _ecuaciones_calibradas(p):
    s, Y = p["s"], p["Yw"]
    return [f"$X_{{12}} = \\frac{{{s * Y:.1f}\\cdot {(1 - s) * Y:.1f}}}{{{Y:.0f}}} = {s * (1 - s) * Y:.2f} \\;\\;\\mathrm{{sin\\ fricciones}}$",
            f"$T = 2\\cdot\\frac{{{p['f']:.2f}}}{{{Y:.0f}}}\\cdot\\frac{{{s * Y:.1f}\\cdot {(1 - s) * Y:.1f}}}{{{p['D']:.2f}}} = {2 * _pasa(p) * s * (1 - s) * Y:.2f}$",
            f"$\\frac{{{1 - _exporta(p, s):.3f}/{s:.3f}}}{{{_pasa(p):.3f}}} = {_aparente(p, s):.2f}, \\qquad \\frac{{{1 - _exporta(p, 1 - s):.3f}/{1 - s:.3f}}}{{{_pasa(p):.3f}}} = {_aparente(p, 1 - s):.2f}$"]


_P0 = {"s": 0.1, "f": 0.5, "D": 1.0, "Yw": 100.0}                                # Canadá y Estados Unidos en el ejemplo de Feenstra


def _v_feenstra():
    """Las cifras del ejemplo: 90 → 45 % y 10 → 55 % en Canadá, 5,5 veces y 11 veces; 10 → 5 % y 90 → 95 % en Estados Unidos, algo más de 2."""
    r, l = _resultados(_P0), _resultados(dict(_P0, f=1.0))
    k = ("exportaciones del país 1", "ventas internas del país 1", "exportaciones del país 2", "ventas internas del país 2")
    ok = np.allclose([l[c] for c in k], [90, 10, 10, 90]) and np.allclose([r[c] for c in k], [45, 55, 5, 95])
    ok = ok and abs(r[k[1]] / l[k[1]] - 5.5) < 1e-9 and abs(r["efecto frontera que muestra el país 1 (veces)"] - 11) < 1e-9 and 2 < r["efecto frontera que muestra el país 2 (veces)"] < 2.2
    return ok, f"Canadá 5,5 y 11 veces; Estados Unidos {r['efecto frontera que muestra el país 2 (veces)']:.2f} veces"


def _v_demanda():
    """(5.13)-(5.14) por adición: muchos productos, cada uno hecho en un país y vendido en proporción al PIB del que compra."""
    rng, peor = np.random.default_rng(5), 0.0
    for _ in range(50):
        y = [rng.uniform(0, 1, rng.integers(5, 60)) for _ in range(4)]                  # producción por producto de cuatro países
        Y = np.array([v.sum() for v in y])
        for i in range(4):
            for j in range(4):
                peor = max(peor, abs(sum(Y[j] / Y.sum() * v for v in y[i]) - Y[i] * Y[j] / Y.sum()))
        sij = Y / Y.sum()
        peor = max(peor, abs(sum(sij[j] * Y[i] for i in range(4) for j in range(4)) - Y.sum()))
    return peor < 1e-9, f"suma producto a producto contra Y_i·Y_j/Yw: error máximo {peor:.1e} en 50 mundos de 4 países"


def _v_contabilidad():
    """Lo que un país exporta al otro es lo mismo que este le exporta (comercio equilibrado) y todo lo producido se vende."""
    peor = 0.0
    for s in (.05, .2, .5, .8):
        for f in (.2, .7, 1.0):
            p = dict(_P0, s=s, f=f, D=1.7)
            r = _resultados(p)
            x12, x21 = r["exportaciones del país 1"] / 100 * s * 100, r["exportaciones del país 2"] / 100 * (1 - s) * 100
            peor = max(peor, abs(x12 - x21), abs(x12 + x21 - r["comercio entre los dos"]))
    return peor < 1e-9, f"X12 = X21 y su suma es el comercio entre los dos: error máximo {peor:.1e}"


def _v_tamano():
    """(5.16): con el tamaño de los dos dado, comercian más cuanto más iguales son; y el comercio cae con la distancia en la misma proporción."""
    s = np.linspace(.05, .95, 181)
    t = [_resultados(dict(_P0, s=float(v)))["comercio entre los dos"] for v in s]
    d = _resultados(dict(_P0, D=1.01))["comercio entre los dos"] / _resultados(_P0)["comercio entre los dos"] - 1
    return abs(s[int(np.argmax(t))] - .5) < 1e-9 and -.01 < d < -.007, f"máximo en s = {s[int(np.argmax(t))]:.2f}; 1 % más de distancia: {100 * d:.2f} % de comercio"


MODELO = Modelo(
    id="u48", nivel=13, nombre="La ecuación de gravedad y el efecto frontera",
    xlabel="Tamaño del país (% del PIB conjunto)", ylabel="% del PIB del país",
    parametros=[
        Parametro("s", _P0["s"], 0.05, 0.95, 0.05, "Tamaño del país 1 (s)", grupo="países", unidad="fracción del PIB conjunto",
                  definicion="parte del PIB de los dos países que corresponde al 1; el resto es del 2"),
        Parametro("Yw", _P0["Yw"], 20, 200, 10, "PIB de los dos juntos (Yw)", grupo="países", unidad="miles de millones",
                  definicion="suma de los PIB, que aquí es el mundo"),
        Parametro("f", _P0["f"], 0.1, 1, 0.05, "Lo que deja pasar la frontera (f)", grupo="fricciones", unidad="fracción",
                  definicion="parte del comercio entre países que queda tras aranceles, trámites y demás trabas; 1 es sin frontera"),
        Parametro("D", _P0["D"], 1, 10, 0.5, "Distancia (D)", grupo="fricciones", unidad="veces la de referencia",
                  definicion="distancia entre los dos países; 1 es la que no reduce el comercio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto comercian dos países según su tamaño y la distancia, y cuánto lo reduce una frontera?",
        contexto="El comercio entre dos países se parece a la ley de la gravedad: crece con el producto de sus PIB y cae con la distancia. McCallum (1995) halló que las provincias de "
                 "Canadá comerciaban entre sí 22 veces más que con estados vecinos; Anderson y van Wincoop explicaron que la cifra exagera.",
        autores="Anderson (1979); Helpman (1987); McCallum (1995); Anderson y van Wincoop; exposición de Feenstra y de Krugman, Obstfeld y Melitz.",
        supuestos=["Cada país produce bienes distintos y todos gastan igual: compran de todos según su tamaño.", "El comercio está equilibrado.",
                   "La frontera y la distancia reducen el comercio entre países en una proporción; lo que no se exporta se vende dentro.", "Dos países que forman el mundo."],
        variables=[("X₁₂, X₂₁, T", "exportaciones de cada país y comercio entre los dos — endógenos"), ("efecto frontera aparente", "lo que se mide comparando comercio interno y exterior — endógeno"),
                   ("s, Yw, f, D", "tamaños, frontera y distancia — exógenos")],
        ecuaciones=[Ecuacion("X_{ij} = s_j\\,Y_i = \\frac{Y_i\\,Y_j}{Y^w}", "gravedad sin fricciones", "cada país compra de cada otro en proporción a su tamaño",
                             Fuente(1728, "5‑12", 296, "Summing over all products k, we obtain"), "(5.14)", relacion="literal"),
                    Ecuacion("X_{ij} + X_{ji} = 2\\,s_i\\,s_j\\,Y^w", "comercio y tamaño", "con el tamaño conjunto dado, comercian más dos países iguales",
                             Fuente(1728, "5‑13", 297, "sum the first and last of terms in (5.14) to obtain"), "(5.16)", relacion="literal"),
                    Ecuacion("T_{ij} = A\\,\\frac{Y_i\\,Y_j}{D_{ij}}, \\quad A = \\frac{f}{Y^w}", "modelo de gravedad", "proporcional al producto de los PIB e inverso a la distancia",
                             Fuente(200, "13", 45, "Una ecuación como la (2.1) se conoce como el modelo de gravedad"), "(2.1)", relacion="algebra",
                             pasos="es (2.1); sin fricciones (f = 1 y D = 1) tiene que dar (5.14), y eso fija A = 1/Yw; la frontera multiplica por f"),
                    Ecuacion("\\frac{X_1}{Y_1} = \\frac{f}{D}\\,(1 - s), \\quad \\frac{\\mathrm{interno}}{Y_1} = 1 - \\frac{f}{D}\\,(1 - s)", "ventas fuera y dentro", "lo que la frontera no deja pasar se vende en casa",
                             Fuente(1728, "5‑21", 305, "Then, Canada exports 45% of its GDP to U.S."), "s. n.", relacion="algebra",
                             pasos="las cuentas del ejemplo con s = 0,1, f = 1/2 y D = 1: 90 % × 1/2 = 45 % y 100 % − 45 % = 55 %; se escriben s, f y D"),
                    Ecuacion("\\frac{[1 - (f/D)(1 - s)]/s}{f/D}", "efecto frontera aparente", "lo que sube el comercio interno frente a lo que baja el exterior; enorme en un país pequeño",
                             Fuente(1728, "5‑21", 305, "and so internal trade has increased by 11 times more than cross-"), "s. n.", relacion="algebra",
                             pasos="en el ejemplo, (55/10)/(45/90) = 5,5/0,5 = 11; se escriben las expresiones de ventas dentro y fuera")],
        derivacion=["X_{12} = s_2\\,Y_1 \\;\\Rightarrow\\; \\frac{X_{12}}{Y_1} = 1 - s, \\quad \\frac{\\mathrm{interno}}{Y_1} = s",
                    "\\mathrm{con\\ frontera:\\ } \\frac{X_{12}}{Y_1} = \\frac{f}{D}(1 - s), \\quad \\frac{\\mathrm{interno}}{Y_1} = 1 - \\frac{f}{D}(1 - s)",
                    "\\mathrm{aparente} = \\frac{\\mathrm{interno\\ con}/\\mathrm{interno\\ sin}}{\\mathrm{exterior\\ con}/\\mathrm{exterior\\ sin}} = \\frac{1 - (f/D)(1-s)}{s\\,(f/D)}",
                    "s \\to 1: \\; \\mathrm{aparente} \\to \\frac{D}{f}, \\qquad s \\to 0: \\; \\mathrm{aparente} \\to \\infty"],
        intuicion="Un país pequeño vende casi todo fuera, así que cualquier traba le devuelve a casa una cantidad enorme comparada con lo poco que vendía dentro. La misma traba apenas se nota "
                  "en el grande. Comparar comercio interno y exterior del pequeño exagera la frontera.",
        equilibrio="Cada país gasta todo su PIB; lo que 1 exporta a 2 es lo que 2 exporta a 1. Los dos puntos están sobre la misma recta roja: solo cambia el tamaño.",
        limitaciones=["Se fija cuánto deja pasar la frontera; no se deduce de aranceles y precios (en Feenstra, con utilidad CES).",
                      "Dos países que forman el mundo: con más, importa la distancia a todos los demás.",
                      "La elasticidad respecto de la distancia es 1; las estimaciones que citan las obras van de 0,7 a 1,4.",
                      "El tamaño y la frontera son los del ejemplo de la obra; el PIB conjunto es una calibración ilustrativa y solo cambia la escala."],
        evolucion="Por qué un país exporta un bien y no otro lo explican los recursos (u47) y las productividades (u01). Con productos diferenciados que no son sustitutos perfectos, "
                  "la competencia monopolística (u16).",
        fuentes=[Fuente(1728, "5‑21", 305, "With frictionless trade, Canada exports 90% of GDP to U.S.", "el ejemplo numérico"),
                 Fuente(200, "14", 46, "Todos los modelos de gravedad estimados muestran un fuerte efecto negativo de la distancia", "el efecto de la distancia"),
                 Fuente(1728, "5‑19", 303, "asymmetric effect on countries of different size", "por qué la frontera parece mayor en el país pequeño")],
        graficos=[FuenteGrafica("deriva", Fuente(1728, "5‑21", 305, "reduces cross-border trade by a factor of one-half", "las cuentas del ejemplo, para cualquier tamaño"),
                                "(5.14)", "tamaño del país en el horizontal; parte del PIB que exporta y que vende dentro, en el vertical",
                                "las rectas 1 − s y s de (5.14), y las mismas cuando el comercio entre países se multiplica por f/D, como en el ejemplo",
                                busqueda=[1728, 200, 114, 1988, 698])],
    ),
    escenarios=[
        Escenario("sin_frontera", "desaparece la frontera (f = 1)", {"f": 1.0},
                  "El país 1 exporta el 90 % de lo que produce y vende dentro el 10 %: el 2 es nueve veces más grande y compra en proporción. No hay efecto frontera en ninguno.",
                  cadena=["f = 1", "cada uno compra según el tamaño del que vende", "↑ comercio entre los dos", "↓ ventas internas", "efecto aparente = 1"],
                  fuente=Fuente(1728, "5‑21", 305, "With frictionless trade, Canada exports 90% of GDP to U.S.")),
        Escenario("paises_iguales", "los dos países tienen el mismo tamaño", {"s": 0.5},
                  "Con el mismo PIB conjunto, dos países iguales comercian más que dos desiguales, y la frontera se mide igual en los dos, aunque todavía con exageración.",
                  cadena=["s = 1/2", "↑ s₁·s₂", "↑ comercio entre los dos", "el efecto aparente es el mismo en los dos"],
                  fuente=Fuente(1728, "5‑13", 297, "size will not trade as much as would two countries of similar size")),
        Escenario("el_doble_de_lejos", "los países están al doble de distancia", {"D": 2.0},
                  "El comercio cae a la mitad, como si la frontera fuera el doble de dura, y los dos venden más dentro.",
                  cadena=["↑D", "↓ comercio entre países", "↑ ventas internas", "↑ efecto aparente, sobre todo en el pequeño"],
                  fuente=Fuente(200, "14", 46, "fuerte efecto negativo de la distancia")),
    ],
    verificaciones=[
        Verificacion("las cifras del ejemplo de Feenstra", _v_feenstra),
        Verificacion("la ecuación de gravedad, producto a producto", _v_demanda),
        Verificacion("contabilidad: exportaciones iguales y todo se vende", _v_contabilidad),
        Verificacion("tamaño y distancia", _v_tamano),
    ],
)
