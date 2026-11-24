"""simuladores/macro/modelos/nivel_11/m85_inflacion_importada.py — inflación importada y passthrough (nivel 11).

Cuando la moneda se deprecia, lo importado sube de precio y arrastra el IPC. El coeficiente de traspaso (passthrough)
dice cuánto de la depreciación llega al precio de lo importado:

  Δp_imp = passthrough · dev          (Krugman y Obstfeld)
  Δπ = peso_imp · Δp_imp              (el IPC, cesta fija: Mankiw)

Dancourt (2016) da el producto de los dos: con un coeficiente de 0.2, una depreciación de 30 % agrega 6 puntos a la
inflación; y la credibilidad del banco central lo reduce.

Procedencia: las obras citadas en la ficha, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _delta_pi(p, pt=None):
    pt = p["passthrough"] if pt is None else pt
    return pt * p["dev"] * p["peso_imp"] / 100


def _curvas(p):
    pt = np.linspace(0, 1, 200)
    dpi = pt * p["dev"] * p["peso_imp"] / 100
    return {"lineas": {"$\\Delta\\pi$ importada según passthrough": (pt, dpi, config.ROJO)},
            "puntos": [(0.1, float(_delta_pi(p, 0.1)), "traspaso 0.1"),
                       (0.8, float(_delta_pi(p, 0.8)), "traspaso 0.8"),
                       (p["passthrough"], float(_delta_pi(p)), "traspaso vigente")],
            "anotacion": (f"depreciación {p['dev']:.0f}%, peso importado {p['peso_imp']:.0f}%\n"
                          f"passthrough {p['passthrough']:.2f} → $\\Delta\\pi = "
                          f"{float(_delta_pi(p)):.1f}$ pp\n"
                          "la credibilidad (m40) baja el passthrough")}


def _resultados(p):
    return {"inflación importada (Δπ, pp)": _delta_pi(p),
            "passthrough vigente": p["passthrough"],
            "Δπ con ancla creíble (pt=0.1)": _delta_pi(p, 0.1),
            "Δπ sin ancla (pt=0.8)": _delta_pi(p, 0.8),
            "amplificación por desanclaje (×)": _delta_pi(p, 0.8) / _delta_pi(p, 0.1)}


def _ecuaciones_calibradas(p):
    return [f"$\\Delta p_{{imp}} = {p['passthrough']:.2f}\\times{p['dev']:.0f}\\% = {p['passthrough'] * p['dev']:.1f}\\%$",
            f"$\\Delta\\pi = {p['peso_imp'] / 100:.2f}\\times{p['passthrough'] * p['dev']:.1f}\\% = {float(_delta_pi(p)):.1f}$ pp"]


_P0 = {"dev": 20.0, "peso_imp": 30.0, "passthrough": 0.15}


def _v_passthrough_lineal():
    """Los precios antes y después: una cesta con una parte importada cuyo precio sube passthrough·dev."""
    malos = []
    for pt in (0.1, 0.15, 0.8):
        for peso in (10.0, 30.0):
            p = dict(_P0, passthrough=pt, peso_imp=peso)
            antes = 100.0
            despues = peso * (1 + pt * p["dev"] / 100) + (100 - peso)
            if abs(100 * (despues / antes - 1) - _resultados(p)["inflación importada (Δπ, pp)"]) > 1e-9:
                malos.append((pt, peso))
    x, y, _c = next(iter(_curvas(_P0)["lineas"].values()))
    return not malos and abs(float(np.interp(0.15, x, y)) - _delta_pi(_P0)) < 1e-9, \
        (f"el alza de una cesta con parte importada es la del modelo en seis casos; en la base, {_delta_pi(_P0):.2f} pp, "
         "también sobre la recta dibujada" if not malos else f"no coincide en {malos}")


def _v_credibilidad_baja_passthrough():
    dpi_anclado = _delta_pi(_P0, 0.1)
    dpi_desanclado = _delta_pi(_P0, 0.8)
    return dpi_anclado < dpi_desanclado, \
        (f"Δπ = {dpi_anclado:.1f} con traspaso 0.1 y {dpi_desanclado:.1f} con 0.8: "
         "lo que baja la credibilidad es el traspaso, y con él la inflación importada")


def _v_perу_vs_argentina():
    # traspaso de la base (0.15) frente a uno alto (0.8)
    dpi_peru = _delta_pi(_P0, 0.15)
    dpi_alto = _delta_pi(_P0, 0.8)
    return dpi_alto / dpi_peru > 4, \
        (f"la misma depreciación infla {dpi_alto / dpi_peru:.1f} veces más con traspaso 0.8 que con 0.15 "
         f"({dpi_peru:.1f} frente a {dpi_alto:.1f} pp)")


def _v_espiral_sin_ancla():
    """El ejemplo de la obra: coeficiente 0,2 y depreciación de 30 % dan 6 puntos, se reparta como se reparta 0,2."""
    casos = [(0.2, 100.0), (0.5, 40.0), (0.8, 25.0), (1.0, 20.0)]
    dpi = [_delta_pi(dict(_P0, dev=30.0, passthrough=pt, peso_imp=w)) for pt, w in casos]
    return all(abs(d - 6.0) < 1e-9 for d in dpi), \
        ("con passthrough·peso = 0.2 y 30 % de depreciación: " + ", ".join(f"{d:.1f}" for d in dpi)
         + " puntos, los 6 de Dancourt (2016, p. 11)")


MODELO = Modelo(
    id="m85", nivel=11,
    nombre="Inflación importada (passthrough)",
    xlabel="Coeficiente de passthrough", ylabel="Inflación importada (Δπ, pp)",
    parametros=[
        Parametro("passthrough", _P0["passthrough"], 0.0, 1.0, 0.05, "Coeficiente de passthrough",
                  grupo="credibilidad", definicion="cuánto de la depreciación llega al precio de lo importado; baja con la credibilidad (m40)"),
        Parametro("dev", _P0["dev"], 5, 50, 5, "Depreciación del período (%)", grupo="shock",
                  definicion="del canal cambiario (m45, o FED m86)", unidad="%"),
        Parametro("peso_imp", _P0["peso_imp"], 10, 60, 5, "Peso de importados en el IPC (%)",
                  grupo="estructura", unidad="%",
                  definicion="parte del IPC cuyo precio sigue al tipo de cambio"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto de una depreciación llega a los precios, y por qué la misma caída de la moneda "
         "infla poco en una economía y mucho en otra?"),
        variables=[
            ("passthrough", "cuánto de la depreciación llega al precio de lo importado"),
            ("Δπ importada", "la inflación que deja el canal cambiario"),
            ("peso_imp", "el peso de lo importado en el IPC"),
            ("credibilidad", "lo que baja el traspaso (Dancourt, 2016): aquí, un passthrough menor"),
        ],
        derivacion=[
            "\\Delta p_{imp} = passthrough\\times dev",
            "\\Delta\\pi = peso_{imp}\\times\\Delta p_{imp}",
            "\\Delta\\pi = peso_{imp}\\times passthrough\\times dev",
        ],
        contexto=("Es el canal más directo del tipo de cambio a los precios: cuando la moneda se deprecia, "
         "lo importado sube de precio en moneda local y arrastra el IPC. Cuánto sube lo dice el "
         "coeficiente de traspaso. Para el Perú, Dancourt (2016) da la regla: si el coeficiente es"
         " 0.2, una depreciación de 30 % anual agrega unos 6 puntos a la inflación durante uno o "
         "dos semestres. La misma obra dice dos cosas más. El impacto del tipo de cambio es mayor "
         "cuando el dólar sube. Y la credibilidad, medida por cuánto cumplió el banco central su "
         "meta en el pasado, reduce ese impacto: si la meta se sobrepasa con excesiva frecuencia, "
         "las expectativas tienden a salirse del rango. El modelo pone esas dos piezas, el "
         "traspaso y el peso de lo importado, en una multiplicación."),
        autores=("Krugman y Obstfeld (el grado de traspaso), Mankiw (el IPC de cesta fija) y Dancourt "
         "(2016), con el coeficiente de traspaso y el efecto credibilidad para el Perú."),
        supuestos=[
            ("Traspaso proporcional a la depreciación: el modelo no distingue entre depreciaciones "
             "chicas y grandes, ni entre alzas y bajas del dólar."),
            "El traspaso es un parámetro: la credibilidad que lo baja no se calcula, se pone.",
            ("Sin efectos de segunda ronda: la inflación importada no mueve salarios ni vuelve a "
             "depreciar la moneda."),
        ],
        ecuaciones=[
            Ecuacion("\\Delta p_{imp} = passthrough\\times dev",
                     "el grado de traspaso",
                     "qué parte de la depreciación llega al precio en soles de lo importado.",
                     fuente=Fuente(200, "461", 493, "aumentan los precios de las importaciones cuando la moneda nacional se deprecia es",
                                   "definición del pass-through"), numero="s. n.",
                     relacion="algebra",
                     notacion="passthrough: grado de transferencia",
                     pasos="la definición, en palabras: porcentaje que suben los precios de las importaciones "
                           "por 1 % de depreciación; por una depreciación dev, passthrough·dev"),
            Ecuacion("\\Delta\\pi = peso_{imp}\\times\\Delta p_{imp}",
                     "el canal importado",
                     "lo importado entra al IPC según lo que pesa: la inflación importada es el traspaso "
                     "por la devaluación por el peso.",
                     fuente=Fuente(1052, "86", 87, "signa ponderaciones fijas a los precios de los diferentes bienes",
                                   "el IPC: cesta fija"), numero="s. n.",
                     relacion="algebra",
                     pasos="con cesta fija, la variación del IPC es el peso de lo importado por la variación de "
                           "su precio; con la anterior, Δπ = peso·passthrough·dev"),
            Ecuacion("\\Delta\\pi = 0.2\\times 30\\% = 6",
                     "el traspaso al IPC en el Perú",
                     "el coeficiente que publica la obra ya junta traspaso y peso: 0,2 de la depreciación "
                     "llega a la inflación.",
                     fuente=Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                                   "0,2 × 30 % = 6 puntos"), numero="s. n.",
                     relacion="literal",
                     notacion="coeficiente de traspaso → passthrough·peso"),
        ],
        intuicion=("La inflación importada enseña que la credibilidad protege de los choques cambiarios. Si "
         "el traspaso es bajo, la misma depreciación mueve poco los precios; si es alto, se repasa"
         " casi entera. En esta calibración la diferencia entre un traspaso de 0.1 y uno de 0.8 es"
         " de 0.6 a 4.8 puntos de inflación con una depreciación de 20 %: ocho veces. El peso de "
         "lo importado en el IPC cuenta igual que el traspaso: los dos se multiplican."),
        equilibrio=("Δπ es proporcional al traspaso, a la depreciación y al peso de lo importado "
         "(comprobado). No hay un equilibrio que determinar: el traspaso se da."),
        limitaciones=[
            "Traspaso constante: Dancourt (2016) señala que el impacto es mayor cuando el dólar sube.",
            ("Solo el canal directo: los insumos importados de los bienes locales entran solo si se "
             "suben al peso."),
            "La credibilidad es exógena: cómo se gana y se pierde es m41.",
            ("Calibración ilustrativa: el producto passthrough·peso de la base es 0.045, menor que el "
             "0.2 que usa Dancourt de ejemplo."),
        ],
        evolucion=("Conecta el tipo de cambio (m45-m46, m84) con la inflación (m40). Es el mecanismo que "
         "m113 mira con datos del BCRP y lo que hace distinta el alza de la FED (m86) según el "
         "traspaso."),
        fuentes=[Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                        "el coeficiente de traspaso y su efecto en la inflación peruana"),
                 Fuente(1145, "9", 14, "muestran empíricamente, con un panel de países que incluye a Perú, que este efecto credibilidad",
                        "la credibilidad baja el traspaso")],
        graficos=[FuenteGrafica("deriva", Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                                       "la regla del traspaso"),
                                "0.2 × 30% = 6",
                                ejes="traspaso en abscisas; inflación importada en ordenadas",
                                como="La regla de la obra para todos los traspasos, con la devaluación y el peso "
                                     "dados.",
                                busqueda=[1145, 1159, 182])],
    ),
    escenarios=[
        Escenario("peru_anclado", "depreciación de 20% con un traspaso más bajo (0.10)",
                  {"passthrough": 0.10, "dev": 20.0},
                  ("solo 0.6 puntos de inflación importada, en vez de 0.9: con menos traspaso, la moneda se "
                   "deprecia lo mismo y los precios se mueven menos."),
                  cadena=["depreciación de 20%",
                          "banco central creíble: traspaso bajo",
                          "lo importado sube 2%",
                          "pesa 30% en el IPC",
                          "0.6 puntos de inflación"],
                  fuente=Fuente(1145, "9", 14, "muestran empíricamente, con un panel de países que incluye a Perú, que este efecto credibilidad",
                                "con credibilidad, traspaso bajo")),
        Escenario("sin_ancla", "la misma depreciación con traspaso alto (0.8)",
                  {"passthrough": 0.8, "dev": 20.0},
                  ("4.8 puntos de inflación, ocho veces más que con un traspaso de 0.1: si la meta se "
                   "incumple con frecuencia, las expectativas se salen del rango y la depreciación se "
                   "repasa."),
                  cadena=["depreciación de 20%",
                          "meta incumplida: expectativas fuera del rango",
                          "traspaso alto (0.8)",
                          "lo importado sube 16%",
                          "4.8 puntos de inflación"],
                  fuente=Fuente(1145, "9", 14, "excesiva frecuencia, las expectativas de inflación tenderán a situarse fuera del rango",
                                "sin meta cumplida, expectativas fuera del rango")),
        Escenario("guerra_cambiaria", "depreciación fuerte, de 40%, con un traspaso de 0.5",
                  {"dev": 40.0, "passthrough": 0.5},
                  ("6.0 puntos de inflación: suben a la vez la depreciación y el traspaso, porque el impacto"
                   " del tipo de cambio es mayor cuando el dólar sube."),
                  cadena=["depreciación de 40%",
                          "el dólar sube: más impacto en los precios",
                          "traspaso de 0.5",
                          "lo importado sube 20%",
                          "6.0 puntos de inflación"],
                  fuente=Fuente(1145, "11", 16, "inflación es mayor cuando el dólar sube",
                                "más impacto cuando el dólar sube")),
    ],
    verificaciones=[
        Verificacion("Δπ es el alza de la cesta con su parte importada", _v_passthrough_lineal),
        Verificacion("menos traspaso, menos inflación importada", _v_credibilidad_baja_passthrough),
        Verificacion("con traspaso 0.8 infla más de 4 veces que con 0.15", _v_perу_vs_argentina),
        Verificacion("el ejemplo de la obra: 0.2 × 30 % = 6 puntos", _v_espiral_sin_ancla),
    ],
    notas=("Traspaso por depreciación por peso: el coeficiente que publica Dancourt ya junta el "
     "primero y el último."),
)
