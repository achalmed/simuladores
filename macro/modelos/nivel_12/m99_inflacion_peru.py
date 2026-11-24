"""simuladores/macro/modelos/nivel_12/m99_inflacion_peru.py — inflación peruana, con datos del BCRP (nivel 12).

El ancla de m40, con datos. La serie de inflación (IPC var% 12 meses, BCRP
PN01273PM) en promedios anuales de 2004-2024 está dentro del rango meta vigente
(2% ± 1pp) 11 de 21 años, promedia 3.2 % y su mediana es 3.0 %. La meta fue de
2.5 % ± 1pp entre 2002 y 2006 y es de 2 % ± 1pp desde 2007. Los dos picos (5.8 %
en 2008 y 7.9 % en 2022) volvieron a la banda, en uno y en dos años. El
laboratorio calcula el % de años dentro del rango y la desviación típica.

Procedencia: dato BCRP PN01273PM (IPC Lima, var% 12 meses), muestra
2004-2024. La meta del BCRP es política oficial declarada.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _serie():
    return _datos_bcrp.serie("ipc_12m", anual=True)      # (años, IPC var% 12m)


def _en_banda(pi, p):
    return np.abs(pi - p["meta"]) <= p["banda"] + 1e-9


def _curvas(p):
    anos, pi = _serie()
    meta, banda = p["meta"], p["banda"]
    en = _en_banda(pi, p)
    dentro = int(np.sum(en))
    vuelven = bool(en[anos == 2009][0] and en[anos == 2024][0])
    return {"lineas": {"inflación 12m (BCRP, %)": (anos, pi, config.ROJO),
                       f"meta ({meta:g}%)": (anos, np.full(len(anos), meta), config.AZUL2),
                       f"banda superior ({meta + banda:g}%)": (anos, np.full(len(anos), meta + banda), config.GRIS),
                       f"banda inferior ({meta - banda:g}%)": (anos, np.full(len(anos), meta - banda), config.GRIS)},
            "puntos": [(2008.0, float(pi[anos == 2008][0]), "alimentos 2008"),
                       (2022.0, float(pi[anos == 2022][0]) if 2022 in anos else 0, "post-COVID")],
            "anotacion": (f"IPC var% 12m (BCRP PN01273PM), meta {meta:g}% ±{banda:g}pp\n"
                          f"dentro de la banda: {dentro}/{len(anos)} años "
                          f"({100 * dentro / len(anos):.0f}%)\n"
                          + ("los picos de 2008 y 2022 volvieron a la banda" if vuelven
                             else "con esta banda, no los dos picos volvieron (2009, 2024)"))}


def _resultados(p):
    anos, pi = _serie()
    dentro = int(np.sum(_en_banda(pi, p)))
    return {"inflación promedio 2004-2024 (%)": float(pi.mean()),
            "volatilidad (pp)": float(pi.std()),
            "% de años dentro de la banda meta": 100 * dentro / len(anos),
            "inflación máxima (%)": float(pi.max()),
            "inflación mínima (%)": float(pi.min()),
            "desvío promedio de la meta (pp)": float(np.abs(pi - p["meta"]).mean())}


def _ecuaciones_calibradas(p):
    anos, pi = _serie()
    dentro = int(np.sum(_en_banda(pi, p)))
    return [f"meta: $\\pi^* = {p['meta']:g}\\% \\pm {p['banda']:g}$ pp",
            f"$\\hat p = {dentro}/{len(pi)} = {100 * dentro / len(pi):.0f}\\%$ de años en la banda",
            f"$\\bar{{\\pi}}_{{2004\\text{{-}}24}} = {float(pi.mean()):.1f}\\%$, $\\sigma = {float(pi.std()):.1f}$ pp (BCRP PN01273PM)"]


_P0 = {"banda": 1.0, "meta": 2.0}


def _v_promedio_cerca_meta():
    anos, pi = _serie()
    meta, techo, m = _P0["meta"], _P0["meta"] + _P0["banda"], float(pi.mean())
    return techo < m < meta + 2.0, \
        (f"la inflación promedio peruana ({m:.1f}%) está a menos de 2 pp de la meta ({meta:g}%), "
         f"aunque por encima del techo de {techo:g}%: pesan los picos de 2008 y 2022-2023")


def _v_mayoria_en_banda():
    anos, pi = _serie()
    dentro = int(np.sum(_en_banda(pi, _P0)))
    return 0.4 <= dentro / len(anos) <= 0.6, \
        (f"la inflación estuvo en la banda meta {dentro}/{len(anos)} años: la mitad, "
         "con promedios anuales; con datos mensuales de 2007-2015 la cuenta es peor (Dancourt, 2016, p. 9)")


def _v_desvios_transitorios():
    anos, pi = _serie()
    # tras los picos (2008, 2022), la inflación revierte hacia la meta
    en = _en_banda(pi, _P0)
    vuelven = bool(en[anos == 2009][0] and en[anos == 2024][0])
    return float(pi.max()) < 10 and vuelven, \
        (f"incluso el peor pico ({float(pi.max()):.1f}%) quedó por debajo de 10%: sin espiral "
         "(m14); en 2024 la inflación volvió a la banda")


def _v_baja_volatilidad():
    anos, pi = _serie()
    return float(pi.std()) < 3, \
        (f"la volatilidad de la inflación ({float(pi.std()):.1f} pp) queda por debajo de 3 pp, "
         "coherente con expectativas ancladas (m40)")


def _v_desvio_usa_la_meta():
    """El desvío es |π − meta|: se recalcula aparte, y la meta que lo minimiza es la mediana de la serie (715, la mediana)."""
    _, pi = _serie()
    res = {m: _resultados(dict(_P0, meta=m))["desvío promedio de la meta (pp)"] for m in (1.5, 2.0, 2.5, 3.0, 4.0)}
    aparte = {m: sum(abs(float(v) - m) for v in pi) / len(pi) for m in res}
    ok = all(abs(res[m] - aparte[m]) < 1e-9 for m in res) and res[2.0] > res[2.5] > res[3.0]
    return ok, (f"con meta 2, 2.5 y 3 el desvío promedio es {res[2.0]:.2f}, {res[2.5]:.2f} y {res[3.0]:.2f} pp: baja al "
                f"acercarse a la mediana de la serie ({float(np.median(pi)):.1f}%)")


MODELO = Modelo(
    id="m99", nivel=12,
    nombre="Inflación peruana (datos BCRP)",
    xlabel="Año", ylabel="Inflación 12 meses (%)",
    parametros=[
        Parametro("banda", _P0["banda"], 0.5, 2, 0.25, "Ancho de la banda meta (±pp)",
                  grupo="régimen", definicion="la banda oficial del BCRP es de ±1 pp", unidad="pp"),
        Parametro("meta", _P0["meta"], 1.5, 4.0, 0.25, "Centro de la banda meta (%)",
                  grupo="régimen", definicion="2 % desde 2007; 2,5 % entre 2002 y 2006", unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Ha funcionado el ancla de inflación del BCRP — y qué dice la serie sobre la credibilidad?",
        variables=[
            ("π_t", "inflación 12m del IPC de Lima (BCRP PN01273PM)"),
            ("meta y banda", "2% ±1pp desde 2007; 2.5% ±1pp entre 2002 y 2006"),
            ("% en banda", "la medida de éxito del ancla (m40)"),
        ],
        derivacion=[
            "\\pi_t = 100\\,\\frac{IPC_t - IPC_{t-12}}{IPC_{t-12}}",
            "\\hat p = \\frac{x}{n}, \\quad x = años\\;con\\;|\\pi_t - \\pi^*| \\leq banda",
            "\\sigma_\\pi = \\sqrt{\\frac{\\sum (\\pi_t-\\bar\\pi)^2}{n}}",
        ],
        contexto=("Este modelo mide, con datos, el anclaje de la inflación peruana. El BCRP adoptó el "
         "régimen de metas en 2002, con un rango de 1.5% a 3.5%, y lo bajó después a 1-3% "
         "(Dancourt, 2016, pp. 8-9): el país venía de la hiperinflación de fines de los "
         "ochenta (m36 la explica con el señoreaje). La serie del IPC (variación 12 meses, "
         "BCRP PN01273PM), en promedios anuales de 2004 a 2024, está dentro de la banda de 2% "
         "± 1pp 11 de 21 años (52%); promedia 3.2%, con mediana de 3.0% y desviación típica de"
         " 1.6 pp. No es una inflación pegada a la meta: de 2011 a 2016 estuvo casi siempre "
         "algo por encima del techo (entre 2.8% y 3.7%). Pero los dos picos, 5.8% en 2008 y "
         "7.9% en 2022, volvieron a la banda (3.0% en 2009; 2.4% en 2024) sin convertirse en "
         "espiral (m14, m93). Es la predicción de m40: con expectativas ancladas, los choques "
         "son desvíos transitorios. La serie es coherente con esa lectura; no la prueba, "
         "porque una sola serie no separa el ancla de la naturaleza de los choques."),
        autores=("Dato: BCRP (PN01273PM); régimen de metas: BCRP desde 2002; el balance del régimen: "
         "Dancourt (2016); la teoría: m40 (metas), m41 (credibilidad), m36 (hiperinflación)."),
        supuestos=[
            "La meta vigente del BCRP es 2% ± 1pp (política declarada): el éxito se mide como % de años"
            " en esa banda.",
            "El IPC de Lima es el índice de referencia (el BCRP lo usa): la inflación nacional puede "
            "diferir.",
            "Los desvíos de 2008 y 2022 se leen como choques; la atribución es lectura, no prueba "
            "causal.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "la inflación de 12 meses: cuánto subió el IPC respecto del mismo mes del año "
                     "anterior.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → IPC, de 12 meses; promedio anual"),
            Ecuacion("\\hat p = \\frac{x}{n}",
                     "la proporción de años en la banda",
                     "cuántos años de la muestra quedó la inflación dentro del rango meta: la medida del "
                     "ancla.",
                     fuente=Fuente(715, "273", 297, "Sea P4 la proporción muestral de éxitos en una muestra aleatoria extraída de una",
                                   "la proporción muestral de éxitos"), numero="s. n.",
                     relacion="algebra",
                     notacion="éxito: |π − meta| ≤ banda",
                     pasos="la proporción muestral de éxitos es el número de éxitos entre el tamaño de la "
                           "muestra"),
            Ecuacion("\\sigma = \\sqrt{\\frac{\\sum (x_i-\\mu)^2}{N}}",
                     "la desviación típica",
                     "una inflación que se mueve poco es lo que se espera con expectativas ancladas.",
                     fuente=Fuente(715, "58", 82, "Con respecto a la desviación típica, la desviación típica poblacional",
                                   "σ = √(Σ(xi − μ)²/N)"), numero="(3.7)",
                     relacion="literal",
                     notacion="x → π_t"),
        ],
        intuicion=("Un banco central independiente (m41), con una meta pública (m40) y una regla de "
         "política (m38, m100), no evita los choques: evita que se queden. Eso es lo que se "
         "mira en la serie. En 2008 y en 2022 la inflación saltó muy por encima del techo, y "
         "en uno y en dos años estaba otra vez en la banda. Al mismo tiempo, la cifra cruda es"
         " menos redonda que el titular: la mitad de los años, no casi todos, y con datos "
         "mensuales de 2007-2015 Dancourt la halla fuera del rango el 69% del tiempo. Las dos "
         "cosas caben a la vez, porque la frecuencia en la banda mide la puntería y la "
         "reversión mide el ancla. El mismo anclaje es el que los modelos m85 (traspaso), m86 "
         "y m113 suponen al leer los choques externos."),
        equilibrio=("La referencia es la meta: los desvíos grandes de la muestra volvieron a la banda "
         "(5.8% en 2008, 3.0% en 2009; 7.9% en 2022, 2.4% en 2024). La desviación típica, 1.6 "
         "pp, queda por debajo de 3 (verificado)."),
        limitaciones=[
            "Muestra desde 2004: no captura la transición desde la alta inflación de los 90, solo el régimen ya anclado.",
            "Con promedios anuales la inflación está en la banda la mitad de los años (11 de 21); con la mensual a doce meses, Dancourt (2016, p. 9) la halla FUERA del rango el 69 % de 2007-2015: «la mayor parte del tiempo» depende de la frecuencia.",
            "IPC de Lima: la inflación de otras regiones y la 'sentida' (alimentos, m83) pueden diferir de la general.",
            "Atribución de desvíos: identificar QUÉ causó cada pico (alimentos, tipo de cambio, demanda) exige más análisis (m92, m113) — aquí es lectura.",
        ],
        evolucion=("Documenta el régimen de m40 con datos peruanos, y prepara m100 (la regla del BCRP) y"
         " m101 (cómo se relacionan la tasa y la inflación). Conecta con m85 (traspaso del "
         "tipo de cambio) y m113 (inflación importada)."),
        fuentes=[Fuente(1145, "8", 13, "inflación ha permanecido la mayor parte del tiempo en un corredor entre 0 y",
                        "la inflación peruana bajo el régimen de metas"),
                 Fuente(1145, "9", 14, "la inflación estuvo fuera del rango meta un 69% del tiempo",
                        "el matiz: con datos mensuales de 2007-2015 la mayoría del tiempo estuvo fuera")],
        graficos=[FuenteGrafica("reproduce", Fuente(10258, "110", 112, "Variación porcentual últimos doce meses",
                                       "la inflación y el rango meta"),
                                "Gráfico 51",
                                ejes="tiempo en abscisas; inflación en ordenadas",
                                como="La serie de inflación de 12 meses y las rectas del rango meta; anual y sin "
                                     "la inflación subyacente.")],
    ),
    escenarios=[
        Escenario("banda_estricta", "banda de ±0.5pp (exigente)",
                  {"banda": 0.5},
                  "con una banda estrecha, menos años quedan dentro: 33% (7 de 21) en vez de 52%. La "
                   "frecuencia dentro del rango depende de su ancho.",
                  cadena=[
                      "banda estricta (±0.5pp)",
                      "menos años dentro: 7 de 21",
                      "la serie es la misma",
                      "la medida del éxito depende de la banda",
                  ],
                  fuente=Fuente(1145, "9", 14, "Si la meta de inflación no se hubiese reducido",
                                "la frecuencia dentro del rango depende de la banda")),
        Escenario("banda_oficial", "la banda oficial de 2002-2006: 2.5% ±1pp",
                  {"banda": 1.0, "meta": 2.5},
                  "con la meta que regía antes de 2007 hay más años dentro: bajar el centro de la banda "
                  "la volvió más exigente sin que cambiara la inflación.",
                  cadena=["meta de 2.5% en vez de 2%", "el techo sube de 3% a 3.5%", "más años caben en la banda", "la frecuencia depende de la meta, no solo de la inflación"],
                  fuente=Fuente(1145, "9", 14, "Si la meta de inflación no se hubiese reducido",
                                "sin la rebaja de la meta, menos tiempo fuera del rango")),
    ],
    verificaciones=[
        Verificacion("inflación promedio a menos de 2 pp de la meta (m40)", _v_promedio_cerca_meta),
        Verificacion("en la banda cerca de la mitad de los años", _v_mayoria_en_banda),
        Verificacion("sin espiral: el pico no llega a 10% (m14)", _v_desvios_transitorios),
        Verificacion("volatilidad menor que 3 pp (expectativas ancladas)", _v_baja_volatilidad),
        Verificacion("el desvío se mide desde la meta vigente", _v_desvio_usa_la_meta),
    ],
    notas=("El ancla de m40 con datos: 11 de 21 años en la banda, y los picos de 2008 y 2022 "
     "volvieron a ella."),
)
