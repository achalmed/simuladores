"""simuladores/macro/modelos/nivel_12/m113_inflacion_importada.py — inflación importada y passthrough (nivel 12).

¿Cuánto de una depreciación del sol pasa a los precios? La regresión anual cruda de la inflación sobre la depreciación
(2005-2024) da −0.01, casi nada: el sol se depreció 12% en 2015 y 11% en 2021 y la inflación fue 3.5% y 4.0%, por encima
del tope de 3% del rango meta pero lejos de una espiral. Esa regresión no es el traspaso: Dancourt (2016, p. 11) ilustra
con un coeficiente de 0.2 (una depreciación de 30% suma 6 puntos), y la credibilidad del banco central lo reduce (p. 9).
En 2022 la inflación subió a 7.9% con el sol estable: ese año el choque fueron los precios internacionales de energía y
alimentos (BCRP, Reporte de Inflación, junio de 2026, p. 134). Hay dos inflaciones importadas: la del tipo de cambio y
la de los precios mundiales.

Procedencia: datos BCRP PN01207PM (tipo de cambio) y PN01273PM (IPC 12m), muestra 2004-2024; el traspaso y la
credibilidad, Dancourt (2016).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, tc, ipc = _datos_bcrp.alinear("tipo_cambio", "ipc_12m")
    dtc = np.diff(tc) / tc[:-1] * 100                # depreciación % del sol
    ax = anos[1:]
    infl = ipc[1:]                                    # inflación contemporánea
    return ax, dtc, infl


def _passthrough(dtc, infl):
    _, b, _ = _datos_bcrp.ols(dtc, infl)
    return b


def _curvas(p):
    ax, dtc, infl = _series()
    b = _passthrough(dtc, infl)
    return {"lineas": {"depreciación del sol (BCRP, %)": (ax, dtc, config.ROJO),
                       "inflación (BCRP, %)": (ax, infl, config.AZUL2),
                       "meta del BCRP (2%)": (ax, np.full(len(ax), 2.0), config.GRIS)},
            "puntos": [(2015.0, float(dtc[ax == 2015][0]),
                        f"2015: dólar {float(dtc[ax == 2015][0]):+.0f}%, inflación {float(infl[ax == 2015][0]):.1f}%"),
                       (2022.0, float(infl[ax == 2022][0]),
                        f"2022: sol estable, inflación {float(infl[ax == 2022][0]):.1f}% (global)")],
            "anotacion": (f"depreciación vs inflación (PN01207PM, PN01273PM)\n"
                          f"passthrough $= {b:+.2f}$ (regresión anual cruda, sin controles)\n"
                          "traspaso de la obra: 0.2 (Dancourt, 2016)")}


def _resultados(p):
    ax, dtc, infl = _series()
    g = dtc >= p["umbral_dev"]
    return {"passthrough (pp inflación por pp depreciación)": float(_passthrough(dtc, infl)),
            "corr(depreciación, inflación)": float(_datos_bcrp.correlacion(dtc, infl)),
            "años con depreciación ≥ umbral": float(g.sum()),
            "inflación media de esos años (%)": float(infl[g].mean()) if g.any() else 0.0,
            "depreciación 2015 (%)": float(dtc[ax == 2015][0]),
            "inflación 2015 (%)": float(infl[ax == 2015][0]),
            "depreciación 2021 (%)": float(dtc[ax == 2021][0]),
            "inflación 2021 (%)": float(infl[ax == 2021][0]),
            "inflación 2022 (%, sol estable)": float(infl[ax == 2022][0]),
            "depreciación 2022 (%)": float(dtc[ax == 2022][0])}


def _ecuaciones_calibradas(p):
    ax, dtc, infl = _series()
    d15 = float(dtc[ax == 2015][0])
    return [f"$b_1 = {_passthrough(dtc, infl):+.2f}$, $r = {_datos_bcrp.correlacion(dtc, infl):+.2f}$ (regresión anual cruda)",
            f"$\\Delta\\pi = 0.2\\times dev$: en 2015, $0.2\\times{d15:.1f} = {0.2 * d15:.1f}$ pp"]


_P0 = {"umbral_dev": 8.0}


def _v_passthrough_bajo():
    ax, dtc, infl = _series()
    b = _passthrough(dtc, infl)
    return abs(b) < 0.3, \
        (f"la pendiente de la regresión anual cruda es {b:+.2f}: en estos datos, depreciación e inflación "
         "casi no se acompañan; no es el traspaso, que la obra ilustra con 0.2")


def _v_devaluacion_sin_espiral():
    ax, dtc, infl = _series()
    d15, i15 = float(dtc[ax == 2015][0]), float(infl[ax == 2015][0])
    d21, i21 = float(dtc[ax == 2021][0]), float(infl[ax == 2021][0])
    return d15 > 8 and i15 < 5 and d21 > 8 and i21 < 5, \
        (f"el sol se depreció fuerte (+{d15:.0f}% en 2015, +{d21:.0f}% en 2021) y la inflación fue "
         f"{i15:.1f}% y {i21:.1f}%: fuera del rango meta (1-3%), pero sin espiral (m14)")


def _v_dividendo_credibilidad():
    """Las dos depreciaciones fuertes contra la regla de la obra: lo que subió la inflación y lo que daría 0.2 × depreciación."""
    ax, dtc, infl = _series()
    caso = {}
    for a in (2015, 2021):
        i = list(ax).index(a)
        caso[a] = (float(infl[i] - infl[i - 1]), 0.2 * float(dtc[i]))
    return all(subio < regla for subio, regla in caso.values()), \
        ("; ".join(f"{a}: la inflación subió {s:.1f} pp y la regla de 0.2 daría {r:.1f}" for a, (s, r) in caso.items())
         + ": menos traspaso que el del ejemplo de la obra (Dancourt, 2016, p. 11)")


def _v_2022_global():
    ax, dtc, infl = _series()
    d22, i22 = float(dtc[ax == 2022][0]), float(infl[ax == 2022][0])
    return i22 > 6 and d22 < 3, \
        (f"2022 es el contrapunto: la inflación saltó a {i22:.1f}% con el sol ESTABLE ({d22:+.1f}%) — fue inflación "
         "importada por los PRECIOS GLOBALES (alimentos y energía, m83/m85), no por el tipo de cambio: dos canales distintos")


MODELO = Modelo(
    id="m113", nivel=12,
    nombre="Inflación importada: passthrough (BCRP)",
    xlabel="Año", ylabel="Variación anual (%)",
    parametros=[
        Parametro("umbral_dev", _P0["umbral_dev"], 3, 15, 1, "Umbral de devaluación 'grande' (%)",
                  grupo="análisis", definicion="depreciación anual desde la que un año cuenta como de devaluación grande",
                  unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Si el sol se deprecia 12%, ¿cuánto sube la inflación peruana — y por qué en "
                  "2022 saltó con el sol estable?"),
        variables=[
                      ("Δe", "depreciación del sol, var% (BCRP PN01207PM)"),
                      ("π", "inflación (BCRP PN01273PM)"),
                      ("traspaso", ("puntos de inflación por punto de depreciación: −0.01 en la regresión "
                        "cruda, 0.2 en la obra")),
                  ],
        derivacion=[
                       "b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2} = -0.01",
                       "r = -0.03",
                       "\\Delta\\pi = 0.2\\times 30\\% = 6\\;pp",
                       "2015: \\;\\Delta\\pi = 0.2\\times 12.2 = 2.4\\;pp",
                   ],
        contexto=("Toda economía abierta teme la inflación importada: si la moneda se "
                  "debilita, los bienes importados se encarecen. Este modelo mide ese temor "
                  "con datos peruanos. En la regresión anual cruda de 2005 a 2024, la "
                  "pendiente de la inflación sobre la depreciación es −0.01 y la correlación, "
                  "−0.03. El sol se depreció 12% en 2015 y 11% en 2021, y la inflación fue "
                  "3.5% y 4.0%: por encima del rango meta del BCRP (2%, entre 1% y 3%), pero "
                  "sin espiral. Esa regresión no es el traspaso. Dancourt (2016) subraya el "
                  "efecto del tipo de cambio: en 2014-15, con presiones generadas por el alza "
                  "del tipo de cambio, la inflación estuvo fuera del rango meta el 87% del "
                  "tiempo, y con un traspaso de 0.2 una depreciación de 30% agrega 6 puntos. "
                  "Con ese 0.2, la depreciación de 2015 suma 2.4 puntos; la inflación total "
                  "subió solo 0.3, porque otros precios se movieron a la vez (cayó el "
                  "petróleo). La misma obra recoge que la credibilidad, medida por el "
                  "cumplimiento pasado de la meta, reduce el traspaso: es el ancla de m40 y "
                  "m99, y lo opuesto de la espiral de m14. El contrapunto es 2022: la "
                  "inflación subió a 7.9%, la más alta de la muestra, con el sol apreciándose "
                  "1.2%. El choque fueron los precios internacionales de energía y alimentos "
                  "tras la invasión de Ucrania (BCRP, 2026), que suben en dólares para todos "
                  "(m83). Hay dos inflaciones importadas —la del tipo de cambio y la de los "
                  "precios mundiales—, y confundirlas lleva a diagnósticos errados."),
        autores=("Datos: BCRP (PN01207PM tipo de cambio, PN01273PM IPC); el traspaso, el rango "
                 "meta y la credibilidad: Dancourt (2016); 2022: BCRP, Reporte de Inflación, "
                 "junio de 2026; la espiral: m14; los precios globales: m83."),
        supuestos=[
                      ("La pendiente de MCO es contemporánea y de una sola variable: ilustra "
                       "cuánto se acompañan depreciación e inflación, no es una estimación del "
                       "traspaso."),
                      ("Que el ancla reduce el traspaso es de la obra; los datos son "
                       "consistentes con ella, no la prueban."),
                      ("2022 se lee con el BCRP (precios internacionales) y con el dato de que "
                       "el sol estuvo estable; no es una descomposición formal."),
                  ],
        ecuaciones=[
            Ecuacion("b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2}, \\quad b_0 = \\bar y - b_1\\bar x",
                     "la regresión por mínimos cuadrados",
                     "los puntos de inflación por cada punto de depreciación, en una regresión anual sin "
                     "controles: casi cero.",
                     fuente=Fuente(715, "443", 467, "Utilizamos el cálculo diferencial para obtener los estimadores de los coeficientes que minimizan",
                                   "b1 = Σ(xi − x̄)(yi − ȳ)/Σ(xi − x̄)²"), numero="s. n.",
                     relacion="literal",
                     notacion="x → depreciación (%); y → inflación (%)"),
            Ecuacion("\\Delta\\pi = traspaso\\times dev",
                     "el coeficiente de traspaso",
                     "cuánto de la depreciación pasa a la inflación; con el 0,2 que supone la obra, una "
                     "depreciación de 30 % suma 6 puntos.",
                     fuente=Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                                   "0,2 × 30 % = 6 puntos"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "cuánto se acompañan la depreciación y la inflación, sin otros controles: no es el "
                     "coeficiente de traspaso.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → depreciación; y → inflación"),
        ],
        intuicion=("La imagen son dos líneas que se parecen poco: la depreciación salta en "
                   "2015 y 2021, y la inflación salta en 2008 y 2022, años en que el sol se "
                   "apreció (6.5% y 1.2%). Por eso la pendiente sale casi nula, y por eso no "
                   "se la puede leer como traspaso: los dos grandes saltos de la inflación "
                   "pesan en contra. La obra ilustra con 0.2: en 2015 eso son 2.4 puntos, que "
                   "no se vieron enteros. La credibilidad ayuda: si las empresas esperan que "
                   "la inflación vuelva a la meta, trasladan menos. Pero protege del canal "
                   "cambiario, no del mundo: en 2022 la inflación subió con el sol firme. "
                   "Distinguir un canal del otro es la diferencia entre entender la inflación "
                   "y buscar culpables."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre "
                    "depreciación e inflación, casi nula en la regresión anual cruda (−0.01) "
                    "frente al 0.2 de la obra; 2022 muestra el otro canal (precios globales, "
                    "m83) con el sol estable."),
        limitaciones=[
                         ("El coeficiente casi nulo es de una regresión anual de una sola "
                          "variable: en 2015 cayó el petróleo, y 2008 y 2022 pesan en contra. "
                          "Dancourt (2016, pp. 10-11) vincula los picos de la inflación "
                          "subyacente a las alzas del tipo de cambio real e ilustra con un "
                          "traspaso de 0.2; esta cifra no lo refuta."),
                         ("Contemporáneo y agregado: no estima rezagos ni distingue bienes "
                          "transables de no transables."),
                         "El anclaje no se mide: exigiría datos de expectativas de inflación.",
                         ("2022 atribuido a precios globales: una descomposición formal "
                          "separaría alimentos, energía, brecha y tipo de cambio."),
                     ],
        evolucion=("Aplica m85 (inflación importada) y m40 (anclaje) con datos, y complementa "
                   "m111 (qué mueve al sol). Con 2022 conecta a m83 (shock de alimentos). "
                   "Cierra los canales del nivel antes del shock climático (m114) y la "
                   "síntesis final (m115), que usa el traspaso de 0.2."),
        fuentes=[Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                        "el contrapunto: un traspaso positivo en el Perú"),
                 Fuente(1145, "9", 14, "muestran empíricamente, con un panel de países que incluye a Perú, que este efecto credibilidad",
                        "que la credibilidad reduce el traspaso"),
                 Fuente(1145, "9", 14, "la meta de inflación a 2% anual con un rango meta", "el rango meta de 1 a 3 %")],
        graficos=[FuenteGrafica("reproduce", Fuente(1145, "10", 15, "Los picos de la inflación subyacente están vinculados, en las últimas dos décadas",
                                       "inflación y tipo de cambio real"),
                                "Gráfico 7",
                                ejes="año en abscisas; variación % en ordenadas",
                                como="Las dos series en el tiempo; aquí la inflación total y la depreciación "
                                     "nominal (la obra dice que el real sigue al nominal, nota 10), en un eje y "
                                     "anuales.")],
    ),
    escenarios=[
        Escenario("devaluacion_2015", "solo la mayor depreciación de la muestra (2015)",
                  {"umbral_dev": 12.0},
                  ("2015: el sol se deprecia 12% y la inflación es 3.5%, 0.3 puntos más que en "
                   "2014. Con un traspaso de 0.2 serían 2.4 puntos: otros precios la "
                   "compensaron. Estuvo fuera del rango meta, sin espiral."),
                  cadena=[
                            "el dólar sube 12%",
                            "los importados se encarecen: 0.2 × 12 = 2.4 pp",
                            "caen otros precios (el petróleo)",
                            "la inflación sube solo 0.3 puntos, a 3.5%",
                        ],
                  fuente=Fuente(1145, "9", 14, "Durante el bienio 2014-15, caracterizado por fuertes presiones inflacionarias generadas",
                                "el alza del tipo de cambio de 2014-2015")),
        Escenario("global_2022", "inflación importada por precios globales (2022)",
                  {"umbral_dev": 3.0},
                  ("con un umbral de 3% cuentan cinco años de depreciación, con inflación "
                   "media de 3.2%; 2022 no es uno de ellos: la inflación fue 7.9% con el sol "
                   "1.2% más fuerte. Los precios internacionales de energía y alimentos "
                   "subieron en dólares para todos (m83)."),
                  cadena=[
                            "la invasión de Ucrania: suben energía y alimentos (m83)",
                            "suben en dólares para todo importador",
                            "el sol está estable: no es traspaso",
                            "la inflación sube a 7.9% igual",
                            "inflación importada por PRECIOS globales, no por el tipo de cambio",
                        ],
                  fuente=Fuente(10175, "134", 134, "la invasión de Rusia a Ucrania en febrero de 2022 generó un choque persistente sobre",
                                "2022: precios internacionales")),
    ],
    verificaciones=[
        Verificacion("la pendiente anual cruda es ≈0 (dato)", _v_passthrough_bajo),
        Verificacion("depreciaciones fuertes sin espiral (2015, 2021)", _v_devaluacion_sin_espiral),
        Verificacion("2015 y 2021: subió menos que 0.2 × depreciación (la obra)", _v_dividendo_credibilidad),
        Verificacion("2022: inflación global, sol estable (m83)", _v_2022_global),
    ],
    notas=("Regresión anual cruda de la inflación sobre la depreciación: −0.01 (el sol se "
           "depreció 12% en 2015 y 11% en 2021 con inflación de 3.5% y 4.0%). El traspaso de "
           "la obra es 0.2 (Dancourt, 2016). En 2022: inflación 7.9% con sol estable = precios "
           "globales (m83)."),
)
