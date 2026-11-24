"""simuladores/macro/modelos/nivel_12/m110_shock_externo.py — el shock externo sobre el Perú (síntesis, nivel 12).

Integra el bloque externo (m103-m105, m109) en un índice de condiciones externas: el promedio de las variaciones
estandarizadas del precio del cobre (m103), los términos de intercambio (m105) y las exportaciones (m109). El índice
correlaciona +0.58 con el crecimiento (R² = 0.33). Sus tres mejores años (2006, 2010 y 2021) crecieron 10.6% en
promedio; el peor, 2020, cayó 10.9%, y lo sigue 2009 (+1.1%). Pero en 2020 el precio de fuera no bajó: el cobre y los
términos de intercambio subieron, y lo que cayó fue el volumen exportado, el año de los confinamientos. Es el canal
real o comercial del exterior (el financiero es m111).

Procedencia: datos BCRP PN01652XM (cobre), PN38923BM (términos de intercambio), PM04933AA (exportaciones) y PN01728AM
(PBI), muestra 2004-2024. El índice es una síntesis del laboratorio, no un indicador oficial del BCRP. El choque
externo: Dancourt (2016) y Dancourt y Mendoza (2016).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std() if v.std() > 0 else v * 0.0


def _series():
    anos, cobre, pbi = _datos_bcrp.alinear("cobre", "pbi_var")
    _, _, tdi = _datos_bcrp.alinear("cobre", "terminos_intercambio")
    _, _, xpo = _datos_bcrp.alinear("cobre", "exportaciones")
    dc = np.diff(cobre) / cobre[:-1] * 100
    dt = np.diff(tdi) / tdi[:-1] * 100
    dx = np.diff(xpo) / xpo[:-1] * 100
    ax = anos[1:]
    idx = (_z(dc) + _z(dt) + _z(dx)) / 3                 # índice de condiciones externas
    g = pbi[1:]
    return ax, idx, g


def _idx_foco(ax, p):
    a = int(p["anio_foco"])
    return int(list(ax).index(a)) if a in ax else len(ax) - 1


def _curvas(p):
    ax, idx, g = _series()
    gz = _z(g)
    i = _idx_foco(ax, p)
    return {"lineas": {"condiciones externas (índice, estandarizado)": (ax, idx, config.DORADO),
                       "crecimiento del PBI (estandarizado)": (ax, gz, config.AZUL2)},
            "puntos": [(2009.0, float(idx[ax == 2009][0]), "2009: shock externo (crisis global)"),
                       (2020.0, float(idx[ax == 2020][0]), "2020: cae el volumen exportado")],
            "anotacion": (f"índice externo (cobre+TdI+exportaciones) vs PBI\n"
                          f"corr $= {_datos_bcrp.correlacion(idx, g):+.2f}$ ($R^2\\approx{_datos_bcrp.correlacion(idx, g)**2:.2f}$): el resto no lo explica el índice\n"
                          "2020: suben los precios de fuera, cae el volumen")}


def _resultados(p):
    ax, idx, g = _series()
    i = _idx_foco(ax, p)
    order = np.argsort(idx)
    return {"corr(índice externo, crecimiento)": float(_datos_bcrp.correlacion(idx, g)),
            "peor año de condiciones externas": float(ax[order[0]]),
            "crecimiento del peor año externo (%)": float(g[order[0]]),
            "mejor año de condiciones externas": float(ax[order[-1]]),
            "crecimiento del mejor año externo (%)": float(g[order[-1]]),
            "índice externo del año elegido": float(idx[i]),
            "crecimiento del año elegido (%)": float(g[i])}


def _ecuaciones_calibradas(p):
    ax, idx, g = _series()
    return [f"índice externo $= \\frac{{1}}{{3}}(z_{{cobre}} + z_{{TdI}} + z_{{export}})$ (síntesis m103/m105/m109)",
            f"corr(índice, crecimiento) $r = {_datos_bcrp.correlacion(idx, g):+.2f}$, $r^2 = {_datos_bcrp.correlacion(idx, g)**2:.2f}$"]


_P0 = {"anio_foco": 2009.0}


def _v_indice_correlaciona():
    ax, idx, g = _series()
    c = _datos_bcrp.correlacion(idx, g)
    return c > 0.45, \
        (f"el índice de condiciones externas correlaciona {c:+.2f} con el crecimiento: el ciclo peruano "
         f"acompaña al cobre, los términos de intercambio y las exportaciones juntos (r² = {c * c:.2f})")


def _v_shock_2009():
    ax, idx, g = _series()
    return float(idx[ax == 2009][0]) < -0.5, \
        (f"2009 fue un shock externo (índice {float(idx[ax == 2009][0]):+.2f}): el cobre cayó 26% y las exportaciones, 1%, "
         "y el crecimiento pasó de 9% a 1% (m89)")


def _v_boom_externo():
    ax, idx, g = _series()
    order = np.argsort(idx)
    mejores = ax[order[-3:]]
    g_mejores = g[order[-3:]].mean()
    return g_mejores > 8, \
        (f"los años de mejores condiciones externas ({', '.join(str(int(a)) for a in sorted(mejores))}) "
         f"crecieron {g_mejores:.1f}% en promedio: los precios altos de fuera son épocas de auge (m88)")


def _v_no_todo_externo():
    # 2020: el PRECIO externo (términos de intercambio) subió pero el VOLUMEN exportado cayó por el confinamiento
    anos, tdi = _datos_bcrp.serie("terminos_intercambio", anual=True)
    _, xpo = _datos_bcrp.serie("exportaciones", anual=True)
    i19, i20 = list(anos).index(2019), list(anos).index(2020)
    return tdi[i20] > tdi[i19] and xpo[i20] < xpo[i19], \
        ("2020 es la excepción honesta: el PRECIO externo (términos de intercambio) SUBIÓ y el VOLUMEN exportado "
         "CAYÓ, el año de los confinamientos (Jiménez, 2024): el índice baja por el volumen, no por los precios de fuera")


MODELO = Modelo(
    id="m110", nivel=12,
    nombre="Shock externo sobre el Perú (síntesis BCRP)",
    xlabel="Año", ylabel="Estandarizado (media 0)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2005, 2024, 1, "Año a destacar (condiciones externas)",
                  grupo="análisis", definicion="año a inspeccionar; 2009: cae el cobre; 2020: cae el volumen exportado",
                  unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto del ciclo económico peruano acompaña a las condiciones externas — y "
                  "todo lo malo viene de fuera?"),
        variables=[
                      ("índice externo", "promedio estandarizado de Δcobre, Δtérminos de intercambio, Δexportaciones"),
                      ("g_t", "crecimiento del PBI (BCRP PN01728AM)"),
                      ("2009 vs 2020", "2009: cae el precio de fuera; 2020: cae el volumen con los precios en alza"),
                  ],
        derivacion=[
                       "z = (x-\\mu)/\\sigma",
                       "índice_t = \\frac{z_{cobre,t} + z_{TdI,t} + z_{X,t}}{3}",
                       "r(índice, g) = 0.58 \\;\\Rightarrow\\; r^2 = 0.33",
                   ],
        contexto=("Este modelo integra el bloque externo del laboratorio —el cobre (m103), los "
                  "términos de intercambio (m105) y las exportaciones (m109)— en un índice: el "
                  "promedio de las variaciones estandarizadas de las tres. Convierte en algo "
                  "medible la tesis de m86-m89: el ciclo de una economía pequeña, abierta y "
                  "exportadora de materias primas lo marca, en buena parte, el mundo. El "
                  "índice correlaciona +0.58 con el crecimiento. Sus mejores años fueron 2006, "
                  "2010 y 2021, que crecieron 7.6%, 8.3% y 16.1%; los peores, 2020, 2009, "
                  "2013, 2014 y 2015, con crecimientos de −10.9, 1.1, 5.8, 2.5 y 3.2%. "
                  "Dancourt (2016) describe el mismo patrón: la caída del precio de los "
                  "metales es un choque de demanda negativo. Este es el canal real o "
                  "comercial; el financiero —la Fed, los flujos de capital— es m111. El índice "
                  "acompaña, no explica todo: r² es 0.33, y los dos tercios restantes no "
                  "vienen de estas tres series. 2020 enseña a leerlo: fue el peor año del "
                  "crecimiento (−10.9%) y el peor del índice, pero solo porque las "
                  "exportaciones cayeron 20%; el precio del cobre subió 3% y los términos de "
                  "intercambio, 11%. El volumen cayó con los confinamientos de la pandemia "
                  "(Jiménez, 2024): una caída de la producción propia que el índice registra "
                  "como externa. La lección es doble: el Perú está expuesto al ciclo mundial, "
                  "y atribuirle todo es un error."),
        autores=("Datos: BCRP (PN01652XM cobre, PN38923BM términos de intercambio, PM04933AA "
                 "exportaciones, PN01728AM PBI); el choque externo: Dancourt (2016) y Dancourt "
                 "y Mendoza (2016); 2020: Jiménez (2024); el índice compuesto es una síntesis "
                 "del laboratorio, no un indicador oficial."),
        supuestos=[
                      ("El índice de condiciones externas es una SÍNTESIS del laboratorio "
                       "(promedio de tres variaciones estandarizadas): ilustrativo, no un "
                       "indicador oficial del BCRP."),
                      ("El cobre y los términos de intercambio están muy correlacionados "
                       "(+0.85 en niveles, m105): el índice pesa hacia el canal minero."),
                      ("Correlación descriptiva (+0.58): mide co-movimiento del canal externo "
                       "con el ciclo, no un efecto causal; el volumen exportado es además "
                       "parte del PBI."),
                  ],
        ecuaciones=[
            Ecuacion("z = \\frac{x-\\mu}{\\sigma}",
                     "el valor estandarizado",
                     "pone en la misma unidad tres series distintas: cuántas desviaciones se aparta cada "
                     "año de su promedio.",
                     fuente=Fuente(1208, "657", 681, "subtracting off its mean",
                                   "Z = (X − μ)/σ"), numero="[B.25]",
                     relacion="literal"),
            Ecuacion("índice_t = \\frac{z_{cobre,t} + z_{TdI,t} + z_{X,t}}{3}",
                     "el termómetro externo",
                     "un promedio de los tres vientos de fuera: precios, términos de intercambio y volumen "
                     "exportado.",
                     fuente=Fuente(715, "50", 74, "Si el conjunto de datos procede de una muestra, entonces la media muestral",
                                   "x̄ = Σxi/n"), numero="(3.2)",
                     relacion="algebra",
                     pasos="la media (3.2) de los tres valores estandarizados de cada año"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "el índice acompaña al ciclo: gran parte del crecimiento peruano viene de fuera.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → índice; y → g"),
        ],
        intuicion=("La imagen es la de dos líneas parecidas: cuando las condiciones externas "
                   "mejoran, el Perú suele crecer más; cuando empeoran, menos. Es el retrato "
                   "de una economía abierta que exporta materias primas, y la razón de los "
                   "colchones (m66, m108) y de diversificar (m112). Pero no todo lo malo viene "
                   "de fuera. En 2020, el peor año de la serie, los precios de fuera subieron "
                   "y el volumen cayó con los confinamientos. Y hay años que van al revés: en "
                   "2008 el índice fue −0.50 y el PBI creció 9.2%; en 2013, −0.75 y 5.8%. Con "
                   "r² de 0.33, el índice acompaña un tercio de la variación del crecimiento y "
                   "deja el resto a otras causas. Saber cuál shock es cuál —externo o propio— "
                   "cambia la política que conviene."),
        equilibrio=("No hay equilibrio que resolver: es la síntesis empírica del canal "
                    "externo. El índice correlaciona +0.58 con el crecimiento, con 2020 como "
                    "caso que obliga a separar el precio de fuera del volumen propio."),
        limitaciones=[
                         ("Índice ad hoc: promedio simple de tres variables estandarizadas; "
                          "otras ponderaciones darían un índice distinto."),
                         ("Solo el canal comercial: el índice omite el canal financiero (Fed, "
                          "flujos de capital, m111)."),
                         ("Correlación, no causalidad: el índice se mueve junto con factores "
                          "internos (inversión) que también responden al ciclo global, y 2020 "
                          "y 2021 pesan mucho (sin ellos, +0.41)."),
                     ],
        evolucion=("Sintetiza el canal externo REAL (m103-m105, m109) en un índice y acota su "
                   "alcance con 2020. Su complemento es m111, el canal FINANCIERO externo, que "
                   "trata episodios como 2021 (m104) que el canal comercial no capta. Juntos "
                   "motivan m112 (diversificar) y los colchones fiscales (m66, m108)."),
        fuentes=[Fuente(1145, "11", 16, "caída de los precios de los metales o una salida de capitales constituyen un choque",
                        "el choque externo adverso"),
                 Fuente(1159, "17", 22, "alzas de la tasa de interés externa son",
                        "los choques externos en el modelo de Mendoza y Dancourt"),
                 Fuente(11060, "31", 34, "ocasionado por los confinamientos obligados por la pandemia",
                        "la caída de 2020 la atribuye a los confinamientos")],
        graficos=[FuenteGrafica("deriva", Fuente(11066, "1", 4, "cambios en la demanda global, los precios de distintos commodities y a las condiciones financieras",
                                       "los choques externos"),
                                "z = (x − media)/desviación",
                                ejes="año en abscisas; valor estandarizado en ordenadas",
                                como="Promedio de los tres valores estandarizados y crecimiento estandarizado, con "
                                     "las series del BCRP; ninguna obra leída arma este índice.",
                                busqueda=[1145, 11066, 10175, 1159])],
    ),
    escenarios=[
        Escenario("boom_externo", "viento de cola (2010)",
                  {"anio_foco": 2010.0},
                  ("2010: el índice es +0.92 —el cobre subió 46% y los términos de "
                   "intercambio, 20%— y el PBI creció 8.3%. En los tres mejores años del "
                   "índice (2006, 2010 y 2021) creció de 7.6 a 16.1%."),
                  cadena=[
                            "sube el precio del cobre (m88)",
                            "mejoran los términos de intercambio",
                            "el índice externo sube a +0.92",
                            "el Perú crece 8.3%",
                        ],
                  fuente=Fuente(1145, "1", 6, "son también épocas de precios altos de las materias",
                                "las vacas gordas")),
        Escenario("domestico_2020", "2020: cae el volumen, no el precio de fuera",
                  {"anio_foco": 2020.0},
                  ("2020: el peor año de crecimiento (−10.9%) y del índice (−0.95). El índice "
                   "baja solo por el VOLUMEN exportado (−20%); el cobre subió 3% y los "
                   "términos de intercambio, 11%. Los confinamientos frenaron la producción: "
                   "no todo lo malo viene de fuera."),
                  cadena=[
                            "2020: el peor crecimiento de la serie (−10.9%)",
                            "los términos de intercambio suben 11%",
                            "el volumen exportado cae 20% (confinamientos)",
                            "el índice baja por la producción propia",
                            "no todo lo malo viene de fuera",
                        ],
                  fuente=Fuente(11066, "15", 18, "sanitarias y la disrupción económica, de aquellos derivados de los fundamentos macroeconómicos",
                                "restricciones sanitarias")),
    ],
    verificaciones=[
        Verificacion("el índice externo acompaña al ciclo", _v_indice_correlaciona),
        Verificacion("2009: shock externo (cae el cobre)", _v_shock_2009),
        Verificacion("los mejores años externos fueron de auge (m88)", _v_boom_externo),
        Verificacion("2020: suben los precios de fuera y cae el volumen", _v_no_todo_externo),
    ],
    notas=("Índice de condiciones externas (cobre+TdI+exportaciones): corr +0.58 con el "
           "crecimiento (r² = 0.33). En 2020, el peor año, subieron los precios de fuera y "
           "cayó el volumen. Canal financiero = m111."),
)
