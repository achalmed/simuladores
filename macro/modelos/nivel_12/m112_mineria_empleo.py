"""simuladores/macro/modelos/nivel_12/m112_mineria_empleo.py — minería, crecimiento y empleo (nivel 12).

La minería se mueve con el crecimiento (correlación +0.53 entre el PBI minero y el total) y varía más (desviación de 5.8
frente a 4.9 pp). En 2015 y 2016 el PBI de minería e hidrocarburos creció 9.5% y 16.3% por la maduración de proyectos
iniciados cuando los metales estaban caros (Dancourt, 2016, p. 2). La minería es 12.9% del PBI (2019) y 63.3% de las
exportaciones (2024), pero es «extremadamente poco intensiva en trabajo» (Jiménez, 2013, p. 913) y tiene pocos
eslabonamientos con otros sectores (p. 843): produce mucho valor y divisas, y poco empleo. Es el argumento para
diversificar (m115).

Procedencia: PBI minero (variación %, BCRP PM04972AA) y PBI (PN01728AM), datos BCRP. Las participaciones son de Jiménez
(2024, p. 34) y de la Memoria 2025 del BCRP (p. 60). Del empleo minero no hay cifra en la biblioteca.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config

# Participaciones estructurales de la minería, de las obras citadas en la ficha.
_SHARE_PBI = 12.9                       # % del PBI en 2019 (Jiménez, 11060, p. 34)
_SHARE_EXPORT = 100 * 48335 / 76357     # % de las exportaciones de 2024 (BCRP, Memoria 2025, 10258, p. 60)


def _series():
    anos, minero, g = _datos_bcrp.alinear("pbi_minero_var", "pbi_var")
    return anos, minero, g


def _idx(anos, p):
    a = int(p["anio_foco"])
    return int(list(anos.astype(int)).index(a)) if a in anos.astype(int) else len(anos) - 1


def _curvas(p):
    anos, minero, g = _series()
    return {"lineas": {"PBI minería e hidrocarburos (var%, BCRP)": (anos, minero, config.VERDE),
                       "PBI total (var%, BCRP)": (anos, g, config.AZUL2)},
            "puntos": [(2016.0, float(minero[anos == 2016][0]), "2016: maduran proyectos mineros"),
                       (2020.0, float(minero[anos == 2020][0]), "2020: pandemia")],
            "anotacion": (f"PBI minero (PM04972AA) vs PBI total (PN01728AM)\n"
                          f"corr $= {_datos_bcrp.correlacion(minero, g):+.2f}$; la minería varía más\n"
                          f"enclave: ~{_SHARE_PBI:.0f}% del PBI, {_SHARE_EXPORT:.0f}% de las exportaciones, poco empleo")}


def _resultados(p):
    anos, minero, g = _series()
    i = _idx(anos, p)
    return {"corr(PBI minero, PBI total)": float(_datos_bcrp.correlacion(minero, g)),
            "volatilidad PBI minero (pp)": float(minero.std()),
            "volatilidad PBI total (pp)": float(g.std()),
            "minería: % del PBI (2019)": _SHARE_PBI,
            "minería: % de las exportaciones (2024)": _SHARE_EXPORT,
            "PBI minero del año elegido (var%)": float(minero[i])}


def _ecuaciones_calibradas(p):
    anos, minero, g = _series()
    return [f"$r$(PBI minero, PBI total) $= {_datos_bcrp.correlacion(minero, g):+.2f}$",
            f"$\\sigma_{{minero}} = {minero.std():.1f}$ pp, $\\sigma_{{PBI}} = {g.std():.1f}$ pp",
            f"participación $= 100\\times 48335/76357 = {_SHARE_EXPORT:.1f}\\%$ de las exportaciones (2024); "
            f"${_SHARE_PBI:.1f}\\%$ del PBI (2019)"]


_P0 = {"anio_foco": 2016.0}


def _v_mineria_comueve():
    anos, minero, g = _series()
    c = _datos_bcrp.correlacion(minero, g)
    return c > 0.4, \
        (f"el PBI minero co-mueve con el total (corr {c:+.2f}): los dos crecimientos se mueven juntos, "
         "por las exportaciones (m109) y la inversión (m26); el PBI minero es también parte del total")


def _v_mineria_amplifica():
    anos, minero, g = _series()
    return minero.std() > g.std(), \
        (f"el PBI minero es más volátil ({minero.std():.1f} vs {g.std():.1f} pp): la minería varía más que el total, "
         "porque depende de precios (m103) y de que maduren grandes proyectos")


def _v_enclave():
    """Lo que pesa fuera y dentro, y lo que aporta de forma directa: su peso en el PBI por su crecimiento, en 2015-2016."""
    anos, minero, g = _series()
    k = (anos == 2015) | (anos == 2016)
    aporte, total = float((_SHARE_PBI / 100 * minero[k]).sum()), float(g[k].sum())
    return _SHARE_EXPORT > 4 * _SHARE_PBI and total / 3 < aporte < total, \
        (f"la paradoja del enclave: la minería es {_SHARE_PBI:.1f}% del PBI y {_SHARE_EXPORT:.1f}% de las exportaciones, y en "
         f"2015-2016 su aporte directo fue {aporte:.1f} de los {total:.1f} puntos que creció el PBI; y da poco empleo "
         "(Jiménez, 2013, p. 913)")


def _v_nuevas_minas():
    anos, minero, g = _series()
    m15 = float(minero[anos == 2015][0])
    m16 = float(minero[anos == 2016][0])
    return m15 > 8 and m16 > 12, \
        (f"2015-2016 el PBI minero saltó (+{m15:.0f}%, +{m16:.0f}%) al madurar grandes proyectos iniciados con "
         "precios altos (Dancourt, 2016, p. 2): un alza de VOLUMEN por inversión (m26) cuando el precio caía")


MODELO = Modelo(
    id="m112", nivel=12,
    nombre="Minería → crecimiento y empleo (BCRP)",
    xlabel="Año", ylabel="Variación anual (%)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2004, 2024, 1, "Año a destacar (ciclo minero)",
                  grupo="análisis", definicion="año a inspeccionar; 2015-16 maduran proyectos, 2020 pandemia",
                  unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Si la minería es 12.9% del PBI y 63% de las exportaciones, ¿por qué da poco "
                  "empleo?"),
        variables=[
                      ("g_minero", "crecimiento del PBI de minería e hidrocarburos (BCRP PM04972AA)"),
                      ("g", "crecimiento del PBI total (BCRP PN01728AM)"),
                      ("enclave", ("12.9% del PBI y 63% de las exportaciones, con poco empleo y pocos "
                        "eslabonamientos")),
                  ],
        derivacion=[
                       "r(g_{minero}, g) = 0.53",
                       "\\sigma_{minero} = 5.8 > \\sigma_g = 4.9",
                       "100\\times 48335/76357 = 63.3\\% \\quad (exportaciones,\\;2024)",
                       "63.3/12.9 = 4.9",
                   ],
        contexto=("Este modelo trata el papel de la minería en el crecimiento peruano. El PBI "
                  "minero se mueve con el total (correlación +0.53) y varía más: su desviación "
                  "es de 5.8 puntos frente a 4.9. El episodio más claro es 2015-2016: el PBI "
                  "de minería e hidrocarburos creció 9.5% y 16.3% por la maduración de grandes "
                  "proyectos de inversión iniciados en la época de precios altos de los "
                  "metales (Dancourt, 2016), justo cuando el precio del cobre caía (m103): fue "
                  "un alza de volumen, fruto de la inversión (m26). La minería es 12.9% del "
                  "PBI (2019) y 63.3% de las exportaciones (2024): pesa casi cinco veces más "
                  "en lo que se exporta que en lo que se produce. Y sin embargo da poco "
                  "empleo. Jiménez (2013) recoge que es «extremadamente poco intensiva en "
                  "trabajo» y que el modelo primario exportador, intensivo en capital y con "
                  "pocos eslabonamientos con otros sectores, no logra integrar a la población "
                  "pobre. Dancourt (2016) añade un matiz: lo que tiene un alto efecto "
                  "multiplicador no es la nueva producción minera sino la construcción de "
                  "minas o de infraestructura pública. La lección enlaza con el cierre del "
                  "nivel (m115): una economía apoyada en un sector de mucho valor y poco "
                  "empleo necesita diversificar."),
        autores=("Datos: BCRP (PM04972AA PBI minero var%, PN01728AM PBI); las participaciones "
                 "(12.9% del PBI, 63% de las exportaciones) son de Jiménez (2024) y de la "
                 "Memoria 2025 del BCRP; el poco empleo y los pocos eslabonamientos, de "
                 "Jiménez (2013); la maduración de proyectos y el multiplicador, de Dancourt "
                 "(2016)."),
        supuestos=[
                      ("El co-movimiento minería-PBI (+0.53) y la mayor variación son DATOS "
                       "(BCRP); las participaciones (PBI, exportaciones) son cifras de las "
                       "obras citadas, no calculadas con series del modelo."),
                      ("Del empleo minero no hay cifra en la biblioteca: se toma la afirmación "
                       "de Jiménez (2013, p. 913), «extremadamente poco intensiva en trabajo»."),
                      ("Que la minería valga mucho y emplee poco es un rasgo de estructura, no "
                       "un juicio sobre su conveniencia."),
                  ],
        ecuaciones=[
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "la minería y el total se mueven juntos.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → Δ% PBI minero; y → Δ% PBI"),
            Ecuacion("\\sigma = \\sqrt{\\frac{\\sum (x_i-\\mu)^2}{N}}",
                     "la desviación típica",
                     "cuánto varía cada serie alrededor de su media; compara la minería con el total.",
                     fuente=Fuente(715, "58", 82, "Con respecto a la desviación típica, la desviación típica poblacional",
                                   "σ = √(Σ(xi − μ)²/N)"), numero="(3.7)",
                     relacion="literal",
                     notacion="x → Δ% PBI minero y total"),
            Ecuacion("participación = 100\\,\\frac{parte}{total}",
                     "el enclave en cifras",
                     "la minería pesa mucho en lo que se exporta y poco en lo que se produce.",
                     fuente=Fuente(11060, "34", 37, "Creció la participación de la minería en la generación del PBI de",
                                   "12,9 % del PBI en 2019"), numero="s. n.",
                     relacion="algebra",
                     notacion="exportaciones mineras de 2024: 48 335 de 76 357 millones de dólares (BCRP, 2025, p. 60)",
                     pasos="la obra da el cociente ya calculado (12,9 % del PBI en 2019); el de exportaciones se "
                           "calcula igual, 48 335 entre 76 357 millones de dólares de 2024 (BCRP, 2025, p. 60)"),
        ],
        intuicion=("La imagen es la de dos economías en una: un sector que exporta 63 de cada "
                   "100 dólares y produce 13 de cada 100 soles del PBI, con mucho capital y "
                   "pocos trabajadores; y alrededor, el resto del país, que produce los otros "
                   "87. Como el sector tiene pocos eslabonamientos, su buena racha llega al "
                   "resto de forma indirecta. Por eso un año de gran producción minera puede "
                   "subir el PBI total sin mover la construcción ni el empleo: en 2016 el PBI "
                   "minero creció 16.3% y el PBI total, 4.0%, en plena época de vacas flacas "
                   "de la economía urbana (Dancourt, 2016). La pregunta de m115 es cómo se "
                   "convierte un país rico en recursos en uno que dé empleo: diversificar."),
        equilibrio=("No hay equilibrio que resolver: es la caracterización del sector minero. "
                    "El resultado es la paradoja del enclave: 12.9% del PBI y 63% de las "
                    "exportaciones, correlación de +0.53 con el crecimiento, y poco empleo."),
        limitaciones=[
                         "El empleo minero no se mide aquí: no hay serie conectada.",
                         ("Dancourt (2016, p. 4) sostiene que el alto multiplicador no lo "
                          "tiene la nueva producción minera sino la construcción de minas: el "
                          "salto de 2015-16 sostuvo el PBI total, no el empleo ni la "
                          "construcción."),
                         ("PBI minero incluye hidrocarburos (PM04972AA); además, es parte del "
                          "PBI total, así que la correlación es en parte contable."),
                         ("Descriptivo: no modela los encadenamientos ni la renta fiscal; "
                          "señala la estructura (mucho valor, poco empleo)."),
                     ],
        evolucion=("Cierra los canales sectoriales del nivel: la minería (el cobre de "
                   "m103-m105, las exportaciones de m109) genera valor pero poco empleo. Es el "
                   "puente a m115 (el modelo simplificado del Perú) y da contenido a la "
                   "diversificación que m103, m109 y m110 nombran."),
        fuentes=[Fuente(1145, "4", 9, "No es la nueva producción minera, sino la construcción de nuevas minas",
                        "el matiz: el multiplicador lo tiene construir minas, no extraer"),
                 Fuente(995, "913", 906, "extremadamente poco intensiva en trabajo", "la minería da poco empleo")],
        graficos=[FuenteGrafica("deriva", Fuente(1145, "2", 7, "Estas cifras reflejan la expansión del PBI minero",
                                       "el PBI minero y el total"),
                                "variación 12 meses",
                                ejes="año en abscisas; variación % en ordenadas",
                                como="Variación anual del PBI minero y del PBI total, series del BCRP; las obras "
                                     "lo dicen en texto y cuadros.",
                                busqueda=[1145, 10258, 10175])],
        referencias=[]
    ),
    escenarios=[
        Escenario("cierres_2020", "la pandemia (2020)",
                  {"anio_foco": 2020.0},
                  ("2020: el PBI minero cayó 13.4%, más que el total (10.9%). Es el año de las "
                   "restricciones sanitarias, y la caída del volumen exportado de m110."),
                  cadena=[
                            "confinamientos de 2020",
                            "la producción minera cae (m110)",
                            "el PBI minero cae 13.4%, más que el total",
                            "la minería varía más que el PBI",
                        ],
                  fuente=Fuente(11066, "15", 18, "sanitarias y la disrupción económica, de aquellos derivados de los fundamentos macroeconómicos",
                                "restricciones sanitarias de 2020")),
        Escenario("enclave", "la paradoja estructural (el enclave), vista en 2024",
                  {"anio_foco": 2024.0},
                  ("el rasgo permanente: 12.9% del PBI y 63% de las exportaciones, con poco "
                   "empleo y pocos eslabonamientos: no integra a la población pobre (Jiménez, "
                   "2013). En 2024 el PBI minero creció 3.0% y el total, 3.5%."),
                  cadena=[
                            "minería: 12.9% del PBI, 63% de las exportaciones",
                            "intensiva en capital: poco empleo directo",
                            "pocos eslabonamientos con otros sectores",
                            "el crecimiento minero no integra a los pobres",
                            "la lección: diversificar (m115)",
                        ],
                  fuente=Fuente(995, "843", 836, "ser intensivo en capital y producir pocos eslabonamientos con otros sectores",
                                "el modelo primario exportador")),
    ],
    verificaciones=[
        Verificacion("la minería co-mueve con el crecimiento (m109, m26)", _v_mineria_comueve),
        Verificacion("la minería varía más que el PBI total", _v_mineria_amplifica),
        Verificacion("la paradoja del enclave: mucho valor, poco empleo", _v_enclave),
        Verificacion("2015-16: maduran proyectos, sube el volumen (m26)", _v_nuevas_minas),
    ],
    notas=("La minería es 12.9% del PBI y 63% de las exportaciones (corr +0.53 con el "
           "crecimiento, y varía más), pero da poco empleo y tiene pocos eslabonamientos. "
           "Mucho valor sin empleo masivo → diversificar (m115)."),
)
