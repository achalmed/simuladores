"""simuladores/macro/modelos/nivel_12/m111_fed_capitales.py — la FED y los flujos de capital hacia el Perú (nivel 12).

El canal financiero del exterior, complemento del real (m110). Con la paridad de tasas E = E^e + (r* − r), una tasa
más baja en Estados Unidos aprecia el sol y una más alta lo deprecia, con lo demás dado. En los datos: entre 2009 y
2012, con la FED cerca de cero, el tipo de cambio bajó de 3.01 a 2.64; en niveles anuales la tasa de la FED y el tipo
de cambio correlacionan +0.42, y las tasas de la FED y del BCRP, +0.54. Pero lo demás no está dado: entre 2012 y 2015
el sol se depreció de 2.64 a 3.19 con la FED en cero (cayeron los precios de los metales, Dancourt, 2016), en 2021 se
debilitó a 3.88 con la FED en 0.08% (incertidumbre política) y en 2022-2023 se apreció a 3.74 mientras la FED subía,
porque el BCRP había subido antes (desde agosto de 2021) y más.

Procedencia: tasa del BCRP (PD04722MM) y tipo de cambio (PN01207PM), datos BCRP; la tasa de la FED (funds rate
efectiva, promedio anual) es dato público de la Reserva Federal que se embebe como ILUSTRATIVO (no descargado).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


# Tasa de la FED (effective federal funds rate, promedio anual, %). Dato público
# (Reserva Federal / FRED serie DFF); declarado ILUSTRATIVO — no descargado
# (FRED bloqueado desde este entorno). Valores de conocimiento público.
_FED = {2004: 1.35, 2005: 3.22, 2006: 4.97, 2007: 5.02, 2008: 1.92, 2009: 0.16,
        2010: 0.18, 2011: 0.10, 2012: 0.14, 2013: 0.11, 2014: 0.09, 2015: 0.13,
        2016: 0.40, 2017: 1.00, 2018: 1.83, 2019: 2.16, 2020: 0.38, 2021: 0.08,
        2022: 1.68, 2023: 5.03, 2024: 5.16}


def _series():
    anos_t, tasa = _datos_bcrp.serie("tasa_ref", anual=True)
    anos_e, tc = _datos_bcrp.serie("tipo_cambio", anual=True)
    anos = np.array(sorted(set(int(a) for a in anos_t) & set(_FED)))
    fed = np.array([_FED[int(a)] for a in anos])
    bcrp = np.array([tasa[list(anos_t).index(a)] for a in anos])
    tc_v = np.array([tc[list(anos_e).index(a)] for a in anos])
    return anos.astype(float), fed, bcrp, tc_v


def _idx(anos, p):
    a = int(p["anio_foco"])
    return int(list(anos.astype(int)).index(a)) if a in anos.astype(int) else len(anos) - 1


def _curvas(p):
    anos, fed, bcrp, tc = _series()
    return {"lineas": {"tasa de la FED (EE.UU., %)": (anos, fed, config.ROJO),
                       "tasa de referencia del BCRP (%)": (anos, bcrp, config.AZUL2)},
            "puntos": [(2009.0, float(fed[anos == 2009][0]), "2009-12: FED ≈ 0, el sol se aprecia"),
                       (2023.0, float(fed[anos == 2023][0]), "2022-23: la FED sube")],
            "anotacion": (f"tasa FED (dato público) vs tasa BCRP (PD04722MM)\n"
                          f"corr $= {_datos_bcrp.correlacion(fed, bcrp):+.2f}$: las tasas se mueven juntas (m50)\n"
                          "pero en 2021-22 el BCRP subió antes que la FED")}


def _resultados(p):
    anos, fed, bcrp, tc = _series()
    i = _idx(anos, p)
    return {"corr(FED, tasa BCRP)": float(_datos_bcrp.correlacion(fed, bcrp)),
            "corr(FED, tipo de cambio)": float(_datos_bcrp.correlacion(fed, tc)),
            "tipo de cambio 2009 (FED≈0, entra capital)": float(tc[anos == 2009][0]),
            "tipo de cambio 2012 (tras años de FED≈0)": float(tc[anos == 2012][0]),
            "tasa FED del año elegido (%)": float(fed[i]),
            "tasa BCRP del año elegido (%)": float(bcrp[i]),
            "tipo de cambio del año elegido": float(tc[i])}


def _ecuaciones_calibradas(p):
    anos, fed, bcrp, tc = _series()
    i = _idx(anos, p)
    return [f"$E = E^e + (r^* - r)$: en {int(anos[i])}, $r^* - r = {fed[i]:.2f} - {bcrp[i]:.2f} = {fed[i] - bcrp[i]:+.2f}$, $E = {tc[i]:.2f}$",
            f"$r$(FED, BCRP) $= {_datos_bcrp.correlacion(fed, bcrp):+.2f}$; $r$(FED, tipo de cambio) $= {_datos_bcrp.correlacion(fed, tc):+.2f}$"]


_P0 = {"anio_foco": 2023.0}


def _v_peru_sigue_fed():
    anos, fed, bcrp, tc = _series()
    c = _datos_bcrp.correlacion(fed, bcrp)
    return c > 0.4, \
        (f"la tasa del BCRP y la de la FED se mueven juntas (corr {c:+.2f}): con movilidad de capitales, "
         "la tasa de fuera pesa en la de casa (m50); no separa la respuesta del BCRP a su propia inflación (m100)")


def _v_fed_barato_capitales():
    anos, fed, bcrp, tc = _series()
    tc09 = float(tc[anos == 2009][0])
    tc12 = float(tc[anos == 2012][0])
    return tc12 < tc09, \
        (f"con la FED en ≈0 (2009-2012) el sol se APRECIÓ ({tc09:.2f}→{tc12:.2f} S//US$), como pide la paridad; "
         "esos años subieron también los precios de los metales")


def _v_fed_sube_presiona():
    anos, fed, bcrp, tc = _series()
    c = _datos_bcrp.correlacion(fed, tc)
    return c > 0.25, \
        (f"en niveles, más tasa de la FED va con un dólar más caro (corr {c:+.2f}), el signo de la paridad; "
         "en 2022-23 no se cumplió: el sol se apreció mientras la FED subía")


def _v_2021_idiosincratico():
    anos, fed, bcrp, tc = _series()
    fed21 = float(fed[anos == 2021][0])
    tc21 = float(tc[anos == 2021][0])
    tc19 = float(tc[anos == 2019][0])
    return fed21 < 0.5 and tc21 > tc19 + 0.3, \
        (f"2021 es el matiz de m104: la FED seguía en ≈0 ({fed21:.2f}%) y aun así el sol se debilitó "
         f"({tc19:.2f}→{tc21:.2f}) — los retiros por la incertidumbre política (BCRP, REF de noviembre de 2024) pesaron más que la FED")


MODELO = Modelo(
    id="m111", nivel=12,
    nombre="FED → flujo de capitales hacia el Perú (BCRP)",
    xlabel="Año", ylabel="Tasa de interés (%)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2004, 2024, 1, "Año a destacar (ciclo de la FED)",
                  grupo="análisis", definicion="año a inspeccionar; 2012: FED en cero; 2021: sol débil con la FED en cero",
                  unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto de la política monetaria y del tipo de cambio del Perú acompaña a "
                  "la Reserva Federal de EE.UU.?"),
        variables=[
                      ("r*", "tasa de la Reserva Federal de EE.UU. (dato público, ilustrativo)"),
                      ("r", "tasa de referencia del BCRP (PD04722MM)"),
                      ("E", "tipo de cambio PEN/USD (PN01207PM)"),
                  ],
        derivacion=[
                       "E = E^e + (r^* - r) \\quad (12.12)",
                       ("\\Delta r^* < 0,\\; \\Delta r = \\Delta E^e = 0 \\Rightarrow \\Delta E = "
                        "\\Delta r^* < 0"),
                       "r(FED, BCRP) = 0.54, \\quad r(FED, E) = 0.42",
                   ],
        contexto=("Este modelo es el complemento financiero de m110. Su protagonista es la "
                  "tasa de la Reserva Federal, y su ecuación, la paridad de tasas: con lo "
                  "demás dado, si la tasa de fuera baja, el sol se aprecia; si sube, se "
                  "deprecia. Dancourt (2016) documenta el canal del crédito en dólares: una de "
                  "las causas de las restricciones de crédito externo son los ajustes de la "
                  "política monetaria norteamericana, como el de 2013. Entre 2009 y 2012, con "
                  "la FED cerca de cero, el tipo de cambio bajó de 3.01 a 2.64. En niveles "
                  "anuales de 2004 a 2024, la tasa de la FED y el tipo de cambio correlacionan "
                  "+0.42, y la tasa de la FED y la del BCRP, +0.54. Es la restricción del "
                  "trilema de m50: un país no puede tener a la vez libre movimiento de "
                  "capitales, tipo de cambio fijo y política monetaria independiente; el Perú "
                  "combina movilidad de capitales con una flotación administrada (m102). Pero "
                  "la paridad vale con lo demás dado, y en los datos lo demás se mueve. Entre "
                  "2012 y 2015 el sol se depreció de 2.64 a 3.19 con la FED en cero: cayeron "
                  "los precios de los metales. En 2021 se debilitó a 3.88 con la FED en 0.08%: "
                  "los fondos sufrieron retiros por la incertidumbre política (BCRP, 2024). Y "
                  "en 2022 y 2023, cuando la FED subió a 5%, el sol se apreció a 3.74: el BCRP "
                  "subía desde agosto de 2021 y su tasa media de 2023 fue 7.5%."),
        autores=("Datos: BCRP (PD04722MM tasa de referencia, PN01207PM tipo de cambio); tasa "
                 "de la FED = dato público de la Reserva Federal, ilustrativo (no descargado); "
                 "la paridad: Calibre 75, (12.12); el crédito en dólares y la FED: Dancourt "
                 "(2016); el trilema: Mankiw (Calibre 1052) y m50; 2021: BCRP, REF de "
                 "noviembre de 2024."),
        supuestos=[
                      ("La tasa de la FED se embebe como dato público ILUSTRATIVO (promedio "
                       "anual de la funds rate efectiva): no se descargó."),
                      ("La correlación FED-BCRP (+0.54) no es una estimación de la reacción "
                       "del BCRP, que responde a su propia inflación (m100)."),
                      ("El canal opera por los flujos de capital (m50); se ilustra con tasas y "
                       "tipo de cambio, no con la serie de flujos."),
                  ],
        ecuaciones=[
            Ecuacion("E = E^e + (r^* - r)",
                     "dinero barato global",
                     "si la tasa de fuera baja, el sol se aprecia; si sube y la de casa no, se deprecia.",
                     fuente=Fuente(75, "448", 448, "se obtiene la ecuación que relaciona el nivel de actividad económica con sus determinantes",
                                   "la paridad, (12.12)"), numero="(12.12)",
                     relacion="literal",
                     notacion="r* → FED; r → BCRP"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "las dos tasas se mueven juntas: la autonomía tiene límite.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → tasa de la FED; y → tasa del BCRP, o tipo de cambio"),
        ],
        intuicion=("La imagen son dos tasas que suben y bajan en épocas parecidas, aunque no "
                   "siempre en el mismo orden: en 2021 y 2022 el BCRP subió antes. La paridad "
                   "explica por qué importa la diferencia entre ambas y no solo la de fuera: "
                   "en 2023, con la FED en 5.03% y el BCRP en 7.54%, la diferencia favorecía "
                   "al sol, que se apreció. Los otros episodios enseñan lo que la ecuación da "
                   "por dado. En 2012-2015 cambió el precio de los metales, en 2021 el riesgo "
                   "local. El tipo de cambio responde a la FED, a los precios de lo que se "
                   "exporta (m104) y al riesgo del país, y en cada momento manda una fuerza "
                   "distinta. La flotación (m102) y las reservas (m86) son lo que permite "
                   "absorberlas."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre la FED, la "
                    "tasa del BCRP y el tipo de cambio (corr +0.54 y +0.42), con tres "
                    "episodios que no siguen a la FED: 2013-15, 2021 y 2022-23."),
        limitaciones=[
                         ("Tasa de la FED ilustrativa (no descargada): el modelo no la "
                          "adquiere por conector."),
                         ("Sin la serie de flujos de capital: el canal se INFIERE de tasas y "
                          "tipo de cambio, no se mide. FMI (2016), citado por Dancourt (2016, "
                          "p. 14), no halla respuesta significativa de los flujos brutos al "
                          "diferencial de tasas en 22 economías emergentes."),
                         ("La correlación +0.54 no separa seguir a la FED de responder a la "
                          "propia inflación (m100)."),
                     ],
        evolucion=("Completa la dimensión externa: m110 el canal real (comercio), m111 el "
                   "financiero (FED). Retoma el trilema de m50 y m104 (el tipo de cambio), y "
                   "motiva las reservas (m86) y la flotación (m102). El nivel sigue con los "
                   "canales sectoriales (m112 minería, m113 inflación importada) y el cierre "
                   "(m115)."),
        fuentes=[Fuente(1145, "5", 10, "ajustes en la política monetaria norteamericana",
                        "el crédito en dólares sigue a la Reserva Federal"),
                 Fuente(1052, "532", 533, "Un país no puede tener libre movimiento de capitales, un tipo de cambio fijo",
                        "el trilema"),
                 Fuente(10175, "133", 133, "entre agosto de 2021 y enero de 2023, que combinó choques",
                        "el BCRP subió desde agosto de 2021"),
                 Fuente(1145, "6", 11, "presionan el tipo de cambio al alza",
                        "el dólar sube en las épocas de precios bajos (2013-15)")],
        graficos=[FuenteGrafica("reproduce", Fuente(10175, "28", 28, "TASA DE INTERÉS DE POLÍTICA",
                                       "la tasa de la Reserva Federal en el tiempo"),
                                "Gráfico 18",
                                ejes="año en abscisas; tasa en ordenadas",
                                como="La línea de la Reserva Federal, con promedios anuales; en lugar de los otros "
                                     "bancos centrales va el BCRP.")],
    ),
    escenarios=[
        Escenario("dinero_barato", "la FED en ≈0 y el sol al alza (2012)",
                  {"anio_foco": 2012.0},
                  ("con la FED cerca de cero (0.14% en 2012) y el BCRP en 4.25%, la paridad "
                   "pide un sol más fuerte: el tipo de cambio bajó de 3.01 en 2009 a 2.64 en "
                   "2012. Después, con la FED todavía en cero, subió a 3.19 en 2015: la tasa "
                   "no actúa sola."),
                  cadena=[
                            "la FED baja a ≈0",
                            "la diferencia de tasas favorece al sol",
                            "E baja de 3.01 a 2.64 (2009-2012)",
                            "en 2013-15 sube con la FED aún en cero: caen los metales",
                        ],
                  fuente=Fuente(1145, "14", 19, "cercana a cero, se mantendrá allí por un periodo prolongado",
                                "la tasa externa en cero por años")),
        Escenario("idiosincratico_2021", "cuando manda el riesgo local (2021, m104)",
                  {"anio_foco": 2021.0},
                  ("2021: la FED seguía en 0.08% y el sol se debilitó a 3.88 (3.34 en 2019). "
                   "El BCRP registra retiros de los fondos por la incertidumbre política: el "
                   "riesgo del país pesó más que la FED."),
                  cadena=[
                            "la FED aún en ≈0 (2021)",
                            "incertidumbre política interna",
                            "retiros de los fondos",
                            "el sol se debilita pese a la FED en cero",
                        ],
                  fuente=Fuente(9936, "75", 77, "junio del 2022 debido a retiros asociados a la incertidumbre",
                                "el riesgo local de 2021-2022")),
    ],
    verificaciones=[
        Verificacion("las tasas de la FED y del BCRP se mueven juntas (m50)", _v_peru_sigue_fed),
        Verificacion("FED en cero (2009-12): el sol se aprecia", _v_fed_barato_capitales),
        Verificacion("más tasa de la FED va con un dólar más caro", _v_fed_sube_presiona),
        Verificacion("2021: el riesgo local pesó más que la FED (m104)", _v_2021_idiosincratico),
    ],
    notas=("El canal financiero externo: las tasas de la FED y del BCRP se mueven juntas (corr "
           "+0.54) y más tasa de la FED va con un dólar más caro (+0.42). No basta: 2013-15 y "
           "2021 (sol débil con la FED en cero) y 2022-23 (sol fuerte con la FED al alza)."),
)
