"""simuladores/macro/modelos/nivel_12/m106_inversion_publica.py — inversión pública y crecimiento (nivel 12).

Abre el bloque FISCAL del laboratorio del Perú. La teoría da dos canales para
la inversión pública: demanda (es gasto, activa el multiplicador m04) y
oferta (construye infraestructura, eleva la capacidad m26). El Perú expandió
su inversión pública de ~2.9% del PBI (2004) a ~5.2% (2024), 1.8 veces.
Y sin embargo la correlación de ese cociente con el crecimiento es ~0 (−0.07).
El modelo enseña que la correlación cruda ENGAÑA: el cociente tiene el PBI en
el denominador, así que sube cuando el PBI cae. En variaciones reales la
inversión pública acompaña al ciclo (+0.64): es PROCÍCLICA por la regla de
déficit, como la describe Dancourt (2016). La excepción es 2009: ante la crisis
global subió de 4.5% a 5.7% del PBI mientras el crecimiento caía de 9.2% a 1.1%.
En ningún caso la correlación es el efecto: gasto y ciclo se mueven juntos
(endogeneidad), lo que hace difícil medir el multiplicador (m70, m107).

Procedencia: datos BCRP PM10081FA (inversión pública, % del PBI) y PN01728AM
(PBI var%), muestra 2004-2024; la lectura del ciclo, Dancourt (2016). La
variación real de la inversión se aproxima con su cociente y el crecimiento
del PBI. Correlación descriptiva, NO causal (regla del pipeline).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, inv = _datos_bcrp.serie("inv_publica", anual=True)
    _, g = _datos_bcrp.serie("pbi_var", anual=True)
    return anos, inv, g


def _variacion_real(inv, g):
    """Variación real (%) de la inversión pública: su cociente sobre el PBI por el crecimiento del PBI."""
    return 100 * ((1 + g[1:] / 100) * inv[1:] / inv[:-1] - 1)


def _idx(anos, p):
    a = int(p["anio_foco"])
    return int(list(anos).index(a)) if a in anos else len(anos) - 1


def _curvas(p):
    anos, inv, g = _series()
    i = _idx(anos, p)
    corr = _datos_bcrp.correlacion(inv, g)
    puntos = [(2009.0, float(inv[anos == 2009][0]), "2009: estímulo (inv ↑, PBI ↓)")]
    if int(anos[i]) != 2009:                          # evita duplicar la etiqueta de 2009
        puntos.append((float(anos[i]), float(inv[i]),
                       f"{int(anos[i])}: inv {inv[i]:.1f}%, PBI {g[i]:+.1f}%"))
    var = _variacion_real(inv, g)
    puntos = [(x, float(var[anos[1:] == x][0]), e) for x, _y, e in puntos if x > anos[0]]
    return {"lineas": {"inversión pública real (var. %)": (anos[1:], var, config.VERDE),
                       "PBI real (var. %)": (anos[1:], g[1:], config.AZUL2)},
            "puntos": puntos,
            "anotacion": (f"inversión pública (PM10081FA) vs PBI (PN01728AM)\n"
                          f"la inversión subió de {inv[0]:.1f}% a {inv[-1]:.1f}% del PBI ({inv[-1] / inv[0]:.1f}×)\n"
                          f"corr del cociente con el crecimiento = {corr:+.2f}; de las variaciones = "
                          f"{_datos_bcrp.correlacion(var, g[1:]):+.2f} (procíclica)")}


def _resultados(p):
    anos, inv, g = _series()
    i = _idx(anos, p)
    m = anos != 2020
    return {"corr(inversión pública %PBI, crecimiento)": float(_datos_bcrp.correlacion(inv, g)),
            "corr excluyendo 2020 (COVID)": float(_datos_bcrp.correlacion(inv[m], g[m])),
            "inversión pública media 2004-2024 (% PBI)": float(inv.mean()),
            "inversión pública 2004 (% PBI)": float(inv[0]),
            "inversión pública 2024 (% PBI)": float(inv[-1]),
            "inversión pública del año elegido (% PBI)": float(inv[i]),
            "crecimiento del año elegido (%)": float(g[i])}


def _ecuaciones_calibradas(p):
    anos, inv, g = _series()
    i = max(_idx(anos, p), 1)
    var_i = _variacion_real(inv, g)[i - 1]
    return [f"inversión pública: ${inv[0]:.1f}\\%\\to{inv[-1]:.1f}\\%$ del PBI (2004-2024, {inv[-1] / inv[0]:.1f}×)",
            f"$\\Delta\\%I^g_{{{int(anos[i])}}} = 100[(1 {g[i] / 100:+.3f})\\cdot {inv[i]:.2f}/{inv[i - 1]:.2f} - 1] = {var_i:+.1f}\\%$",
            f"corr con el crecimiento $= {_datos_bcrp.correlacion(inv, g):+.2f}$ con el cociente; "
            f"${_datos_bcrp.correlacion(_variacion_real(inv, g), g[1:]):+.2f}$ con las variaciones reales (procíclica): no es el efecto"]


_P0 = {"anio_foco": 2009.0}


def _v_inversion_subio():
    anos, inv, g = _series()
    return inv[-1] > inv[0] and inv.max() > 5 and inv[0] < 3.5, \
        (f"el Perú expandió la inversión pública de {inv[0]:.1f}% a {inv[-1]:.1f}% del PBI (2004-2024, {inv[-1] / inv[0]:.1f} veces): "
         "capacidad (m26) y demanda (multiplicador, m04)")


def _v_correlacion_enganosa():
    anos, inv, g = _series()
    corr = _datos_bcrp.correlacion(inv, g)
    return corr < 0.15, \
        (f"la correlación inversión pública-crecimiento es {corr:+.2f} (~0, incluso negativa): NO significa "
         "que la inversión pública no sirva — el cociente tiene el PBI en el denominador y sube cuando el PBI cae")


def _v_2009_estimulo():
    anos, inv, g = _series()
    i08 = list(anos).index(2008)
    i09 = list(anos).index(2009)
    return inv[i09] > inv[i08] and g[i09] < g[i08], \
        (f"2009 es el caso de manual: la inversión pública subió {inv[i08]:.1f}%→{inv[i09]:.1f}% del PBI mientras "
         f"el crecimiento caía {g[i08]:+.1f}%→{g[i09]:+.1f}% — el estímulo contracíclico ante la crisis global, la excepción (Dancourt, 2016)")


def _v_endogeneidad_sistematica():
    anos, inv, g = _series()
    var = _variacion_real(inv, g)
    m = (anos[1:] != 2020) & (anos[1:] != 2021)
    corr = _datos_bcrp.correlacion(var[m], g[1:][m])
    return corr > 0.2, \
        (f"en variaciones reales, sin 2020-2021, la correlación es {corr:+.2f} > 0: la inversión pública es procíclica "
         "(Dancourt, 2016, p. 5). Esa endogeneidad hace difícil medir el multiplicador (m70, m107)")


def _cifras():
    """Las cifras del texto, del dato."""
    anos, inv, g = _series()
    var = _variacion_real(inv, g)
    sin20 = anos != 2020
    sin = (anos[1:] != 2020) & (anos[1:] != 2021)
    return {"cociente": _datos_bcrp.correlacion(inv, g), "sin20": _datos_bcrp.correlacion(inv[sin20], g[sin20]),
            "var": _datos_bcrp.correlacion(var, g[1:]), "var_sin": _datos_bcrp.correlacion(var[sin], g[1:][sin])}


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _cifras()


MODELO = Modelo(
    id="m106", nivel=12,
    nombre="Inversión pública → crecimiento (BCRP)",
    xlabel="Año", ylabel="Variación real (%)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2004, 2024, 1, "Año a destacar (inversión vs crecimiento)",
                  grupo="análisis", definicion="año a inspeccionar; 2009 es el estímulo contracíclico, la excepción",
                  unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="El Perú subió su inversión pública de 2.9% a 5.2% del PBI, pero no correlaciona con el crecimiento. ¿No sirve la inversión pública?",
        variables=[
            ("s_t", "inversión pública, % del PBI (BCRP PM10081FA)"),
            ("Δ%I^g_t", "variación real de la inversión pública, armada con s y g"),
            ("g_t", "crecimiento del PBI (BCRP PN01728AM)"),
        ],
        derivacion=[
            "I^g_t = s_t\\,PBI_t",
            "\\frac{I^g_t}{I^g_{t-1}} = (1+g_t)\\,\\frac{s_t}{s_{t-1}}",
            "\\Delta\\%I^g_t = 100\\left[(1+g_t)\\,\\frac{s_t}{s_{t-1}} - 1\\right]",
            "r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}, "
            "\\quad x = \\Delta\\%I^g, \\; y = g",
        ],
        contexto=("Este modelo abre el bloque fiscal del laboratorio del Perú con una paradoja. La "
         "teoría da razones para que la inversión pública impulse el crecimiento: por el lado "
         "de la demanda es gasto que activa el multiplicador (m04), y por el de la oferta "
         "construye la infraestructura que eleva la capacidad (m26). La inversión pública "
         "peruana pasó de 2.9% del PBI en 2004 a 5.2% en 2024, 1.8 veces, con un máximo de "
         "5.9% en 2010. Y sin embargo la correlación entre esa razón y el crecimiento es casi "
         f"nula ({_mas(_C['cociente'])}). ¿Debemos concluir que no sirve? No. Primero, la vara: el cociente "
         "sobre el PBI sube cuando el PBI cae, aunque la inversión no se mueva. Medida en "
         f"variaciones reales, acompaña al ciclo (correlación de {_mas(_C['var'])}). Dancourt (2016) lo "
         "explica por la regla de déficit, que la vuelve PROCÍCLICA: aumenta en los auges y "
         "disminuye en las recesiones; con estas cuentas cae 2.3% en 2014 y 6.7% en 2015, "
         "mientras la economía se enfriaba. La excepción que señala es 2008-2009: en 2009 "
         "subió de 4.5% a 5.7% del PBI (27.6% real) cuando el crecimiento bajó de 9.2% a 1.1%."
         " No es la única del cuadro: en 2011, con el PBI creciendo 6.4%, la inversión pública"
         " cayó 12.5%. Segundo, la causalidad: si la inversión se mueve con el ciclo, su "
         "correlación con el crecimiento no mide su efecto. Es la ENDOGENEIDAD que hace "
         "difícil medir el multiplicador fiscal (m70, m107)."),
        autores=("Datos: BCRP (PM10081FA inversión pública % PBI, PN01728AM PBI); los canales "
         "demanda/oferta: m04/m26; la inversión pública en el ciclo: Dancourt (2016); la "
         "dificultad de medir multiplicadores: m70."),
        supuestos=[
            "Correlación descriptiva: cuantifica co-movimiento, no el efecto causal de la inversión pública (que exige identificación, m70).",
            "La inversión pública (% PBI) del BCRP se toma como dato; su EJECUCIÓN efectiva y CALIDAD (que afectan el impacto real) no se modelan aquí.",
            "La variación real de la inversión se aproxima con el cociente y el crecimiento del PBI: supone que los precios de la inversión y del PBI varían igual.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%I^g_t = 100\\left[(1+g_t)\\,\\frac{s_t}{s_{t-1}} - 1\\right]",
                     "la inversión pública real",
                     "la inversión pública es una parte s del PBI: crece si crece el PBI o si sube su "
                     "parte.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="algebra",
                     pasos="con Ig = s·PBI, Ig(t)/Ig(t−1) = [s(t)/s(t−1)]·(1 + g(t)); se resta 1, como en "
                           "[11.25]",
                     notacion="s → inversión pública en % del PBI"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     f"con el cociente sobre el PBI, cerca de cero; con las variaciones reales, {_mas(_C['var'])}: la "
                     "inversión pública acompaña al ciclo.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → inversión pública (% PBI); y → g"),
            Ecuacion("G = \\alpha_7 L + \\alpha_8 P^* + \\ldots + DF^M",
                     "por qué engaña",
                     "el gasto es endógeno: depende de la actividad, del precio de exportación y de la "
                     "meta de déficit: con la meta fija, sube en los auges.",
                     fuente=Fuente(1159, "6", 11, "el presupuesto fiscal",
                                   "la ecuación del gasto público"), numero="(5)",
                     relacion="literal"),
        ],
        intuicion=("En 2009, crisis mundial, el crecimiento peruano cae de 9.2% a 1.1% y la inversión "
         "pública sube 27.6% en términos reales. Quien solo mire ese año vería 'más inversión "
         "pública, menos crecimiento' y concluiría que invertir hace daño; pero en 2009 la "
         "inversión subió en respuesta a la caída (la excepción contracíclica de Dancourt, "
         "2016). Es la trampa de causalidad inversa de m101, ahora en lo fiscal. En la mayoría"
         " de los años pasa lo contrario: la inversión pública sube con el auge y se recorta "
         "con la caída, porque la regla de déficit la ata al ingreso fiscal. En los dos casos "
         "la inversión se mueve POR el ciclo, y por eso medir el multiplicador exige encontrar"
         " variaciones del gasto que NO respondan a él (m70). La moraleja: antes de leer una "
         "correlación, mirar cómo está medida la variable. Con el cociente sobre el PBI no hay"
         " relación; con las variaciones la hay y es positiva, y ninguna de las dos es el "
         "efecto."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre "
                    "inversión pública y crecimiento. El resultado es que la "
                    f"correlación es ~0/negativa ({_mas(_C['cociente'])}, y {_mas(_C['sin20'])} sin COVID) con el "
                    f"cociente sobre el PBI y positiva ({_mas(_C['var'])}) con las variaciones "
                    "reales; ninguna mide el efecto — eso exige identificación (m70)."),
        limitaciones=[
            "Correlación, no efecto: la inversión se mueve con el ciclo; el efecto causal exige "
            "identificación (variación exógena del gasto, m70) — el trabajo de m107.",
            f"La correlación de las variaciones baja a {_mas(_C['var_sin'])} sin 2020 y 2021; Dancourt (2016, pp. 5 y "
            "12) describe la inversión pública como procíclica por la regla de déficit, con 2008-2009 "
            "como única excepción de las últimas siete recesiones.",
            "Ignora la calidad del gasto: el cociente no dice qué proyectos se hicieron ni cuánto "
            "rinden.",
            "Nivel agregado y anual: mezcla todo el gasto de capital público.",
        ],
        evolucion=("Abre el bloque fiscal mostrando, con el episodio de 2009, la endogeneidad de la "
         "inversión pública — el obstáculo central para medir su efecto. m107 lo enfrenta: "
         "cómo se estima (y cómo NO se estima) el multiplicador fiscal (m70). m108 pasa a la "
         "deuda y su sostenibilidad (m64). Juntos son la política fiscal peruana con datos."),
        fuentes=[Fuente(1145, "5", 10, "Esta regla fiscal genera una inversión pública pro cíclica",
                        "el contrapunto: la regla de déficit vuelve procíclica la inversión pública"),
                 Fuente(1145, "12", 17, "cuando el banco central bajó la tasa de interés y el ministerio de economía aumentó",
                        "2008-2009, la excepción contracíclica")],
        graficos=[FuenteGrafica("reproduce", Fuente(1145, "17", 22, "PBI e inversión pública",
                                       "las dos variaciones en el tiempo"),
                                "Gráfico 10",
                                ejes="tiempo en abscisas; variación % real en ordenadas",
                                como="Las variaciones reales del PBI y de la inversión pública, anuales y en un "
                                     "solo eje; la de la inversión se arma con su cociente sobre el PBI.")],
    ),
    escenarios=[
        Escenario("boom_2008", "el boom privado (2008)",
                  {"anio_foco": 2008.0},
                  "2008: crecimiento altísimo (9.2%) con la inversión pública real creciendo 38.6%, "
                   "aunque solo sea 4.5% del PBI: en el auge la inversión pública también sube "
                   "(procíclica, Dancourt).",
                  cadena=[
                      "superciclo, boom (2008)",
                      "el crecimiento es muy alto (9.2%)",
                      "los ingresos fiscales suben y la regla de déficit deja gastar más",
                      "la inversión pública real crece 38.6%",
                      "la correlación de las variaciones es positiva (procíclica)",
                  ],
                  fuente=Fuente(1145, "5", 10, "que aumenta en los auges y disminuye en las recesiones",
                                "la inversión pública sube en el auge")),
        Escenario("reciente_2024", "el esfuerzo reciente (2024)",
                  {"anio_foco": 2024.0},
                  "2024: la inversión pública real crece 10.6% y llega a 5.2% del PBI, con un PBI que "
                   "crece 3.5% después de −0.3% en 2023: otra vez se mueven en el mismo sentido.",
                  cadena=[
                      "PBI de −0.3% en 2023 a 3.5% en 2024",
                      "inversión pública real de −1.5% a +10.6%",
                      "llega a 5.2% del PBI",
                      "se mueven juntas, pero eso no mide el efecto",
                  ],
                  fuente=Fuente(10258, "94", 96, "La formación bruta de capital del Gobierno General se incrementó en 6,3 por ciento",
                                "la inversión pública reciente")),
    ],
    verificaciones=[
        Verificacion("la inversión pública subió de menos de 3.5% a más de 5% del PBI", _v_inversion_subio),
        Verificacion("la correlación con el crecimiento engaña (~0)", _v_correlacion_enganosa),
        Verificacion("2009: el estímulo contracíclico (inv ↑, PBI ↓)", _v_2009_estimulo),
        Verificacion("en variaciones reales la inversión pública es procíclica", _v_endogeneidad_sistematica),
    ],
    notas=f"El cociente inversión pública/PBI no correlaciona con el crecimiento (~0): tiene el PBI en el denominador. En variaciones reales es PROCÍCLICA ({_mas(_C['var'])}, Dancourt), salvo 2009. Ninguna correlación es el efecto (m70, m107).",
)
