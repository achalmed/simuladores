"""simuladores/macro/modelos/nivel_12/m105_terminos_intercambio.py — términos de intercambio: PIB vs ingreso (nivel 12).

Cierra el bloque del canal externo pasando del cobre (m103) a los TÉRMINOS DE
INTERCAMBIO (BCRP PN38923BM, el precio de lo que el Perú exporta sobre el precio
de lo que importa). Dos hallazgos:

  (1) los términos de intercambio y el cobre van juntos (corr +0.85 en niveles);
  (2) su variación casi no correlaciona con el crecimiento del PBI (+0.03). El PBI
      mide VOLUMEN (cuánto se produce), y una mejora de términos de intercambio es
      un efecto de PRECIO que eleva el INGRESO (cuánto compra lo producido). El
      BCRP lo mide aparte (efecto términos de intercambio, PM04904AA): de −27.7
      mil millones de soles en 2004 a +56.1 en 2024. De 2005 a 2013 el INGRESO
      creció 8.1 % anual y el PBI 6.6 % (+1.5 pp); en 2024, 7.5 % y 3.5 %.

Procedencia: datos BCRP PN38923BM (términos de intercambio, índice 2007=100),
PM04901AA (PBI, millones S/2007) y PM04904AA (efecto términos de intercambio
sobre el ingreso nacional, millones S/2007), muestra 2004-2024. El ingreso con
ajuste por términos de intercambio, por De Gregorio.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, tdi = _datos_bcrp.serie("terminos_intercambio", anual=True)
    _, pbi = _datos_bcrp.serie("pbi_soles", anual=True)
    _, eti = _datos_bcrp.serie("efecto_ti", anual=True)
    ingreso = pbi + eti                             # ingreso real bruto (PBI + efecto TdI)
    gp = np.diff(pbi) / pbi[:-1] * 100
    gi = np.diff(ingreso) / ingreso[:-1] * 100
    return anos, tdi, pbi, eti, ingreso, gp, gi


def _idx_foco(anos, p):
    a = int(p["anio_foco"])
    ax = anos[1:]
    return int(np.clip(list(ax).index(a) if a in ax else len(ax) - 1, 0, len(ax) - 1))


def _curvas(p):
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    ax = anos[1:]
    i = _idx_foco(anos, p)
    return {"lineas": {"crecimiento del PBI (volumen, %)": (ax, gp, config.AZUL2),
                       "crecimiento del ingreso nacional (con efecto TdI, %)": (ax, gi, config.DORADO)},
            "puntos": [(float(ax[i]), float(gi[i]),
                        f"{int(ax[i])}: ingreso {gi[i]:+.1f}% vs PBI {gp[i]:+.1f}%")],
            "anotacion": (f"PBI (volumen) vs ingreso (PN38923BM, PM04901/04AA)\n"
                          f"2005-13: PBI {gp[:9].mean():+.1f}%, ingreso {gi[:9].mean():+.1f}% "
                          f"(+{gi[:9].mean()-gp[:9].mean():.1f} pp)\n"
                          "la TdI mueve el INGRESO, no el volumen (m89)")}


def _resultados(p):
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    _, cobre = _datos_bcrp.serie("cobre", anual=True)
    i = _idx_foco(anos, p)
    iabs = list(anos).index(int(anos[1:][i]))
    dtdi = np.diff(tdi) / tdi[:-1] * 100
    return {"corr(términos de intercambio, cobre)": float(_datos_bcrp.correlacion(tdi, cobre)),
            "corr(Δ términos de intercambio, crecimiento PBI)": float(_datos_bcrp.correlacion(dtdi, gp)),
            "crecimiento PBI superciclo 2004-13 (%)": float(gp[:9].mean()),
            "crecimiento ingreso superciclo 2004-13 (%)": float(gi[:9].mean()),
            "efecto TdI del año elegido (millones S/2007)": float(eti[iabs]),
            "crecimiento PBI del año elegido (%)": float(gp[i]),
            "crecimiento ingreso del año elegido (%)": float(gi[i])}


def _ecuaciones_calibradas(p):
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    return [f"Ingreso $=$ PBI $+$ Efecto TdI; \\;superciclo: $g_{{ing}}={gi[:9].mean():.1f}\\% > g_{{PBI}}={gp[:9].mean():.1f}\\%$",
            f"$ti$: ${eti[0] / 1000:+.1f}$ (2004) $\\to {eti[-1] / 1000:+.1f}$ (2024), miles de millones de S/ de 2007",
            f"$ingreso_{{2024}} = {pbi[-1] / 1000:.1f} + {eti[-1] / 1000:.1f} = {ingreso[-1] / 1000:.1f}$ miles de millones"]


_P0 = {"anio_foco": 2024.0}


def _v_cobre_mueve_ti():
    anos, tdi, *_ = _series()
    _, cobre = _datos_bcrp.serie("cobre", anual=True)
    c = _datos_bcrp.correlacion(tdi, cobre)
    return c > 0.7, \
        (f"los términos de intercambio del Perú y el cobre van juntos (corr {c:+.2f}): "
         "el precio relativo agregado se parece al del cobre (m103)")


def _v_ti_debil_sobre_volumen():
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    dtdi = np.diff(tdi) / tdi[:-1] * 100
    c = _datos_bcrp.correlacion(dtdi, gp)
    return abs(c) < 0.25, \
        (f"la TdI casi no correlaciona con el PBI (corr {c:+.2f}): porque el PBI mide VOLUMEN, y una "
         "mejora de términos de intercambio es un efecto de PRECIO sobre el INGRESO (m89), no sobre la producción")


def _v_ingreso_mayor_superciclo():
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    return gi[:9].mean() > gp[:9].mean(), \
        (f"en el superciclo el INGRESO creció {gi[:9].mean():.1f}% > PBI {gp[:9].mean():.1f}%: la mejora de "
         f"términos de intercambio (m89) añadió +{gi[:9].mean()-gp[:9].mean():.1f} pp de ingreso por año")


def _v_2024_precio_no_volumen():
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    i24 = list(anos[1:]).index(2024)
    eti_max = eti.max() == eti[list(anos).index(2024)]
    return eti_max and gi[i24] > gp[i24] + 2, \
        (f"2024: términos de intercambio en el máximo de la muestra (efecto +{eti[list(anos).index(2024)]/1000:.0f} mil M S/), "
         f"PBI modesto (+{gp[i24]:.1f}%) pero INGRESO +{gi[i24]:.1f}%: la ganancia fue de PODER ADQUISITIVO "
         "(precio), no de producción (volumen)")


def _cifras():
    """Las cifras del texto, del dato."""
    anos, tdi, pbi, eti, ingreso, gp, gi = _series()
    dtdi = np.diff(tdi) / tdi[:-1] * 100
    sin = (anos[1:] != 2020) & (anos[1:] != 2021)
    sc = anos[1:] <= 2013
    return {"cobre": _datos_bcrp.correlacion(tdi, _datos_bcrp.serie("cobre", anual=True)[1]),
            "pbi": _datos_bcrp.correlacion(dtdi, gp), "ing": _datos_bcrp.correlacion(dtdi, gi),
            "sin": _datos_bcrp.correlacion(dtdi[sin], gp[sin]), "gp_sc": float(gp[sc].mean()), "gi_sc": float(gi[sc].mean()),
            "gp24": float(gp[-1]), "gi24": float(gi[-1]), "eti04": float(eti[0]) / 1000, "eti24": float(eti[-1]) / 1000}


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _cifras()


MODELO = Modelo(
    id="m105", nivel=12,
    nombre="Términos de intercambio → PIB vs ingreso (BCRP)",
    xlabel="Año", ylabel="Crecimiento (%)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2005, 2024, 1, "Año a comparar (PBI vs ingreso)",
                  grupo="análisis", definicion="año a destacar para ver la brecha volumen-ingreso", unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=f"Si en 2024 los términos de intercambio del Perú tocaron un récord, ¿por qué el PBI creció apenas {_C['gp24']:.1f}%?",
        variables=[("TdI_t", "términos de intercambio, índice 2007=100 (BCRP PN38923BM)"),
                   ("PBI_t", "producto — el VOLUMEN de producción (PM04901AA)"),
                   ("Efecto TdI_t", "la ganancia/pérdida de INGRESO por precios (PM04904AA)"),
                   ("Ingreso_t", "PBI + efecto TdI: el poder adquisitivo de lo producido")],
        derivacion=[
            "ingreso_t = PBI_t + ti_t",
            "\\Delta\\%ingreso_t = 100\\,\\frac{(PBI_t-PBI_{t-1}) + (ti_t-ti_{t-1})}{PBI_{t-1}+ti_{t-1}}",
            "r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
        ],
        contexto=("Este modelo cierra el bloque del canal externo con una paradoja. En 2024 los "
         "términos de intercambio del Perú —el precio de lo que exporta dividido por el de lo "
         "que importa— llegaron al máximo de la muestra (índice 136, contra 110 en 2011, el "
         f"pico del superciclo). Y sin embargo el PBI creció {_C['gp24']:.1f}%. ¿No debería ese récord "
         "disparar el crecimiento? Primero, el modelo confirma que los términos de intercambio"
         f" y el cobre van juntos: correlación de {_mas(_C['cobre'])} en niveles. Pero la variación del cobre"
         " se correlaciona +0.45 con el crecimiento (m103) y la de los términos de "
         f"intercambio, {_mas(_C['pbi'])}. La clave es qué mide cada cosa: el PBI mide el VOLUMEN de "
         "producción, y una mejora de términos de intercambio no hace producir más toneladas; "
         "hace que cada tonelada exportada COMPRE más importaciones. Es un efecto de PRECIO "
         "sobre el INGRESO real. El BCRP lo mide: el efecto términos de intercambio pasó de "
         f"{_mas(_C['eti04'], 1)} mil millones de soles de 2007 en 2004 (cuando el índice estaba en 69) a {_mas(_C['eti24'], 1)} "
         "mil millones en 2024. Sumado al PBI da el ingreso: de 2005 a 2013 el INGRESO creció "
         f"{_C['gi_sc']:.1f}% anual frente a un PBI de {_C['gp_sc']:.1f}%, 1.5 puntos más, y en 2024 el PBI creció {_C['gp24']:.1f}% y "
         f"el ingreso {_C['gi24']:.1f}%. La paradoja se disuelve: la mejora se manifestó como PODER "
         "ADQUISITIVO, no como más producción en el año. No todos los años van así: en 2008, "
         "con el índice cayendo 13%, el PBI creció 9.1% y el ingreso, 4.6%."),
        autores=("Datos: BCRP (PN38923BM términos de intercambio, PM04901AA PBI, PM04904AA efecto "
         "términos de intercambio); el ingreso con el ajuste por términos de intercambio: De "
         "Gregorio (2007)."),
        supuestos=[
            "Ingreso real ≈ PBI + efecto términos de intercambio: se omite el pago neto a factores del "
            "exterior que la obra resta (f) y las transferencias.",
            "Los términos de intercambio (PN38923BM) son el precio agregado de exportaciones sobre "
            "importaciones (índice 2007=100): tratado como dato oficial.",
            "Correlaciones descriptivas, no causales (regla del pipeline): cuantifican co-movimiento y "
            "contabilidad, no un experimento.",
        ],
        ecuaciones=[
            Ecuacion("ingreso = PBI + ti",
                     "ingreso y producto",
                     "lo que el país puede comprar es lo que produce más lo que gana por vender más caro.",
                     fuente=Fuente(182, "36", 57, "agregar al PNB real el ajuste de t",
                                   "inb = pib − f + ti"), numero="s. n.",
                     relacion="literal",
                     notacion="sin el pago a factores f; ti, el efecto de términos de intercambio que publica el "
                              "BCRP"),
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "el crecimiento del volumen y el del ingreso: con el cobre alto, el segundo supera al "
                     "primero.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → PBI y → ingreso"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "los términos de intercambio casi son el cobre; el PBI en volumen, en cambio, apenas "
                     "los acompaña.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → términos de intercambio; y → cobre, o crecimiento del PBI"),
        ],
        intuicion=("La diferencia es entre PRODUCIR y GANAR. El PBI cuenta lo que el país PRODUCE en "
         "volumen; los términos de intercambio cambian lo que ese volumen VALE en el mundo. "
         "Cuando suben los precios de exportación, el Perú no extrae de golpe más toneladas "
         "(eso toma años de inversión, m26), pero cada tonelada compra más: el ingreso sube "
         "aunque el PBI no. Por eso el efecto términos de intercambio del BCRP es la pieza que"
         " falta: de 2005 a 2013 agregó 1.5 puntos de ingreso por año, y en 2024, 4. Y lo que "
         "da, lo quita: en 2008 restó 4.5 puntos. m103 midió el cobre contra el crecimiento; "
         "m104, contra el tipo de cambio; m105 cierra mostrando dónde se ve mejor: en el "
         f"INGRESO (la variación de los términos de intercambio se correlaciona {_mas(_C['ing'])} con la "
         f"del ingreso y {_mas(_C['pbi'])} con la del PBI). Parte de esa diferencia es contable, porque el "
         "ingreso incluye el efecto."),
        equilibrio=("No hay equilibrio que resolver: es la descomposición contable del ingreso real. Los "
         f"términos de intercambio (corr {_C['cobre']:.2f} con el cobre) mueven poco el PBI (corr {_mas(_C['pbi'])}) y "
         f"mucho el ingreso ({_mas(_C['gi_sc'] - _C['gp_sc'], 1)} pp por año en 2005-2013; {_C['gi24']:.1f}% contra {_C['gp24']:.1f}% en 2024)."),
        limitaciones=[
            "Ingreso ≈ PBI + efecto términos de intercambio omite renta de factores y transferencias: "
            "no es el ingreso nacional disponible completo.",
            "El efecto se mide respecto al año base 2007: su nivel (positivo o negativo) es relativo a "
            "esa base; lo informativo es su evolución.",
            f"La correlación con el PBI depende de dos años: sin 2020 y 2021 pasa de {_mas(_C['pbi'])} a {_mas(_C['sin'])}.",
        ],
        evolucion=("Cierra el bloque del canal externo (m103-m105): el cobre y el crecimiento, el cobre "
         "y el tipo de cambio, los términos de intercambio y el ingreso. Prepara los shocks "
         "externos (m110 shock externo, m111 FED → capitales) y conecta con la política fiscal"
         " (m106-m108): una ganancia de términos de intercambio es transitoria, y m66 "
         "distingue el resultado fiscal que depende de ella."),
        fuentes=[Fuente(182, "36", 57, "agregar al PNB real el ajuste de términos de intercambio",
                        "ingreso real = producto real + efecto términos de intercambio")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "36", 57, "agregar al PNB real el ajuste de t",
                                       "inb = pib − f + ti"),
                                "inb = pnb + ti",
                                ejes="año en abscisas; crecimiento % en ordenadas",
                                como="El crecimiento del PBI y el del ingreso con el ajuste por términos de "
                                     "intercambio, con las series del BCRP; la obra lo da en un cuadro (2.7) y el "
                                     "BCRP grafica solo los términos de intercambio.",
                                busqueda=[182, 10258, 10175, 1145])],
    ),
    escenarios=[
        Escenario("superciclo_2011", "el pico del superciclo (2011)",
                  {"anio_foco": 2011.0},
                  "2011: el ingreso creció 8.0% y el PBI 6.3%; la mejora de términos de intercambio "
                   "(+5.8%) añadió 1.6 puntos de poder de compra.",
                  cadena=[
                      "superciclo (2011)",
                      "términos de intercambio altos y subiendo (índice 110)",
                      "efecto positivo sobre el ingreso",
                      "el ingreso crece más que el PBI (8.0% contra 6.3%)",
                  ],
                  fuente=Fuente(1145, "3", 8, "descendió un 34% entre el pico",
                                "el pico de agosto de 2011")),
        Escenario("covid_2020", "el shock COVID (2020)",
                  {"anio_foco": 2020.0},
                  "2020: el PBI cayó 10.9%, un choque de VOLUMEN, pero los términos de intercambio "
                   "subieron 11.1%, así que el ingreso cayó menos (−8.4%): el precio amortiguó parte del"
                   " golpe.",
                  cadena=[
                      "2020: choque de volumen",
                      "el PBI cae fuerte (−10.9%)",
                      "los términos de intercambio suben (+11.1%)",
                      "el efecto sobre el ingreso amortigua",
                      "el ingreso cae menos que el PBI (−8.4%)",
                  ],
                  fuente=Fuente(10258, "68", 70, "2.2 Términos de intercambio",
                                "el Gráfico 33: 11,2 % en 2020")),
    ],
    verificaciones=[
        Verificacion("los términos de intercambio van con el cobre (m103)", _v_cobre_mueve_ti),
        Verificacion("la TdI mueve poco el PBI-volumen (corr ~0)", _v_ti_debil_sobre_volumen),
        Verificacion("en el superciclo el ingreso creció más que el PBI", _v_ingreso_mayor_superciclo),
        Verificacion("2024: TdI récord = ingreso, no volumen", _v_2024_precio_no_volumen),
    ],
    notas=(f"Los términos de intercambio son una historia de INGRESO, no de volumen: corr {_mas(_C['pbi'])} "
     f"con el PBI; {_C['gi24']:.1f}% contra {_C['gp24']:.1f}% en 2024."),
)
