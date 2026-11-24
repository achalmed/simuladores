"""simuladores/macro/modelos/nivel_12/m109_exportaciones_crecimiento.py — exportaciones y crecimiento (nivel 12).

El motor externo del crecimiento peruano y un contraste metodológico con m106. Las exportaciones reales casi se
duplicaron entre 2004 y 2024 (×1.9) y su variación acompaña al crecimiento del PBI: correlación +0.74, R² = 0.55. En
los cinco años en que cayeron (2006, 2009, 2013, 2014 y 2020) el crecimiento promedió +1.2%, contra +5.5% el resto.
Buena parte de esa correlación viene de 2020 y 2021: sin esos dos años es +0.23. La lección, junto a m106: las
exportaciones dependen sobre todo de la demanda y los precios de fuera (Dancourt, 2016), y la inversión pública es una
política que reacciona al ciclo; por eso la primera correlación informa más que la segunda, y ninguna es el efecto.

Procedencia: datos BCRP PM04933AA (exportaciones reales, millones S/2007) y PN01728AM (PBI var%), muestra 2004-2024; la
lectura del canal externo, Dancourt (2016). Correlación descriptiva, no causal.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, x = _datos_bcrp.serie("exportaciones", anual=True)
    _, g = _datos_bcrp.serie("pbi_var", anual=True)
    gx = np.diff(x) / x[:-1] * 100                   # var% de las exportaciones reales
    ax = anos[1:]
    gg = np.array([g[list(anos).index(a)] for a in ax])
    return anos, x, g, ax, gx, gg


def _curvas(p):
    anos, x, g, ax, gx, gg = _series()
    corr = _datos_bcrp.correlacion(gx, gg)
    _, b, r2 = _datos_bcrp.ols(gx, gg)
    return {"lineas": {"variación de las exportaciones (BCRP, %)": (ax, gx, config.VERDE),
                       "crecimiento del PBI (BCRP, %)": (ax, gg, config.AZUL2)},
            "puntos": [(2020.0, float(gx[ax == 2020][0]), "2020: exportaciones −20% (COVID)"),
                       (2021.0, float(gx[ax == 2021][0]), "2021: rebote")],
            "anotacion": (f"exportaciones (PM04933AA) vs PBI (PN01728AM)\n"
                          f"corr $= {corr:+.2f}$, $R^2 = {r2:.2f}$ (motor externo, m43)\n"
                          f"1pp de exportaciones $\\to$ {b:.2f}pp de PBI")}


def _resultados(p):
    anos, x, g, ax, gx, gg = _series()
    neg = gx < p["umbral"]
    _, b, r2 = _datos_bcrp.ols(gx, gg)
    return {"corr(export var%, crecimiento)": float(_datos_bcrp.correlacion(gx, gg)),
            "R² de las exportaciones sobre el crecimiento": float(r2),
            "pendiente (pp de PBI por pp de export)": float(b),
            "exportaciones reales 2004 → 2024 (factor)": float(x[-1] / x[0]),
            "export var% media (%/año)": float(gx.mean()),
            "crecimiento si export < umbral (%)": float(gg[neg].mean()),
            "crecimiento si export ≥ umbral (%)": float(gg[~neg].mean()),
            "años con export < umbral": float(neg.sum())}


def _ecuaciones_calibradas(p):
    anos, x, g, ax, gx, gg = _series()
    _, b, r2 = _datos_bcrp.ols(gx, gg)
    return [f"$\\Delta\\%X_{{2024}} = 100\\,({x[-1]:,.0f}-{x[-2]:,.0f})/{x[-2]:,.0f} = {gx[-1]:.1f}\\%$",
            f"$r = {_datos_bcrp.correlacion(gx, gg):+.2f}$, $b_1 = {b:.2f}$ pp de PBI por pp de exportaciones",
            f"$R^2 = 1 - SCE/STC = {r2:.2f}$"]


_P0 = {"umbral": 0.0}


def _v_correlacion_fuerte():
    anos, x, g, ax, gx, gg = _series()
    corr = _datos_bcrp.correlacion(gx, gg)
    _, _, r2 = _datos_bcrp.ols(gx, gg)
    return corr > 0.6 and abs(r2 - corr ** 2) < 1e-12 and r2 > 0.5, \
        (f"las exportaciones correlacionan FUERTE con el crecimiento (corr {corr:+.2f}, R²={r2:.2f}): "
         "acompañan a más de la mitad de su varianza")


def _v_exportaciones_crecieron():
    anos, x, g, ax, gx, gg = _series()
    return x[-1] / x[0] > 1.6, \
        (f"las exportaciones reales casi se duplicaron (×{x[-1]/x[0]:.2f}) entre 2004 y 2024: "
         f"en promedio, {gx.mean():.1f}% al año")


def _v_anos_caida():
    anos, x, g, ax, gx, gg = _series()
    neg = gx < 0
    return gg[neg].mean() < gg[~neg].mean() - 2, \
        (f"en los años en que las exportaciones cayeron el crecimiento promedió {gg[neg].mean():+.1f}% "
         f"vs {gg[~neg].mean():+.1f}% el resto: con menos exportaciones, menos crecimiento (m43, m86)")


def _v_exogeno_informa():
    """Contra el cociente de m106, y sin los dos años que sostienen la correlación."""
    anos, x, g, ax, gx, gg = _series()
    corr = _datos_bcrp.correlacion(gx, gg)
    _, inv, gi = _datos_bcrp.alinear("inv_publica", "pbi_var")
    cociente = _datos_bcrp.correlacion(inv, gi)
    sin = (ax != 2020) & (ax != 2021)
    corr_sin = _datos_bcrp.correlacion(gx[sin], gg[sin])
    return corr > cociente + 0.5 and 0 < corr_sin < corr / 2, \
        (f"las exportaciones correlacionan {corr:+.2f} con el crecimiento y la inversión pública en % del PBI {cociente:+.2f} "
         f"(m106); pero sin 2020 y 2021 la de las exportaciones baja a {corr_sin:+.2f}: dos años la sostienen")


MODELO = Modelo(
    id="m109", nivel=12,
    nombre="Exportaciones → crecimiento (BCRP)",
    xlabel="Año", ylabel="Variación anual (%)",
    parametros=[
        Parametro("umbral", _P0["umbral"], -5, 5, 1, "Umbral de variación a resaltar (%)",
                  grupo="análisis", definicion=("separa los años según la variación de las exportaciones: por debajo "
                         "y por encima de este valor"),
                  unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto del crecimiento peruano acompaña a las exportaciones — y por qué su "
                  "correlación informa más que la de la inversión pública (m106)?"),
        variables=[
                      ("X_t", "exportaciones reales, millones S/2007 (BCRP PM04933AA)"),
                      ("ΔX_t", "variación anual de las exportaciones, en %"),
                      ("g_t", "crecimiento del PBI (BCRP PN01728AM)"),
                  ],
        derivacion=[
                       "\\Delta\\%X_t = 100\\,\\frac{X_t-X_{t-1}}{X_{t-1}}",
                       ("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 "
                        "\\sum (y_i-\\bar y)^2}} = 0.74"),
                       "b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2} = 0.53",
                       "R^2 = 1 - SCE/STC = 0.55",
                   ],
        contexto=("Este modelo mide el motor externo del crecimiento peruano. Las "
                  "exportaciones reales casi se duplicaron entre 2004 y 2024 (un factor de "
                  "1.9) y su variación acompaña al crecimiento del PBI: correlación de +0.74, "
                  "R² de 0.55 y medio punto de PBI por cada punto de exportaciones. En los "
                  "cinco años en que cayeron (2006, 2009, 2013, 2014 y 2020) el crecimiento "
                  "promedió +1.2%; en los demás, +5.5%. Dancourt (2016) lo dice de la historia "
                  "peruana: las épocas de auge son también las de precios altos de las "
                  "materias primas que el país exporta, y las recesiones, las de precios "
                  "bajos. Hay que leer la cifra con cuidado: 2020 y 2021 pesan mucho (las "
                  "exportaciones cayeron 20% y subieron 13%), y sin esos dos años la "
                  "correlación baja a +0.23. El contraste con m106 es metodológico. La "
                  "inversión pública, en porcentaje del PBI, correlaciona −0.07 con el "
                  "crecimiento, y eso no prueba que no sirva: es una política que reacciona al "
                  "ciclo. Las exportaciones las mueven sobre todo la demanda y los precios de "
                  "fuera (m88, m89), que no dependen de cómo le vaya al Perú ese año. Por eso "
                  "la primera correlación informa más que la segunda. La pregunta útil no es "
                  "solo si dos series correlacionan, sino si la que empuja responde a lo que "
                  "se quiere explicar (m70)."),
        autores=("Datos: BCRP (PM04933AA exportaciones reales, PN01728AM PBI); el canal "
                 "externo: Dancourt (2016); la correlación y la regresión: Newbold y otros "
                 "(Calibre 715); la identificación: m70."),
        supuestos=[
                      ("Las exportaciones se tratan como largamente exógenas al ciclo peruano "
                       "(las mueven la demanda mundial y los precios, m88): supuesto de país "
                       "pequeño y abierto (m43), no exacto."),
                      ("Correlación descriptiva: +0.74 no es una estimación estructural (no "
                       "controla inversión, términos de intercambio, etc.) y descansa en 2020 "
                       "y 2021."),
                      ("Exportaciones reales (volumen, millones S/2007): separa el volumen "
                       "exportado del efecto precio (que es m105, términos de intercambio → "
                       "ingreso)."),
                  ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "cuánto crecen las exportaciones reales cada año.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → exportaciones a precios constantes"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "el crecimiento acompaña a las exportaciones mucho más que a la inversión pública.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → Δ% exportaciones; y → g"),
            Ecuacion("b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2}, \\quad b_0 = \\bar y - b_1\\bar x",
                     "la regresión por mínimos cuadrados",
                     "por cada punto de exportaciones, cuánto más crece el PBI.",
                     fuente=Fuente(715, "443", 467, "Utilizamos el cálculo diferencial para obtener los estimadores de los coeficientes que minimizan",
                                   "b1 = Σ(xi − x̄)(yi − ȳ)/Σ(xi − x̄)²"), numero="s. n.",
                     relacion="literal",
                     notacion="x → Δ% exportaciones; y → g"),
            Ecuacion("R^2 = 1 - \\frac{SCE}{STC}",
                     "el coeficiente de determinación",
                     "qué parte de la variación del crecimiento acompaña a las exportaciones: cerca de la "
                     "mitad.",
                     fuente=Fuente(715, "451", 475, "El coeficiente de determinación de una ecuación de regresión es",
                                   "R² = 1 − SCE/STC"), numero="(12.12)",
                     relacion="literal"),
        ],
        intuicion=("La imagen son dos líneas que suben y bajan casi juntas, y dos años que "
                   "mandan: en 2020 las exportaciones cayeron 20% y el PBI 11%; en 2021 "
                   "subieron 13% y 16%. Fuera de ellos el parecido es menor: en 2016 y 2017 "
                   "las exportaciones crecieron 9% y 7% y el PBI 4% y 2.5%; en 2013 las "
                   "exportaciones cayeron 1% y el PBI creció 5.8%. La lección con m106 es "
                   "preguntar por el impulsor: la inversión pública es política que reacciona "
                   "al ciclo; las exportaciones son, en buena parte, un empujón que viene de "
                   "fuera. Una correlación vale más cuando el impulsor no responde a lo que se "
                   "quiere explicar. Y la dependencia tiene su reverso: cuando los precios de "
                   "fuera caen, el crecimiento se enfría (Dancourt, 2016). Diversificar la "
                   "canasta exportadora (m112) reduce esa dependencia."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre "
                    "exportaciones y crecimiento (corr +0.74, R² 0.55, pendiente 0.53), que se "
                    "lee como canal externo porque las exportaciones responden poco al ciclo "
                    "interno, a diferencia de la inversión pública de m106."),
        limitaciones=[
                         ("Dos años mandan: sin 2020 la correlación es +0.44 y sin 2020 ni "
                          "2021, +0.23."),
                         ("Exogeneidad supuesta, no probada: parte del volumen exportado "
                          "responde a inversión pasada, que sí depende del ciclo."),
                         ("La pendiente 0.53 no controla otros factores (términos de "
                          "intercambio, inversión) que se mueven a la vez."),
                         ("Volumen, no valor: el efecto PRECIO de exportar (términos de "
                          "intercambio → ingreso) es m105."),
                     ],
        evolucion=("Cierra el arco del canal externo (m103-m105, m109) y, junto a m106, "
                   "entrega la lección de exógeno frente a endógeno (m70). Su dependencia del "
                   "motor externo alimenta m110 (shock externo) y su reverso, la necesidad de "
                   "diversificar (m112)."),
        fuentes=[Fuente(1145, "3", 8, "el valor de las exportaciones en dólares se redujo un",
                        "la caída de 2011-2015 y el enfriamiento"),
                 Fuente(1145, "11", 16, "caída de los precios de los metales o una salida de capitales constituyen un choque",
                        "el motor externo como choque de demanda")],
        graficos=[FuenteGrafica("deriva", Fuente(1145, "3", 8, "Este enfriamiento de la economía urbana ha estado asociado a una notable caída del",
                                       "exportaciones y actividad"),
                                "variación 12 meses",
                                ejes="año en abscisas; variación % en ordenadas",
                                como="Variación anual de las exportaciones y del PBI; el Gráfico 2 de la obra "
                                     "(misma hoja) da el nivel de las exportaciones y su precio.",
                                busqueda=[1145, 10258, 10175])],
    ),
    escenarios=[
        Escenario("motor_encendido", "los años con exportaciones en alza de 3% o más",
                  {"umbral": 3.0},
                  ("en los once años en que las exportaciones crecieron 3% o más, el PBI "
                   "creció 5.9% en promedio; en los otros nueve, 2.6%. Las épocas de auge son "
                   "también las de precios altos de lo que se exporta (Dancourt, 2016)."),
                  cadena=[
                            "demanda mundial y precios altos (m88)",
                            "las exportaciones crecen 3% o más",
                            "más producción e ingreso (m43)",
                            "el PBI crece 5.9% en promedio",
                        ],
                  fuente=Fuente(1145, "1", 6, "son también épocas de precios altos de las materias",
                                "las épocas de vacas gordas")),
        Escenario("motor_apagado", "los años con exportaciones en caída de más de 1% (2009, 2014, 2020)",
                  {"umbral": -1.0},
                  ("en 2009, 2014 y 2020 las exportaciones cayeron más de 1% y el PBI promedió "
                   "−2.4% (+1.1, +2.5 y −10.9); en el resto creció 5.7%. El 2020 pesa casi "
                   "todo: fue la pandemia."),
                  cadena=[
                            "las exportaciones caen más de 1% (2009, 2014, 2020)",
                            "menos producción e ingreso (m43)",
                            "el PBI promedia −2.4%",
                            "casi todo lo pone 2020",
                        ],
                  fuente=Fuente(1145, "1", 6, "son épocas de precios bajos de estas materias primas",
                                "las épocas de vacas flacas")),
    ],
    verificaciones=[
        Verificacion("exportaciones y crecimiento fuertemente ligados (m43)", _v_correlacion_fuerte),
        Verificacion("las exportaciones reales casi se duplicaron", _v_exportaciones_crecieron),
        Verificacion("con exportaciones en caída, menos crecimiento", _v_anos_caida),
        Verificacion("supera a la del cociente de m106, pero 2020-2021 la sostienen", _v_exogeno_informa),
    ],
    notas=("Exportaciones y crecimiento: corr +0.74, R²=0.55; sin 2020 y 2021, +0.23. "
           "Contraste con m106: las exportaciones dependen más de fuera (m88) que la inversión "
           "pública, que es política (m68)."),
)
