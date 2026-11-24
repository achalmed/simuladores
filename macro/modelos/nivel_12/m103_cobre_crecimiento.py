"""simuladores/macro/modelos/nivel_12/m103_cobre_crecimiento.py — el precio del cobre y el crecimiento (nivel 12).

El canal de TÉRMINOS DE INTERCAMBIO (m88/m89) con datos peruanos: el precio del
cobre (BCRP PN01652XM, ¢US$/lb) contra el crecimiento del PBI. La variación del
precio se correlaciona con el crecimiento (+0.45) más que su nivel (+0.23).
Después de 2013 el cobre estuvo más ALTO en promedio (321¢ contra 291¢) y el
crecimiento fue menor (2.7 % contra 6.4 %): lo que cambió es cuánto subía, 14.9 %
anual en 2005-2013 y 3.5 % en 2014-2024. Y R² = 0.20: ocho décimas de la
variación del crecimiento no acompañan al cobre.

Procedencia: datos BCRP PN01652XM (cobre LME) y PN01728AM (PBI var%), muestra
2004-2024. La correlación es descriptiva; NO es una estimación causal (regla
del pipeline: nunca causalidad automática). El canal: m89 y Dancourt (2016).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, cobre, pbi = _datos_bcrp.alinear("cobre", "pbi_var")
    dcobre = np.diff(cobre) / cobre[:-1] * 100     # var% del precio del cobre
    return anos, cobre, pbi, dcobre


def _corr(p):
    """Correlación cobre→crecimiento según el rezago elegido."""
    anos, cobre, pbi, dcobre = _series()
    g = pbi[1:]                                     # crecimiento contemporáneo al Δcobre
    k = int(p["rezago"])
    if k == 0:
        return _datos_bcrp.correlacion(dcobre, g)
    return _datos_bcrp.correlacion(dcobre[:-k], g[k:])


def _curvas(p):
    anos, cobre, pbi, dcobre = _series()
    ax = anos[1:]
    corr = _corr(p)
    r2 = _datos_bcrp.correlacion(dcobre, pbi[1:]) ** 2
    return {"lineas": {f"precio del cobre desplazado {int(p['rezago'])} año(s) (BCRP, var. %)": (ax + int(p["rezago"]), dcobre, config.DORADO),
                       "crecimiento del PBI (BCRP, %)": (ax, pbi[1:], config.AZUL2)},
            "puntos": [(2009.0 + int(p["rezago"]), float(dcobre[ax == 2009][0]), "2009: crisis global"),
                       (2021.0 + int(p["rezago"]), float(dcobre[ax == 2021][0]), "2021: rebote")],
            "anotacion": (f"cobre (PN01652XM) vs PBI (PN01728AM), 2005-2024\n"
                          f"corr(Δcobre, crecimiento) = {corr:+.2f} "
                          f"(rezago {int(p['rezago'])} año)\n"
                          f"$R^2 = {r2:.2f}$: el cobre acompaña al {r2*100:.0f}% de la varianza")}


def _resultados(p):
    anos, cobre, pbi, dcobre = _series()
    corr_cambio = _datos_bcrp.correlacion(dcobre, pbi[1:])
    corr_nivel = _datos_bcrp.correlacion(cobre, pbi)
    sc = (anos >= 2004) & (anos <= 2013)
    pb = anos >= 2014
    return {"corr(Δcobre, crecimiento)": float(corr_cambio),
            "corr al rezago elegido": float(_corr(p)),
            "corr(nivel del cobre, crecimiento)": float(corr_nivel),
            "R² del cobre sobre el crecimiento": float(corr_cambio ** 2),
            "cobre medio superciclo 2004-13 (¢/lb)": float(cobre[sc].mean()),
            "cobre medio post-2014 (¢/lb)": float(cobre[pb].mean()),
            "PBI medio superciclo 2004-13 (%)": float(pbi[sc].mean()),
            "PBI medio post-2014 (%)": float(pbi[pb].mean())}


def _ecuaciones_calibradas(p):
    anos, cobre, pbi, dcobre = _series()
    cc = _datos_bcrp.correlacion(dcobre, pbi[1:])
    cn = _datos_bcrp.correlacion(cobre, pbi)
    return [f"corr$(\\Delta cobre, g) = {cc:+.2f}$ > corr$(\\text{{nivel}}, g) = {cn:+.2f}$",
            f"$R^2 = r^2 = {cc:.2f}^2 = {cc ** 2:.2f}$"]


_P0 = {"rezago": 0.0}


def _v_correlacion_positiva():
    corr = _corr({"rezago": 0})
    return corr > 0.3, \
        (f"el cambio del precio del cobre y el crecimiento se mueven juntos (corr {corr:+.2f}): "
         "coherente con el canal de términos de intercambio (m89)")


def _v_cambio_mas_que_nivel():
    anos, cobre, pbi, dcobre = _series()
    cc = _datos_bcrp.correlacion(dcobre, pbi[1:])
    cn = _datos_bcrp.correlacion(cobre, pbi)
    return cc > cn, \
        (f"el CAMBIO del precio, más que el nivel: corr(Δcobre,g)={cc:+.2f} > corr(nivel,g)={cn:+.2f} — "
         "de 2014 a 2024 el cobre estuvo más ALTO y el crecimiento fue menor (m89)")


def _v_r2_parcial():
    anos, cobre, pbi, dcobre = _series()
    r2 = _datos_bcrp.correlacion(dcobre, pbi[1:]) ** 2
    return 0.1 < r2 < 0.35, \
        (f"el cobre acompaña al {r2*100:.0f}% de la varianza del crecimiento ($R^2={r2:.2f}$): "
         "el resto no lo explica esta sola variable")


def _v_superciclo_mayor():
    anos, cobre, pbi, dcobre = _series()
    sc = float(pbi[(anos >= 2004) & (anos <= 2013)].mean())
    pb = float(pbi[anos >= 2014].mean())
    c = _cifras()
    return sc > pb and c["sube_sc"] > c["sube_pb"] and cobre[anos >= 2014].mean() > cobre[anos <= 2013].mean(), \
        (f"en 2004-2013 (cobre subiendo {c['sube_sc']:.1f}% anual) el PBI creció {sc:.1f}%; en 2014-2024 (cobre más alto, "
         f"subiendo {c['sube_pb']:.1f}% anual), {pb:.1f}%")


def _cifras():
    """Las cifras del texto, del dato."""
    anos, cobre, pbi, dcobre = _series()
    ax = anos[1:]
    sin = (ax != 2020) & (ax != 2021)
    cc = _datos_bcrp.correlacion(dcobre, pbi[1:])
    return {"cc": cc, "r2": cc ** 2, "cn": _datos_bcrp.correlacion(cobre, pbi), "c1": _corr({"rezago": 1}),
            "sin": _datos_bcrp.correlacion(dcobre[sin], pbi[1:][sin]),
            "sube_sc": float(dcobre[ax <= 2013].mean()), "sube_pb": float(dcobre[ax >= 2014].mean())}


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _cifras()


MODELO = Modelo(
    id="m103", nivel=12,
    nombre="Precio del cobre → crecimiento (BCRP)",
    xlabel="Año", ylabel="Variación anual (%)",
    parametros=[
        Parametro("rezago", _P0["rezago"], 0, 2, 1, "Rezago cobre→crecimiento (años)",
                  grupo="análisis", definicion="cuántos años se retrasa el cobre frente al crecimiento al correlacionarlos",
                  unidad="años"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto del crecimiento peruano explica el precio del cobre — y es el nivel del precio o su cambio lo que importa?",
        variables=[("cobre_t", "precio del cobre, ¢US$/lb (BCRP PN01652XM)"),
                   ("Δcobre_t", "variación anual del precio — el flujo de términos de intercambio (m89)"),
                   ("g_t", "crecimiento del PBI (BCRP PN01728AM)")],
        derivacion=[
            "\\Delta\\%cobre_t = 100\\,\\frac{cobre_t-cobre_{t-1}}{cobre_{t-1}}",
            "r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}, "
            "\\quad x=\\Delta\\%cobre, \\; y=g",
            "R^2 = r^2",
        ],
        contexto=("El cobre es el precio de exportación que más se usa para leer el ciclo peruano. Este"
         " modelo mide, con datos del BCRP, el canal que la teoría construyó en m88 (auge de "
         "materias primas) y m89 (su reversión). Dancourt (2016) lo describe así: cuando caen "
         "los precios de los minerales se reduce la construcción de nuevas minas y, con ella, "
         "la inversión privada. En promedios anuales, la variación del precio del cobre y el "
         f"crecimiento del PBI se correlacionan {_mas(_C['cc'])}. La sutileza es que el CAMBIO del precio "
         f"acompaña al crecimiento más que su NIVEL ({_mas(_C['cn'])}). De 2014 a 2024 el cobre estuvo, en"
         " promedio, MÁS alto (321¢/lb) que de 2004 a 2013 (291¢/lb), y sin embargo el "
         "crecimiento fue mucho menor (2.7% contra 6.4%). Lo que cambió es el ritmo: de 2005 a"
         f" 2013 el precio subió {_C['sube_sc']:.1f}% anual en promedio (de 130¢ en 2004 a 400¢ en 2011, con "
         f"una caída de 26% en 2009), y de 2014 a 2024, {_C['sube_pb']:.1f}%, con bajas en 2014, 2015 y 2016 "
         "hasta 221¢. Un precio que sube aporta cada año una ganancia de ingreso (m89); un "
         f"precio alto que no sube ya no añade ganancias nuevas. Y el R² de {_C['r2']:.2f} pide humildad:"
         " el cobre acompaña a un quinto de la variación del crecimiento; el resto queda sin "
         "explicar por esta sola variable."),
        autores=("Datos: BCRP (PN01652XM cobre LME, PN01728AM PBI); el canal de los precios de los "
         "metales: Dancourt (2016) y m88/m89."),
        supuestos=[
            "La correlación es DESCRIPTIVA: cuantifica co-movimiento, no un efecto causal aislado (que "
            "exigiría controlar inversión, política externa, etc.).",
            "El precio del cobre se trata como EXÓGENO al Perú (precio mundial LME): el Perú es tomador"
            " de precio (m43), un supuesto, no un hecho probado aquí.",
            "Muestra anual 2004-2024: capta el superciclo y su reversión, no ciclos más largos.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "el cambio del precio, que es lo que mueve el ingreso; el nivel no dice si el país "
                     "gana o pierde este año.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → precio del cobre"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "el cobre y el crecimiento se mueven juntos, más en cambios que en niveles.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → Δ% cobre, y → g; en el otro caso, el nivel del precio"),
            Ecuacion("R^2 = r^2",
                     "importante, no destino",
                     "el cuadrado de la correlación es la parte de la variación del crecimiento que "
                     "acompaña al cobre: cerca de un quinto.",
                     fuente=Fuente(1208, "35", 59, "is equal to the square of the sample correlation coefficient between",
                                   "R² es el cuadrado de la correlación"), numero="s. n.",
                     relacion="algebra",
                     notacion="con una sola variable explicativa, la correlación entre y y ŷ es la de y y x en "
                              "valor absoluto",
                     pasos="la obra: R² es el cuadrado de la correlación entre y y ŷ; con una sola variable, ŷ = "
                           "b0 + b1·x y esa correlación es |corr(x, y)|"),
        ],
        intuicion=("Un país exportador de minerales gana ingreso cuando el precio SUBE; si el precio se "
         "queda alto, la ganancia ya está dentro y el año siguiente no añade nada. Por eso, "
         "frente a una serie de precios, preguntar '¿está alto?' suele servir menos que "
         "preguntar '¿está cambiando?'. La comparación de los dos períodos lo ilustra: más "
         "cobre en nivel y menos crecimiento. No hay que exagerarla: de 2011 a 2016 el cobre "
         "no se estancó, cayó de 400¢ a 221¢, y en 2021 subió 50.8% el mismo año en que el PBI"
         f" rebotaba del COVID. El R² de {_C['r2']:.2f} mantiene la humildad: el cobre pesa, pero cuatro "
         "quintos de la variación del crecimiento van por otro lado."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre dos series observadas."
         f" La variación del cobre correlaciona {_mas(_C['cc'])} con el crecimiento (más que el nivel, "
         f"{_mas(_C['cn'])}) y R² = {_C['r2']:.2f}."),
        limitaciones=[
            "Correlación, no causalidad aislada: el cobre se mueve con el ciclo global, la inversión y "
            "la confianza; separar su efecto propio exige controles (regla del pipeline).",
            "Precio exógeno supuesto: el Perú es tomador de precio en el cobre (m43); en rigor el "
            "precio no es del todo exógeno.",
            f"Veinte pares de datos, y algunos pesan mucho: sin 2020 y 2021 la correlación es {_mas(_C['sin'])}.",
        ],
        evolucion=("Cuantifica el canal del cobre (m89) que m97 identificó descriptivamente. m104 lleva "
         "el mismo precio al TIPO DE CAMBIO, donde la correlación es más débil; m105 pasa del "
         "cobre a los TÉRMINOS DE INTERCAMBIO y del PBI al ingreso. Juntos forman el bloque "
         "del canal externo, que m110 (shock externo) y m111 (FED) llevan al extremo."),
        fuentes=[Fuente(1145, "4", 9, "La causa principal del enfriamiento de la economía urbana es el desplome de los precios",
                        "el canal de los precios de los metales"),
                 Fuente(1145, "4", 9, "Cuando caen los precios de los minerales, se reduce la exploración y construcción de nuevas",
                        "que es el cambio del precio el que mueve la inversión")],
        graficos=[FuenteGrafica("deriva", Fuente(1145, "4", 9, "La causa principal del enfriamiento de la economía urbana es el desplome de los precios",
                                       "la relación entre precio y actividad"),
                                "variación 12 meses",
                                ejes="año en abscisas; variación % en ordenadas",
                                como="Variación anual de las dos series del BCRP; el Gráfico 3 de la obra (misma "
                                     "hoja) cruza los precios de exportación con la inversión privada, no con el "
                                     "PBI.",
                                busqueda=[1145, 10175, 10258, 11066])],
    ),
    escenarios=[
        Escenario("rezagado", "el cobre con un año de retraso (rezago 1)",
                  {"rezago": 1.0},
                  f"con un año de rezago la correlación baja de {_mas(_C['cc'])} a {_mas(_C['c1'])}: en esta muestra el cobre "
                   "acompaña al crecimiento sobre todo en el mismo año.",
                  cadena=[
                      "mirar el cobre del año pasado",
                      f"correlación menor: {_mas(_C['c1'])}",
                      "la relación es sobre todo del mismo año",
                      "los términos de intercambio anteceden o coexisten con el auge",
                  ],
                  fuente=Fuente(10175, "77", 77, "anteceden (en el 2004 y el 2009) y coexisten",
                                "los términos de intercambio anteceden o coexisten")),
    ],
    verificaciones=[
        Verificacion("cobre y crecimiento se mueven juntos (m89)", _v_correlacion_positiva),
        Verificacion("el CAMBIO del precio, más que el nivel", _v_cambio_mas_que_nivel),
        Verificacion("el cobre acompaña a cerca de 20% de la varianza", _v_r2_parcial),
        Verificacion("2004-2013 (precio subiendo) creció más", _v_superciclo_mayor),
    ],
    notas=(f"corr(Δcobre, g) = {_mas(_C['cc'])} contra {_mas(_C['cn'])} del nivel; R² = {_C['r2']:.2f}. Importa más el CAMBIO que"
     " el nivel (m89; m112)."),
)
