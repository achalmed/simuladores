"""simuladores/macro/modelos/nivel_12/m97_crecimiento_peru.py — crecimiento del Perú, con datos del BCRP (nivel 12).

PRIMER modelo del currículo con DATOS REALES. La serie del PBI (variación %
interanual, BCRP PN01728AM) 2004-2024 se lee por tramos: 2004-2013 (6.4 % en
promedio, con 1.1 % en 2009), 2014-2019 (3.1 %), el desplome de 2020 (−10.9 %,
el peor año de la serie) y lo que vino después (16.1 % en 2021, −0.3 % en
2023, 3.5 % en 2024). El laboratorio LEE el dato, calcula el promedio y la
desviación típica e identifica los episodios.

Procedencia: dato BCRP PN01728AM (PBI, var% interanual), muestra 2004-2024,
descargada por connectors/bcrp el 2026-08-19. Las lecturas (episodios,
promedios) son descriptivas; NO son pronósticos ni atribución causal.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _serie_pbi():
    return _datos_bcrp.serie("pbi_var", anual=True)      # (años, var% interanual)


def _curvas(p):
    anos, g = _serie_pbi()
    prom = float(g.mean())
    # marcar el umbral de crecimiento "potencial" elegido por el usuario
    return {"lineas": {"crecimiento del PBI (BCRP, %)": (anos, g, config.AZUL2),
                       f"promedio {anos[0]:.0f}-{anos[-1]:.0f} ({prom:.1f}%)":
                           (anos, np.full(len(anos), prom), config.DORADO),
                       f"potencial supuesto ({p['g_pot']:.1f}%)":
                           (anos, np.full(len(anos), p["g_pot"]), config.GRIS)},
            "puntos": [(2020.0, float(g[anos == 2020][0]), "COVID −10.9%"),
                       (2008.0, float(g[anos == 2008][0]), "boom +9.2%")],
            "anotacion": (f"PBI Perú (BCRP PN01728AM), {len(anos)} años\n"
                          f"crecimiento promedio {prom:.1f}%, "
                          f"volatilidad {float(g.std()):.1f} pp\n"
                          "superciclo → desaceleración → COVID → recuperación")}


def _resultados(p):
    anos, g = _serie_pbi()
    boom = g[(anos >= 2004) & (anos <= 2013)].mean()
    post = g[(anos >= 2014) & (anos <= 2019)].mean()
    return {"crecimiento promedio 2004-2024 (%)": float(g.mean()),
            "volatilidad (desv. est., pp)": float(g.std()),
            "peor año (COVID 2020, %)": float(g.min()),
            "mejor año (%)": float(g.max()),
            "promedio superciclo 2004-2013 (%)": float(boom),
            "promedio post-boom 2014-2019 (%)": float(post),
            "años bajo el potencial supuesto": float(np.sum(g < p["g_pot"]))}


def _ecuaciones_calibradas(p):
    anos, g = _serie_pbi()
    return [f"$\\bar{{g}}_{{2004\\text{{-}}24}} = {float(g.mean()):.1f}\\%$ "
            f"(BCRP PN01728AM)",
            f"2004-13: $\\bar g = {float(g[(anos <= 2013)].mean()):.1f}\\%$; "
            f"2014-19: $\\bar g = {float(g[(anos >= 2014) & (anos <= 2019)].mean()):.1f}\\%$",
            f"$\\sigma_g = {float(g.std()):.1f}$ pp"]


_P0 = {"g_pot": 4.0}


def _v_promedio_real():
    anos, g = _serie_pbi()
    prom = float(g.mean())
    return 3.0 < prom < 6.0, \
        (f"el crecimiento promedio real del Perú 2004-2024 es {prom:.1f}% (BCRP): "
         "6.4% en 2004-2013 y 3.1% en 2014-2019")


def _v_covid_peor():
    anos, g = _serie_pbi()
    return float(g.min()) == float(g[anos == 2020][0]) and float(g.min()) < -8, \
        (f"2020 (COVID) fue el PEOR año de la serie ({float(g.min()):.1f}%): el desplome "
         "más profundo de la serie, el año del COVID (m81)")


def _v_superciclo_mayor():
    anos, g = _serie_pbi()
    boom = g[(anos >= 2004) & (anos <= 2013)].mean()
    post = g[(anos >= 2014) & (anos <= 2019)].mean()
    return boom > post, \
        (f"en 2004-2013 el PBI creció {boom:.1f}%, más que "
         f"en 2014-2019 ({post:.1f}%): coincide con la caída de los precios de los metales (m89, Dancourt 2016)")


def _v_volatil():
    anos, g = _serie_pbi()
    return float(g.std()) > 2.5, \
        (f"la volatilidad del crecimiento peruano ({float(g.std()):.1f} pp) es alta: "
         "las caídas siguen a los precios de exportación (m17, m89), y 2020-2021 pesa mucho")


MODELO = Modelo(
    id="m97", nivel=12,
    nombre="Crecimiento del Perú (datos BCRP)",
    xlabel="Año", ylabel="Crecimiento del PBI (%)",
    parametros=[
        Parametro("g_pot", _P0["g_pot"], 2, 6, 0.25, "Crecimiento potencial supuesto (%)",
                  grupo="referencia", definicion="umbral de referencia; el potencial real se estima en m98",
                  unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo ha crecido el Perú en el siglo XXI — y qué revela la serie del BCRP sobre su modelo económico?",
        variables=[("g_t", "crecimiento del PBI, var% interanual (BCRP PN01728AM)"),
                   ("superciclo vs post-boom", "los dos regímenes de la serie"),
                   ("2020", "el desplome COVID, el peor de la muestra")],
        derivacion=[
            "g_t = 100\\,\\frac{PBI_t - PBI_{t-12}}{PBI_{t-12}}",
            "\\bar g = \\frac{\\sum g_t}{n}, \\quad \\sigma_g = \\sqrt{\\frac{\\sum (g_t-\\bar g)^2}{n}}",
            "\\bar g_{2004-13} = \\frac{1}{10}\\sum_{t=2004}^{2013} g_t, \\quad \\bar g_{2014-19} = "
            "\\frac{1}{6}\\sum_{t=2014}^{2019} g_t",
        ],
        contexto=("Este es el primer modelo del currículo que se calibra con DATOS REALES, descargados "
         "del BCRP por el conector de datafw. La serie del PBI peruano (variación porcentual "
         "interanual, código PN01728AM) entre 2004 y 2024 cuenta cuatro capítulos. El "
         "SUPERCICLO de los precios de exportación (2004-2013): el PBI creció 6.4% anual en "
         "promedio, entre 5.0% y 9.2% todos los años salvo 2009 (1.1%). La DESACELERACIÓN "
         "(2014-2019): el promedio bajó a 3.1%, con años entre 2.3% y 4.0%; Dancourt (2016)"
         " asocia su inicio al desplome de los precios de los metales (m89). El DESPLOME de 2020: "
         "−10.9%, el peor año de la serie, el del COVID (m81). Y la RECUPERACIÓN: 16.1% en "
         "2021, el rebote, y luego 2.9%, −0.3% y 3.5%. El laboratorio lee el dato, calcula el "
         "crecimiento promedio (4.5%) y la desviación típica (4.9 pp), e identifica los "
         "episodios. La lección que los modelos siguientes desarrollan: el crecimiento peruano"
         " es volátil y sus caídas siguen a los precios internacionales de sus exportaciones "
         "(Dancourt, 2016)."),
        autores=("Dato: BCRP (BCRPData, serie PN01728AM); la lectura por episodios "
                 "y la conexión con la teoría es del laboratorio — conocimiento "
                 "general aplicado a la evidencia peruana."),
        supuestos=[
            "La serie es el agregado oficial del BCRP (var% interanual del PBI): se toma como dato, sin re-estimar.",
            "Las lecturas (episodios, promedios, volatilidad) son DESCRIPTIVAS: no son pronósticos ni atribución causal (la causalidad exige más que correlación — regla del pipeline).",
            "El 'potencial supuesto' es un umbral de referencia elegido por el usuario; el potencial ESTIMADO (con filtro) es m98.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "la variación interanual del PBI: el BCRP la publica y el laboratorio la lee, no la "
                     "construye.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → PBI; de 12 meses, promedio anual"),
            Ecuacion("\\bar x = \\frac{\\sum x_i}{n}",
                     "la media",
                     "el crecimiento de un período: el promedio de sus años; así se comparan el superciclo "
                     "y lo que vino después.",
                     fuente=Fuente(715, "50", 74, "Si el conjunto de datos procede de una muestra, entonces la media muestral",
                                   "x̄ = Σxi/n"), numero="(3.2)",
                     relacion="literal",
                     notacion="x → g_t; por subperíodos"),
            Ecuacion("\\sigma = \\sqrt{\\frac{\\sum (x_i-\\mu)^2}{N}}",
                     "la desviación típica",
                     "cuánto se aparta cada año del promedio: aquí la agrandan la caída de 2020 "
                     "y el rebote de 2021.",
                     fuente=Fuente(715, "58", 82, "Con respecto a la desviación típica, la desviación típica poblacional",
                                   "σ = √(Σ(xi − μ)²/N)"), numero="(3.7)",
                     relacion="literal",
                     notacion="x → g_t"),
        ],
        intuicion=("Después de 96 modelos teóricos, la serie del PBI peruano se puede leer con ellos: el"
         " auge de 2004-2013 con m88 (precios de exportación en alza) y m26 (acumulación); la "
         "desaceleración de 2014-2019 con m89 (caída del cobre); el desplome de 2020 con m81 "
         "(COVID) y el 16.1% de 2021 como rebote desde una base muy baja. Son lecturas, no "
         "pruebas: la serie sola no dice qué causó cada tramo. Dos cifras resumen el conjunto:"
         " el promedio (4.5%) y la desviación típica (4.9 pp), que es mayor que el propio "
         "promedio por el par 2020-2021."),
        equilibrio=("No hay equilibrio que resolver: es una serie observada que el "
                    "laboratorio describe (promedio, volatilidad, episodios) y "
                    "conecta con la teoría. El 'equilibrio' relevante es el "
                    "crecimiento potencial, que m98 estima separando tendencia de "
                    "ciclo."),
        limitaciones=[
            "Muestra corta (2004-2024, anual): suficiente para los episodios recientes, no para tendencias seculares (el crecimiento de largo plazo exige series más largas).",
            "Descriptivo, no causal: identificar QUÉ causó cada episodio (cobre, política, shocks) exige los modelos siguientes y cuidado econométrico (regla del pipeline: nunca causalidad automática).",
            "Var% interanual mezcla nivel y ciclo: separar el potencial (tendencia) del ciclo es m98; atribuir a factores es m103-m105.",
        ],
        evolucion=("Abre el laboratorio del Perú aterrizando la teoría en el dato. "
                   "m98 estima el potencial y la brecha (m16 con datos); m99 hace "
                   "lo mismo con la inflación; m100 estima la regla del BCRP (m38 "
                   "con datos); m103-m105 cuantifican el canal del cobre (m89 con "
                   "datos). Es el puente entre los 96 modelos teóricos y la "
                   "economía peruana real."),
        fuentes=[Fuente(1145, "1", 6, "están asociadas todas a desplomes más o menos súbitos de los precios internacionales de las",
                        "que las recesiones peruanas siguen a los precios de exportación"),
                 Fuente(1145, "2", 7, "La enorme desaceleración experimentada por el crecimiento del PBI no primario desde",
                        "la desaceleración posterior al auge")],
        graficos=[FuenteGrafica("reproduce", Fuente(10258, "17", 19, "PBI Y DEMANDA INTERNA",
                                       "variación del PBI por año"),
                                "Gráfico 3",
                                ejes="año en abscisas; variación % del PBI en ordenadas",
                                como="La serie de variaciones del PBI (en línea y desde 2004, no en barras y desde "
                                     "2016); se añaden el promedio y el potencial supuesto. Sin la demanda interna.")],
    ),
    escenarios=[
        Escenario("potencial_alto", "referencia de potencial en 5% (optimista)",
                  {"g_pot": 5.0},
                  "con una vara de 5%, 12 de los 21 años quedan por debajo, y de 2014 en adelante solo "
                   "2021 la supera: la desaceleración no fue una racha de uno o dos años malos.",
                  cadena=["potencial de referencia alto (5%)", "12 de 21 años bajo el umbral",
                          "desde 2014, solo 2021 lo supera (m89)",
                          "el reto: recuperar el crecimiento alto sin el boom del cobre"],
                  fuente=Fuente(10175, "70", 70, "consistentes con el PBI potencial anual de 3,3 por ciento en el horizonte",
                                "contraste: el banco central estima 3,3 %")),
        Escenario("potencial_realista", "referencia en 3.5% (post-boom)",
                  {"g_pot": 3.5},
                  "con una vara de 3.5% los años por debajo bajan de 11 a 9, pero 8 de ellos están "
                   "entre 2014 y 2024: ni con una vara modesta el crecimiento reciente la alcanza casi "
                   "nunca.",
                  cadena=[
                      "potencial de referencia de 3.5%",
                      "9 de 21 años por debajo",
                      "8 de esos 9 son de 2014 en adelante",
                      "¿basta ese ritmo para converger con los ricos? (m30)",
                  ],
                  fuente=Fuente(10175, "70", 70, "consistentes con el PBI potencial anual de 3,3 por ciento en el horizonte",
                                "cerca del potencial que estima el banco central")),
    ],
    verificaciones=[
        Verificacion("crecimiento promedio real 3-6% (BCRP)", _v_promedio_real),
        Verificacion("2020 (COVID) fue el peor año", _v_covid_peor),
        Verificacion("el superciclo creció más que el post-boom", _v_superciclo_mayor),
        Verificacion("crecimiento volátil (desviación típica mayor que 2.5 pp)", _v_volatil),
    ],
    notas="Primer modelo con DATOS REALES (BCRP): cada rasgo de la curva tiene un modelo teórico que lo explica.",
)
