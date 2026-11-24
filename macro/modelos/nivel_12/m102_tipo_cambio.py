"""simuladores/macro/modelos/nivel_12/m102_tipo_cambio.py — tipo de cambio PEN/USD, con datos del BCRP (nivel 12).

El sol frente al dólar (BCRP PN01207PM), promedios anuales 2004-2024: de 3.41 a
3.75, con un mínimo de 2.64 (2012) y un máximo de 3.88 (2021). Es la FLOTACIÓN
ADMINISTRADA peruana: el tipo de cambio se mueve y el BCRP interviene contra la
corriente (Dancourt, 2016). El laboratorio calcula la depreciación acumulada
(+10 % en 20 años) y la desviación típica de las variaciones anuales (5.1 pp), y
las lee con la PPA relativa (m47) y el trilema (m50).

Procedencia: dato BCRP PN01207PM (tipo de cambio interbancario, S//US$),
muestra 2004-2024. Las lecturas (volatilidad, tendencia) son descriptivas.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _serie():
    return _datos_bcrp.serie("tipo_cambio", anual=True)  # (años, S//US$)


def _curvas(p):
    anos, e = _serie()
    # variación anual (%)
    dep = np.concatenate([[0], 100 * np.diff(e) / e[:-1]])
    return {"lineas": {"tipo de cambio S//US$ (BCRP)": (anos, e, config.AZUL2)},
            "puntos": [(2020.0, float(e[anos == 2020][0]), f"COVID: {float(e[anos == 2020][0]):.2f}"),
                       (float(anos[np.argmax(e)]), float(e.max()), f"máx {e.max():.2f}")],
            "anotacion": (f"tipo de cambio interbancario (BCRP PN01207PM)\n"
                          f"depreciación acumulada {100 * (e[-1] / e[0] - 1):+.0f}% en "
                          f"{int(anos[-1] - anos[0])} años\n"
                          f"volatilidad anual {float(dep[1:].std()):.1f} pp — flotación administrada (m50)")}


def _resultados(p):
    anos, e = _serie()
    dep = 100 * np.diff(e) / e[:-1]
    return {"tipo de cambio inicial (S//US$)": float(e[0]),
            "tipo de cambio final (S//US$)": float(e[-1]),
            "depreciación acumulada (%)": 100 * (e[-1] / e[0] - 1),
            "depreciación anual promedio (%)": float(dep.mean()),
            "volatilidad anual (pp)": float(dep.std()),
            "volatilidad del sol / referencia (%)": 100 * float(dep.std()) / p["ref_volatilidad"],
            "máxima depreciación anual (%)": float(dep.max())}


def _ecuaciones_calibradas(p):
    anos, e = _serie()
    return [f"$E: {float(e[0]):.2f} \\to {float(e[-1]):.2f}$ S//US$ "
            f"({100 * (e[-1] / e[0] - 1):+.0f}\\% en {int(anos[-1] - anos[0])} años)",
            f"$\\mu = {float((100 * np.diff(e) / e[:-1]).mean()):.1f}\\%$, "
            f"$\\sigma = {float((100 * np.diff(e) / e[:-1]).std()):.1f}$ pp (variaciones anuales)"]


_P0 = {"ref_volatilidad": 15.0}


def _v_depreciacion_moderada():
    anos, e = _serie()
    dep_anual = abs(100 * (e[-1] / e[0] - 1)) / (anos[-1] - anos[0])
    return dep_anual < 3, \
        (f"la depreciación promedio del sol es moderada ({dep_anual:.1f}%/año): la PPA "
         "relativa (m47) la leería como un diferencial de inflación de ese tamaño")


def _v_baja_volatilidad():
    anos, e = _serie()
    dep = 100 * np.diff(e) / e[:-1]
    return float(dep.std()) < _P0["ref_volatilidad"], \
        (f"la volatilidad del sol ({float(dep.std()):.1f} pp) está por debajo de la referencia de "
         "15 pp que fija el parámetro; el BCRP interviene para moderarla (m45, m50)")


def _v_ppp_tendencia():
    """(16.2) al revés: la inflación externa que haría exacta la PPA relativa es la peruana menos la depreciación media."""
    anos, e = _serie()
    _, ipc = _datos_bcrp.serie("ipc_12m", anual=True)
    dep = float((100 * np.diff(e) / e[:-1]).mean())
    externa = float(ipc[1:].mean()) - dep
    return 0 < dep < float(ipc.mean()) and 0 < externa < float(ipc.mean()), \
        (f"con inflación peruana de {float(ipc[1:].mean()):.1f}% y depreciación media de {dep:.1f}%, la PPA relativa sería exacta "
         f"con una inflación externa de {externa:.1f}%: positiva y menor que la peruana (m47)")


def _v_covid_deprecio():
    anos, e = _serie()
    # el sol se depreció en/tras el COVID (risk-off, m87)
    e19, e20 = float(e[anos == 2019][0]), float(e[anos == 2020][0])
    return e20 > e19, \
        ("el sol se depreció con el COVID (2020): en promedio anual, el dólar "
         f"subió de {e19:.2f} a {e20:.2f} soles")


MODELO = Modelo(
    id="m102", nivel=12,
    nombre="Tipo de cambio PEN/USD (datos BCRP)",
    xlabel="Año", ylabel="Tipo de cambio (S/ por US$)",
    parametros=[
        Parametro("ref_volatilidad", _P0["ref_volatilidad"], 5, 25, 2.5, "Volatilidad de referencia (%)",
                  grupo="comparación", definicion="vara de comparación que elige el lector; no es un dato de otros países",
                  unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se ha comportado el sol frente al dólar — y qué revela sobre el régimen cambiario del Perú?",
        variables=[
            ("E_t", "tipo de cambio S//US$ (BCRP PN01207PM)"),
            ("Δ%E_t", "depreciación anual; su desviación típica es la volatilidad"),
            ("π_PE − π_EEUU", "el diferencial de inflación de la PPA relativa (m47)"),
        ],
        derivacion=[
            "\\Delta\\%E_t = 100\\,\\frac{E_t-E_{t-1}}{E_{t-1}}",
            "\\sigma_E = \\sqrt{\\frac{\\sum (\\Delta\\%E_t-\\mu)^2}{n}}",
            "\\frac{E_t-E_{t-1}}{E_{t-1}} = \\pi_{PE}-\\pi_{EEUU} \\;\\Rightarrow\\; \\overline{\\Delta\\%E} = "
            "\\bar\\pi_{PE}-\\bar\\pi_{EEUU}",
        ],
        contexto=("La serie del tipo de cambio sol/dólar (BCRP PN01207PM) documenta el régimen "
         "cambiario peruano: la FLOTACIÓN ADMINISTRADA. El sol no está fijo: en promedios "
         "anuales pasó de 3.41 soles por dólar en 2004 a 2.64 en 2012, los años de precios de "
         "exportación altos, y de ahí a 3.88 en 2021 y 3.75 en 2024. Tampoco flota sin "
         "intervención: Dancourt (2016, p. 13) describe un banco central que rema contra la "
         "corriente, que vende dólares cuando el tipo de cambio sube y los compra cuando baja "
         "(m45). En el trilema (m50), es un país con movilidad de capitales y política "
         "monetaria propia (m40) que deja moverse el tipo de cambio. El laboratorio mide dos "
         "cosas. La tendencia: +10% en 20 años, 0.6% anual en promedio. La PPA relativa (m47) "
         "lee esa tendencia como un diferencial de inflación del mismo tamaño; la inflación "
         "peruana promedió 3.2% (m99) y la de Estados Unidos no está en el modelo. La "
         "volatilidad: la desviación típica de las variaciones anuales es 5.1 pp, con un "
         "máximo de +12.2% en 2015. Que el sol haya sido estable o no depende de la vara con "
         "que se compare, y la vara la pone el lector. Cuánto de esa volatilidad se debe a la "
         "intervención no lo dice la serie."),
        autores=("Dato: BCRP (PN01207PM); la flotación administrada: Dancourt (2016); la teoría: m45 "
         "(mercado cambiario), m47 (PPP), m50 (trilema), m85 (passthrough)."),
        supuestos=[
            "El tipo de cambio interbancario del BCRP es la referencia: otros tipos (paralelo, real) "
            "pueden diferir.",
            "La volatilidad moderada se lee junto a la intervención (m45, m50): la atribución no es "
            "prueba causal.",
            "La tendencia se conecta con la PPA relativa (m47) sin estimarla: la inflación de EE.UU. no"
            " está en el modelo.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "la depreciación anual: cuánto más cuesta el dólar en soles.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → E"),
            Ecuacion("\\sigma = \\sqrt{\\frac{\\sum (x_i-\\mu)^2}{N}}",
                     "la desviación típica",
                     "la volatilidad del sol: cuánto se aparta cada variación anual de su promedio.",
                     fuente=Fuente(715, "58", 82, "Con respecto a la desviación típica, la desviación típica poblacional",
                                   "σ = √(Σ(xi − μ)²/N)"), numero="(3.7)",
                     relacion="literal",
                     notacion="x → depreciación anual"),
            Ecuacion("\\frac{E_t-E_{t-1}}{E_{t-1}} = \\pi_{PE} - \\pi_{EEUU}",
                     "la tendencia anclada (PPP)",
                     "a la larga el sol pierde contra el dólar lo que la inflación peruana supera a la de "
                     "fuera.",
                     fuente=Fuente(200, "398", 430, "La PPA relativa afirma que los pre",
                                   "PPA relativa"), numero="(16.2)",
                     relacion="literal",
                     notacion="US, E → países"),
        ],
        intuicion=("Un tipo de cambio se puede dejar mover y, a la vez, suavizar. La intervención compra"
         " dólares cuando sobran y los vende cuando faltan, y así reparte en el tiempo un "
         "movimiento que de golpe sería brusco. La serie muestra las dos cosas: hay tramos "
         "largos en una dirección (de 3.41 a 2.64 entre 2004 y 2012; de 2.64 a 3.38 entre 2012"
         " y 2016; +11.0% en 2021) y, sin embargo, la tendencia de 20 años es de 0.6% anual. "
         "La PPA relativa da la vara de largo plazo: una moneda cuya inflación se parece a la "
         "de fuera no tiene por qué perder valor año tras año. La vara de corto plazo, la "
         "volatilidad, es relativa: contra una referencia de 15 pp el sol está al 34%; contra "
         "una de 8, al 64%."),
        equilibrio=("El sol flota con una tendencia suave (0.6% anual) y una desviación típica de 5.1 pp,"
         " menor que la referencia de 15 (verificado). Se depreció en 2020, 4.8% (verificado)."),
        limitaciones=[
            "Descriptivo: no estima la regla de intervención del BCRP ni la relación PPP (eso exige más"
            " análisis).",
            "Muestra anual: la volatilidad intra-anual (diaria o mensual) es mayor y más relevante para"
            " la gestión cambiaria.",
            "La volatilidad de referencia es una vara que elige el lector, no un dato de otros países.",
        ],
        evolucion=("Completa el retrato de la política peruana con datos (m99 inflación, m100 regla, "
         "m101 transmisión, m102 tipo de cambio) y conecta m45/m47/m50/m85 con la evidencia. "
         "Prepara m104 (cobre y tipo de cambio) y m110-m111 (shock externo y FED)."),
        fuentes=[Fuente(1145, "13", 18, "El banco central rema contra la corriente en el mercado cambiario",
                        "la flotación administrada"),
                 Fuente(1145, "13", 18, "cuando el tipo de cambio sube, el banco central vende dólares y las reservas",
                        "cómo interviene")],
        graficos=[FuenteGrafica("reproduce", Fuente(1145, "7", 12, "Un alza duradera del tipo de cambio eleva transitoriamente la inflación",
                                       "la serie del tipo de cambio, en la misma hoja"),
                                "Gráfico 5",
                                ejes="tiempo en abscisas; soles por dólar en ordenadas",
                                como="La serie del tipo de cambio, con promedios anuales hasta 2024.")],
    ),
    escenarios=[
        Escenario("comparacion_emergente", "una referencia de volatilidad holgada (25 pp)",
                  {"ref_volatilidad": 25.0},
                  "contra una referencia de 25 pp, la volatilidad del sol (5.1 pp) es el 20%: cuanto "
                   "más holgada la vara, más estable parece la misma serie.",
                  cadena=[
                      "referencia holgada (25 pp)",
                      "la volatilidad del sol no cambia: 5.1 pp",
                      "la razón baja de 34% a 20%",
                      "la flotación administrada modera los movimientos (m45, m50)",
                  ],
                  fuente=Fuente(1159, "12", 17, "flexibilidad del tipo de cambio, y puede evitar las apreciaciones y las depreciaciones",
                                "la intervención modera el tipo de cambio")),
        Escenario("emergente_volatil", "una referencia de volatilidad exigente (8 pp)",
                  {"ref_volatilidad": 8.0},
                  "incluso contra una referencia de 8 pp, la volatilidad del sol es el 64%; pero hay "
                   "años que la superan: +12.2% en 2015 y +11.0% en 2021.",
                  cadena=[
                      "referencia exigente (8 pp)",
                      "la razón sube de 34% a 64%",
                      "dos años la superan: 2015 y 2021",
                      "el BCRP suaviza pero no fija",
                      "flexibilidad con estabilidad",
                  ],
                  fuente=Fuente(1159, "12", 17, "flexibilidad del tipo de cambio, y puede evitar las apreciaciones y las depreciaciones",
                                "la intervención modera el tipo de cambio")),
    ],
    verificaciones=[
        Verificacion("depreciación tendencial moderada (PPP, m47)", _v_depreciacion_moderada),
        Verificacion("volatilidad menor que la referencia (m50)", _v_baja_volatilidad),
        Verificacion("tendencia coherente con inflación anclada (m99)", _v_ppp_tendencia),
        Verificacion("el sol se depreció en 2020", _v_covid_deprecio),
    ],
    notas=("Flotación administrada: +10% en 20 años y 5.1 pp de desviación típica anual. La vara"
     " con que se compara la pone el lector."),
)
