"""simuladores/macro/modelos/nivel_12/m98_pib_potencial.py — PIB potencial y brecha del Perú, con datos del BCRP (nivel 12).

El PBI observado (índice, BCRP PN01770AM, 2004-2024) separado en tendencia y ciclo con el filtro de Hodrick y Prescott
(1997): la tendencia g minimiza Σ(y − g)² + λ·Σ[(g(t+1) − g(t)) − (g(t) − g(t−1))]², con y en logaritmos. La brecha es
la del manual, en proporción del potencial. Los datos son anuales y el laboratorio parte de λ = 100 (la obra trabaja con
trimestrales y λ = 1600); cuanto mayor, más suave la tendencia.

Procedencia: Hodrick y Prescott (1997), en la biblioteca (Calibre 10419); dato BCRP, muestra 2004-2024.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _potencial(indice, lam):
    """Tendencia HP del logaritmo: resuelve (I + λ·D'D)·g = y, las condiciones de primer orden de (2)."""
    y = np.log(indice)
    n = len(y)
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return np.exp(np.linalg.solve(np.eye(n) + lam * D.T @ D, y))


def _serie(p):
    anos, indice = _datos_bcrp.serie("pbi_indice", anual=True)
    pot = _potencial(indice, p["suavizado"])
    brecha = 100 * (indice - pot) / pot
    return anos, indice, pot, brecha


def _curvas(p):
    anos, indice, pot, brecha = _serie(p)
    return {"lineas": {"PBI observado (índice, BCRP)": (anos, indice, config.AZUL2),
                       "PBI potencial (tendencia estimada)": (anos, pot, config.GRIS)},
            "puntos": [(2020.0, float(indice[anos == 2020][0]),
                        f"COVID: brecha {float(brecha[anos == 2020][0]):+.1f}%")],
            "anotacion": (f"PBI índice 2007=100 (BCRP PN01770AM)\n"
                          f"brecha COVID {float(brecha[anos == 2020][0]):+.1f}%, "
                          f"máx sobrecalentamiento {float(brecha.max()):+.1f}%\n"
                          "el potencial NO es observable: depende del filtro (m16)")}


def _resultados(p):
    anos, indice, pot, brecha = _serie(p)
    return {"brecha COVID 2020 (%)": float(brecha[anos == 2020][0]),
            "brecha máxima positiva (sobrecalentamiento, %)": float(brecha.max()),
            "brecha mínima (recesión, %)": float(brecha.min()),
            "brecha promedio (~0 por construcción, %)": float(brecha.mean()),
            "volatilidad de la brecha (pp)": float(brecha.std()),
            "años con brecha positiva": float(np.sum(brecha > 0))}


def _ecuaciones_calibradas(p):
    anos, indice, pot, brecha = _serie(p)
    y, pt = float(indice[anos == 2020][0]), float(pot[anos == 2020][0])
    return [f"$\\min_g\\,\\sum_t c_t^2 + {p['suavizado']:.0f}\\sum_t [(g_t-g_{{t-1}})-(g_{{t-1}}-g_{{t-2}})]^2$",
            f"$brecha_{{2020}} = ({y:.1f} - {pt:.1f})/{pt:.1f} = {float(brecha[anos == 2020][0]):+.1f}\\%$ "
            f"($\\lambda = {p['suavizado']:.0f}$)"]


_P0 = {"suavizado": 100.0}


def _v_covid_brecha_negativa():
    anos, indice, pot, brecha = _serie(_P0)
    return float(brecha[anos == 2020][0]) < -3, \
        (f"la brecha del COVID es fuertemente negativa ({float(brecha[anos == 2020][0]):+.1f}%): "
         "el producto, muy por debajo de la tendencia estimada")


def _v_brecha_centrada():
    anos, indice, pot, brecha = _serie(_P0)
    return abs(float(brecha.mean())) < 2, \
        (f"la brecha promedia cerca de cero ({float(brecha.mean()):+.1f}%): por construcción, "
         "el ciclo oscila alrededor de la tendencia (m16)")


def _v_potencial_depende_filtro():
    _, _, _, b3 = _serie(dict(_P0, suavizado=10.0))
    _, _, _, b7 = _serie(dict(_P0, suavizado=400.0))
    return abs(float(b3.std()) - float(b7.std())) > 0.1, \
        ("la brecha CAMBIA con el filtro (λ = 10 o 400): el potencial NO es "
         "observable, se estima — la limitación central de m16, con datos peruanos")


def _v_sobrecalentamiento_boom():
    anos, indice, pot, brecha = _serie(_P0)
    boom = brecha[(anos >= 2007) & (anos <= 2013)]
    return float(boom.max()) > 0, \
        (f"entre 2007 y 2013 la brecha llegó a ser positiva (hasta {float(boom.max()):+.1f}%): "
         "producir sobre el potencial presiona los precios (m18)")


MODELO = Modelo(
    id="m98", nivel=12,
    nombre="PIB potencial vs observado del Perú",
    xlabel="Año", ylabel="PBI (índice 2007=100)",
    parametros=[
        Parametro("suavizado", _P0["suavizado"], 5, 1600, 5, "Suavizado λ del filtro HP",
                  grupo="método", definicion="cuánto se castiga que la tendencia cambie de ritmo: más λ, más suave"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto de las oscilaciones del PBI peruano es ciclo (recuperable) y cuánto es cambio de tendencia?",
        variables=[("PBI observado", "índice real del BCRP (PN01770AM)"),
                   ("PBI potencial", "la tendencia estimada — NO observable"),
                   ("brecha", "la desviación: ciclo (m16) con datos peruanos")],
        derivacion=[
            "y_t = g_t + c_t, \\quad y = \\ln PBI",
            "\\min_{g}\\;\\sum_t c_t^2 + \\lambda\\sum_t [(g_t-g_{t-1})-(g_{t-1}-g_{t-2})]^2 \\quad (2)",
            "(I + \\lambda D'D)\\,g = y, \\quad PBI^* = e^{g}",
            "brecha_t = \\frac{PBI_t-PBI^*_t}{PBI^*_t}",
        ],
        contexto=("m16 introdujo la brecha del producto como concepto; este modelo la calcula con el "
         "PBI real del Perú (índice 2007=100, BCRP PN01770AM). Separar el PBI observado en "
         "TENDENCIA (potencial) y CICLO (brecha) es difícil porque el potencial NO es "
         "observable: hay que estimarlo, y el resultado depende del filtro elegido, la "
         "limitación que m16 advertía. El laboratorio usa el filtro de Hodrick y Prescott "
         "(1997) con datos anuales y λ = 100, así que la brecha es la de ESE filtro, no la "
         "cifra oficial del BCRP. Los episodios: la brecha es negativa en 2004-2006 (−2.4, "
         "−2.7 y −1.8%), sube a +2.8% en 2008, cae a −2.0% en 2009 y vuelve a subir hasta "
         "+3.3% en 2013; sigue siendo positiva de 2014 a 2019, porque el filtro lee la "
         "desaceleración de esos años como una tendencia que crece menos; y en 2020 cae a "
         "−10.2%. En 2021 ya está en −0.2%. La lección es la de m16: como el potencial se "
         "estima, la brecha cambia con el método, y la política monetaria (m38, m100) que "
         "responde a ella lo hace con una variable incierta."),
        autores=("Dato: BCRP (PN01770AM); el concepto de brecha: m16; el filtro: "
                 "Hodrick y Prescott (1997)."),
        supuestos=[
            "El potencial se estima con el filtro de Hodrick y Prescott sobre el logaritmo del índice anual, con λ = 100; no es la estimación oficial del BCRP.",
            "El filtro no ve el futuro: al final de la muestra la tendencia sigue demasiado al dato (problema de fin de muestra).",
            "La brecha es descriptiva del ciclo, no una medida de holgura para política (esa exige el filtro oficial y juicio).",
        ],
        ecuaciones=[
            Ecuacion("\\min_{g}\\;\\sum_t c_t^2 + \\lambda\\sum_t [(g_t-g_{t-1})-(g_{t-1}-g_{t-2})]^2",
                     "el filtro de Hodrick y Prescott",
                     "la tendencia que mejor sigue al dato sin cambiar bruscamente de ritmo; λ decide "
                     "cuánto se le castiga cambiar.",
                     fuente=Fuente(10419, "3", 4, "a given time series Yt is the sum of a growth",
                                   "y = g + c; la tendencia minimiza (2)"), numero="(2)",
                     relacion="literal",
                     notacion="y: logaritmo del PBI, como en la obra"),
            Ecuacion("brecha_t = \\frac{PBI_t - PBI^*_t}{PBI^*_t}",
                     "la brecha (m16)",
                     "lo que el PBI se aparta del potencial, en proporción de él.",
                     fuente=Fuente(746, "15", 43, "La brecha de producción mide la diferencia entre la producción efectiva y la producción",
                                   "brecha = efectiva − potencial"), numero="(1)",
                     relacion="algebra",
                     pasos="(1) es la diferencia Y − Y*; se divide entre Y* para leerla en %"),
        ],
        intuicion=("Calcular la brecha del PBI peruano enseña que no sabemos con certeza cuánto puede "
         "crecer una economía. El potencial es una construcción estadística que cambia con el "
         "método, y sin embargo la política monetaria (m38, m100) y la fiscal (m66, déficit "
         "estructural) dependen de él. En el Perú la pregunta práctica es si la desaceleración"
         " de 2014 en adelante fue CICLO (una brecha negativa, recuperable con estímulo) o "
         "menor crecimiento del POTENCIAL (m89-m90). Este filtro responde lo segundo: la "
         "brecha de 2014-2019 sale positiva (+1.1 a +2.9%). Pero lo responde por construcción,"
         " porque deja que la tendencia se doble para seguir al dato, y con otro λ la cifra es"
         " otra. El 2020 es más claro: −10.2%, y −0.2% un año después. Aun así, el dato no "
         "dice si la caída dañó el potencial (histéresis, m16)."),
        equilibrio=("La brecha oscila alrededor de cero por construcción "
                    "(verificado): el ciclo sube y baja en torno al potencial. Su "
                    "nivel exacto depende del filtro (verificado) — la "
                    "incertidumbre es estructural, no un defecto del cálculo."),
        limitaciones=[
            "Filtro didáctico, no la estimación del BCRP: la brecha es ilustrativa, no la cifra de "
            "política.",
            "Problema de fin de muestra: la brecha de los años más recientes es la MENOS confiable (el "
            "filtro no ve el futuro).",
            "El resultado depende de λ: con λ = 10 la brecha de 2013 es +1.5% y con λ = 400, +5.9%; si "
            "la desaceleración fue ciclo o menor potencial (m90), el filtro no lo resuelve.",
        ],
        evolucion=("Aterriza m16 (brecha) con datos peruanos y prepara m100 (la "
                   "regla del BCRP responde a esta brecha) y m99 (la inflación se "
                   "relaciona con ella vía Phillips). La incertidumbre del "
                   "potencial conecta con m90 (¿ciclo o productividad?) — el dilema "
                   "de diagnóstico aplicado al Perú post-boom."),
        fuentes=[Fuente(746, "15", 43, "La brecha de producción mide la diferencia entre la producción efectiva y la producción",
                        "la brecha que el filtro estima"),
                 Fuente(182, "153", 174, "y el precio del cobre, se han conformado grupos de expertos",
                        "que el potencial se estima, no se observa")],
        graficos=[FuenteGrafica("reproduce", Fuente(746, "16", 44, "PRODUCCIÓN EFECTIVA Y POTENCIAL",
                                       "efectiva y potencial en el tiempo"),
                                "FIGURA 1-8",
                                ejes="año en abscisas; PBI efectivo y potencial en ordenadas",
                                como="Las dos líneas, con datos del Perú y el potencial del filtro de Hodrick y Prescott.")],
    ),
    escenarios=[
        Escenario("filtro_corto", "λ = 10 (la tendencia sigue más al dato)",
                  {"suavizado": 10.0},
                  "con λ bajo la tendencia sigue de cerca al dato y queda menos para el ciclo: la "
                   "desviación típica de la brecha baja de 2.9 a 2.4 pp y la de 2020, de −10.2 a −9.1%.",
                  cadena=[
                      "λ = 10",
                      "el potencial sigue de cerca al PBI",
                      "más variación atribuida a la tendencia",
                      "brecha menos volátil (2.4 pp)",
                      "el potencial absorbe parte de la caída de 2020",
                  ],
                  fuente=Fuente(10175, "70", 70, "El PBI potencial es una variable no observable",
                                "otra estimación, otra brecha")),
        Escenario("filtro_largo", "λ = 400 (tendencia más rígida)",
                  {"suavizado": 400.0},
                  "con λ alto la tendencia es casi una recta y lo demás queda como ciclo: la desviación"
                   " típica de la brecha sube a 4.2 pp y su máximo a +5.9% — otra brecha para la misma "
                   "serie.",
                  cadena=[
                      "λ = 400",
                      "el potencial es más suave",
                      "más variación atribuida al ciclo",
                      "brecha más volátil (4.2 pp)",
                      "la MISMA serie, distinta brecha: m16",
                  ],
                  fuente=Fuente(10175, "70", 70, "El PBI potencial es una variable no observable",
                                "otra estimación, otra brecha")),
    ],
    verificaciones=[
        Verificacion("brecha COVID fuertemente negativa (m16)", _v_covid_brecha_negativa),
        Verificacion("la brecha oscila alrededor de cero", _v_brecha_centrada),
        Verificacion("la brecha depende del filtro (no observable)", _v_potencial_depende_filtro),
        Verificacion("entre 2007 y 2013 hubo brecha positiva (m18)", _v_sobrecalentamiento_boom),
    ],
    notas="m16 con datos: el potencial no es observable y la brecha depende de λ.",
)
