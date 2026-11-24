"""simuladores/estadistica/modelos/nivel_02/e25_deciles.py — los deciles (sección II, tema 25).

Los deciles parten los datos ordenados en DIEZ grupos iguales: D1..D9 (los
percentiles 10, 20, …, 90), con D5 = la mediana. Son la herramienta estándar
para estudiar la DESIGUALDAD: al ordenar a la población por ingreso y partirla
en diez décimos, la razón entre el noveno decil y el primero —el índice
D9/D1— mide cuántas veces cabe el umbral del 10% más pobre en el del 10% más rico. El
modelo genera una distribución lognormal de ingresos (sesgada a la derecha) y dibuja su
función de cuantiles: al subir la dispersión, la curva se empina y D9/D1 crece.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_RNG = np.random.default_rng(2)
_Z = _RNG.standard_normal(4000)                      # ruido fijo → ingresos reproducibles


def _ingresos(sigma):
    return np.exp(7.0 + sigma * _Z) / 100.0          # lognormal: sesgada a la derecha (ingresos)


def _razon_medias(x):
    """Ingreso medio del 10% más rico sobre el del 10% más pobre («decile dispersion ratio»)."""
    y, k = np.sort(x), len(x) // 10
    return float(y[-k:].mean() / y[:k].mean())


def _deciles(x):
    return [float(np.percentile(x, 10 * k)) for k in range(1, 10)]


def _curvas(p):
    x = _ingresos(p["sigma"])
    d = _deciles(x)
    ratio = d[8] / d[0]
    q = np.arange(1, 96)                             # truncada en el percentil 95, como la de la obra
    return {"lineas": {"desfile: ingreso de cada percentil": (q, np.percentile(x, q), config.AZUL2),
                       "referencia (dispersión 0.40)": (q, np.percentile(_ingresos(0.4), q), config.GRIS)},
            "puntos": [(10, d[0], f"D1 = {d[0]:.1f}"), (50, d[4], f"D5 = {d[4]:.1f}"),
                       (90, d[8], f"D9 = {d[8]:.1f}")],
            "anotacion": (f"deciles: D1..D9 parten a la población en diez décimos\n"
                          f"D5 = {d[4]:.0f} = mediana; índice de desigualdad D9/D1 = {ratio:.1f}\n"
                          "el umbral del 10% más rico es {:.1f} veces el del 10% más pobre".format(ratio))}


def _resultados(p):
    x = _ingresos(p["sigma"])
    d = _deciles(x)
    return {"D1 (10% más pobre, umbral)": d[0],
            "D5 (mediana)": d[4],
            "D9 (10% más rico, umbral)": d[8],
            "índice D9/D1 (desigualdad)": d[8] / d[0],
            "índice D9/D5": d[8] / d[4],
            "razón de medias S10/S1 (Haughton y Khandker)": _razon_medias(x),
            "media (comparación, > mediana por el sesgo)": float(x.mean())}


def _ecuaciones_calibradas(p):
    x = _ingresos(p["sigma"])
    d = _deciles(x)
    return [f"D_k = P_{{10k}}:\\ D_5 = {d[4]:.0f} = \\text{{mediana}};\\ D_1={d[0]:.0f},\\ D_9={d[8]:.0f}",
            f"\\frac{{D_9}}{{D_1}} = {d[8]/d[0]:.1f}\\ \\text{{(umbrales)}},\\quad \\frac{{\\bar y_{{10}}}}{{\\bar y_1}} = {_razon_medias(x):.1f}\\ \\text{{(medias de los décimos)}}"]


_P0 = {"sigma": 0.6}


def _v_d5_es_mediana():
    x = _ingresos(0.6)
    d = _deciles(x)
    return abs(d[4] - float(np.median(x))) < 1e-6, \
        (f"D5 = {d[4]:.0f} = la mediana: el quinto decil es el corte del 50%, igual que el percentil 50 (e24) "
         "y el segundo cuartil (e23) — todos son el mismo punto central")


def _v_deciles_son_percentiles():
    x = _ingresos(0.6)
    d = _deciles(x)
    # en la lognormal D_k = exp(7 + σ z_{k/10})/100; el error muestral de un cuantil es √(p(1−p)/n)/f
    from statistics import NormalDist
    z = [NormalDist().inv_cdf(k / 10) for k in range(1, 10)]
    teo = [float(np.exp(7 + 0.6 * t) / 100) for t in z]
    ee = [np.sqrt(k / 10 * (1 - k / 10) / 4000) / (NormalDist().pdf(t) / (0.6 * q))
          for k, t, q in zip(range(1, 10), z, teo)]
    ok = all(abs(a - b) < 4 * e for a, b, e in zip(d, teo, ee))
    return ok, \
        (f"los nueve deciles muestrales coinciden con los de la lognormal, exp(7 + σ z)/100, a menos de 4 errores "
         f"estándar (D1 = {d[0]:.2f} frente a {teo[0]:.2f}; D9 = {d[8]:.2f} frente a {teo[8]:.2f})")


def _v_parten_en_decimos():
    x = _ingresos(0.6)
    d = _deciles(x)
    props = [np.mean(x <= d[k]) for k in range(9)]
    ok = all(abs(props[k] - (k + 1) / 10) < 0.03 for k in range(9))
    return ok, \
        ("los deciles parten en DIEZ décimos iguales: ~10% de la población entre deciles consecutivos — D1 deja "
         "el 10% por debajo, D9 el 90%; cada franja tiene la misma cantidad de gente")


def _v_ratio_mide_desigualdad():
    r_baja = _deciles(_ingresos(0.3))
    r_alta = _deciles(_ingresos(1.0))
    ratio_baja = r_baja[8] / r_baja[0]
    ratio_alta = r_alta[8] / r_alta[0]
    # teoría: D9/D1 = exp(2·1,2816·σ)
    ok = all(abs(np.log(r) - 2 * 1.2815516 * s) < 0.25 * s for r, s in ((ratio_baja, 0.3), (ratio_alta, 1.0)))
    return ok and ratio_alta > ratio_baja * 2, \
        (f"en la lognormal D9/D1 = exp(2,563·σ): sube de {ratio_baja:.1f} (dispersión baja) a {ratio_alta:.1f} "
         "(dispersión alta) — cuanto más se estira la distribución, más veces cabe el umbral bajo en el alto")


MODELO = Modelo(
    id="e25", nivel=2,
    nombre="Los deciles",
    xlabel="porcentaje acumulado de la población, de pobre a rica", ylabel="ingreso",
    parametros=[
        Parametro("sigma", _P0["sigma"], 0.2, 1.2, 0.05, "Dispersión de ingresos (desigualdad)",
                  grupo="descriptiva", definicion="estira la distribución; a más dispersión, mayor el índice D9/D1"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si ordenamos a un país por ingreso y lo partimos en diez, ¿cuán lejos está el umbral del décimo más rico del umbral del más pobre?",
        variables=[("D1…D9", "los nueve deciles: percentiles 10, 20, …, 90"),
                   ("D5", "el quinto decil = la mediana"),
                   ("D9/D1", "índice de desigualdad: razón entre los umbrales noveno y primero"),
                   ("ȳ₁₀/ȳ₁", "razón entre el ingreso medio del décimo más rico y el del más pobre (S10/S1)")],
        derivacion=["D_k = P_{10k} \\quad (k = 1, \\dots, 9) \\;\\Rightarrow\\; D_5 = P_{50} = \\text{mediana}",
                    "\\text{razón entre décimos: } \\frac{\\bar y_{10}}{\\bar y_1}, \\quad \\text{razón de umbrales: } \\frac{D_9}{D_1}",
                    "\\bar y_{10} \\geq D_9, \\quad \\bar y_1 \\leq D_1 \\;\\Rightarrow\\; \\frac{\\bar y_{10}}{\\bar y_1} \\geq \\frac{D_9}{D_1}"],
        contexto=("Los deciles son los percentiles de diez en diez —10, 20, …, 90— y se usan en el estudio "
                  "de la DESIGUALDAD: se ordena a la población por ingreso (o por gasto) y se parte en diez "
                  "grupos del mismo tamaño; los deciles son los nueve umbrales que los separan. El quinto "
                  "es la mediana. Lo interesante son los extremos: el índice D9/D1 dice cuántas veces el "
                  "umbral del 10% más rico supera al del 10% más pobre. No hay que confundirlo con la razón "
                  "entre el ingreso MEDIO del décimo más rico y el del más pobre, que Haughton y Khandker "
                  "llaman «decile dispersion ratio» y que siempre es mayor, porque las medias de los grupos "
                  "extremos sí ven las colas (aquí 8,3 frente a 4,7). Como los ingresos del modelo son "
                  "ASIMÉTRICOS —sesgados a la derecha—, los deciles muestran algo que la media esconde: el "
                  "promedio (13,0) supera al ingreso del medio (11,0), y puede subir aunque el quinto decil "
                  "no mejore, si la ganancia se concentra en los deciles altos."),
        autores=("Las obras citadas: Haughton y Khandker (2009), para la razón entre décimos y la función "
                 "de cuantiles; Pérez López, y Spiegel, Schiller y Srinivasan (2009), para la definición "
                 "de los deciles."),
        supuestos=[
            "Datos al menos ordinales y una población que tenga sentido partir en diez (n razonablemente grande); con pocos datos los deciles extremos son inestables.",
            "El índice D9/D1 compara UMBRALES de deciles, no ingresos promedio de cada décimo (esa sería otra medida, más sensible a las colas); ambas se usan.",
            "La desigualdad tiene muchas medidas (D9/D1, Gini, Theil): los deciles dan una lectura transparente pero parcial (ignoran la forma dentro de cada décimo).",
        ],
        ecuaciones=[
            Ecuacion("D_k = P_{10k} \\quad (k = 1, \\ldots, 9)", "los deciles",
                     "los percentiles de diez en diez; D5 es la mediana",
                     Fuente(608, "79", 87, "Los deciles son los 9 puntos que dividen la distribución en 10 partes"), "s. n.", relacion="algebra",
                     pasos="los deciles son los cuantiles Q_{r,10} (lugar rN/10) y los percentiles los Q_{r,100} (lugar rN/100): con r = 10k los dos ocupan el lugar kN/10"),
            Ecuacion("\\frac{\\bar y_{10}}{\\bar y_{1}}", "razón de dispersión entre décimos",
                     "el consumo medio del 10% más rico sobre el del 10% más pobre; D9/D1 compara en cambio los umbrales",
                     Fuente(10421, "104", 128, "the ratio of the average consumption (or income) of the richest 10 percent", "la razón entre décimos"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras; S10/S1 en los resultados")],
        intuicion=("Los deciles convierten la palabra 'distribución' en algo que se puede señalar: diez "
                   "grupos, nueve líneas y una razón —D9/D1— que resume cuán separados están los extremos. "
                   "Un PROMEDIO puede ocultar la distribución: si el ingreso medio crece pero todo el "
                   "aumento va a los deciles 8, 9 y 10, el quinto no se mueve, y los deciles lo muestran. La "
                   "función de cuantiles —una curva que sube suave en los décimos bajos y se empina en los "
                   "altos— es el retrato de la desigualdad: cuanto más se empina al final, más lejos están "
                   "los ingresos altos del resto. Y conecta con toda la descriptiva: los deciles son "
                   "percentiles (e24), que generalizan cuartiles (e23) y mediana (e18); su asimetría "
                   "anticipa la ASIMETRÍA formal (e30); y la razón D9/D1, como el coeficiente de variación "
                   "(e29), no depende de la unidad en que se mide el ingreso."),
        equilibrio=("Los deciles son únicos (dada la interpolación), monótonos "
                    "crecientes, con D5 = mediana. El índice D9/D1 crece con la "
                    "dispersión de la distribución (más desigualdad). En "
                    "distribuciones sesgadas, media > D5. No hay 'equilibrio': es la "
                    "anatomía de la distribución en diez cortes."),
        limitaciones=[
            "Ignoran la forma DENTRO de cada décimo: el índice D9/D1 no ve qué pasa entre los deciles (dos países con igual D9/D1 pueden diferir en el medio) — para eso están Gini, Theil, la curva de Lorenz.",
            "Los umbrales de deciles no son los ingresos PROMEDIO de cada grupo: comparar umbrales vs promedios da números distintos (los promedios de los deciles extremos son más sensibles a las colas).",
            "Deciles extremos inestables con pocos datos: D1 y D9 dependen de las colas, que necesitan muchas observaciones para estimarse bien.",
        ],
        evolucion=("Especializan los percentiles (e24) al análisis de la desigualdad "
                   "(índice D9/D1), cerrando el arco de los cuantiles: mediana (e18) "
                   "→ cuartiles (e23) → percentiles (e24) → deciles (e25). Su "
                   "asimetría anticipa la ASIMETRÍA (e30) y motiva medidas de "
                   "desigualdad más finas (la curva de Lorenz y el Gini, mate/x12). Son el "
                   "complemento distributivo de un promedio como el PIB per cápita."),
        fuentes=[Fuente(9855, "84", 93, "would be called the 10th percentile (also called the first decile)",
                        "los deciles como percentiles de diez en diez"),
                 Fuente(10421, "104", 128, "the ratio of the average consumption (or income) of the richest 10 percent",
                        "la razón de medias entre décimos extremos, distinta de D9/D1")],
        graficos=[FuenteGrafica("reproduce", Fuente(10421, "109", 133, "This function is truncated at the 95th percentile",
                                           "la función de cuantiles truncada en el percentil 95"),
                                "Figure 6.2", ejes="porcentaje acumulado de personas, de pobre a rica (x), e ingreso o gasto (y)",
                                como="la función de cuantiles de dos distribuciones (allí Vietnam 1993 y 1998; aquí dos dispersiones de una lognormal), con D1, D5 y D9 marcados")],
    ),
    escenarios=[
        Escenario("igualdad", "baja dispersión (sociedad más igualitaria)",
                  {"sigma": 0.3},
                  "con poca dispersión, los deciles están juntos y el índice D9/D1 "
                  "es bajo (exp(2,563·0,3) ≈ 2,2). La "
                  "curva sube poco entre D1 = 7,4 y D9 = 16,0.",
                  cadena=["baja dispersión de ingresos", "los deciles están cerca unos de otros",
                          "D9/D1 ≈ 2,2", "sociedad más igualitaria"],
                  fuente=Fuente(10421, "104", 128, "by expressing the income of the top 10 percent", "la razón lee la distancia entre ricos y pobres")),
        Escenario("desigualdad", "alta dispersión (sociedad muy desigual)",
                  {"sigma": 1.0},
                  "con alta dispersión la distribución se estira a los dos lados: D9 sube, "
                  "D1 baja y el índice D9/D1 pasa a 13 (exp(2,563·1)). La curva se empina al "
                  "final.",
                  cadena=["alta dispersión de ingresos", "la cola de ricos se estira (↑D9)",
                          "el umbral del décimo pobre cae (↓D1)", "D9/D1 ≈ 13: sociedad muy desigual"],
                  fuente=Fuente(10421, "109", 133, "but inequality increased, especially among the poor", "una distribución más desigual con el tiempo (Tanzania)")),
    ],
    verificaciones=[
        Verificacion("D5 es la mediana", _v_d5_es_mediana),
        Verificacion("los deciles son percentiles (Dₖ = P₁₀ₖ)", _v_deciles_son_percentiles),
        Verificacion("los deciles parten la población en décimos", _v_parten_en_decimos),
        Verificacion("el índice D9/D1 mide desigualdad (crece con la dispersión)", _v_ratio_mide_desigualdad),
    ],
    notas="Deciles D1..D9 = percentiles 10..90 (D5=mediana): diez grupos iguales. El índice D9/D1 mide desigualdad (aquí exp(2,563·σ)). Muestran lo que el PROMEDIO esconde: a qué parte de la distribución llega una ganancia.",
)
