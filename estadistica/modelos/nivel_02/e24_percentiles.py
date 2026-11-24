"""simuladores/estadistica/modelos/nivel_02/e24_percentiles.py — los percentiles (sección II, tema 24).

La generalización de los cuartiles a CUALQUIER corte: el percentil p es el
valor por debajo del cual cae el p% de los datos. El percentil 50 es la
mediana, el 25 y el 75 son Q1 y Q3 (e23). Su lectura inversa —el "rango
percentil" de un valor: qué % de los datos queda por debajo— es la que usan los
exámenes ("quedaste en el percentil 70"); la directa, la del valor en riesgo financiero (el percentil 5 de los
rendimientos, o el 95 de las pérdidas). El modelo dibuja el histograma de frecuencia relativa de 240 puntajes y deja
mover p para ver el corte que deja el p% a la izquierda.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_D = np.round(np.random.default_rng(1).normal(500, 100, 240))   # puntajes tipo examen (fijo, semilla)


def _percentil(p):
    return float(np.percentile(_D, p))


def _rango_percentil(valor):
    return float(np.mean(_D < valor) * 100)


def _curvas(p):
    pp = p["p"]
    vp = _percentil(pp)
    hx, hy = F.histograma(_D, 200, 800, 24, total=len(_D))
    return {"lineas": {"frecuencia relativa de los 240 puntajes": (hx, hy, config.AZUL2),
                       f"corte: {pp:.0f}% a la izquierda": (np.array([vp, vp]), np.array([0.0, 1.05 * hy.max()]), config.ROJO)},
            "puntos": [(vp, 0.0, f"percentil {pp:.0f} = {vp:.0f}")],
            "anotacion": (f"percentil {pp:.0f} = {vp:.0f}: el {pp:.0f}% de los puntajes está por debajo\n"
                          f"percentil 50 = {_percentil(50):.0f} = mediana; 25 y 75 = cuartiles (e23)\n"
                          "lectura inversa: un puntaje de 600 está en el percentil "
                          f"{_rango_percentil(600):.0f}")}


def _resultados(p):
    pp = p["p"]
    return {"nivel p (%)": float(pp),
            "percentil p (valor)": _percentil(pp),
            "percentil 50 (= mediana)": _percentil(50),
            "percentil 25 (= Q1)": _percentil(25),
            "percentil 75 (= Q3)": _percentil(75),
            "rango percentil de un 600": _rango_percentil(600.0)}


def _ecuaciones_calibradas(p):
    pp = p["p"]
    v = _percentil(pp)
    return [f"P_{{{pp:.0f}}} = {v:.0f}:\\quad \\frac{{\\#\\{{x_i \\leq P_{{{pp:.0f}}}\\}}}}{{240}} = {np.mean(_D <= v):.3f},\\quad "
            f"\\frac{{\\#\\{{x_i \\geq P_{{{pp:.0f}}}\\}}}}{{240}} = {np.mean(_D >= v):.3f}",
            f"P_{{25}} = Q_1 = {_percentil(25):.0f},\\quad P_{{50}} = Q_2 = {_percentil(50):.0f},\\quad P_{{75}} = Q_3 = {_percentil(75):.0f}"]


_P0 = {"p": 90.0}


def _v_p50_es_mediana():
    return abs(_percentil(50) - float(np.median(_D))) < 1e-9, \
        (f"el percentil 50 = {_percentil(50):.0f} = la mediana (e18): la mediana no es más que el percentil "
         "central — los percentiles la generalizan a cualquier corte del 0 al 100")


def _v_cuartiles_son_percentiles():
    # posición 1 + (n−1)p hecha a mano sobre los datos ordenados, sin numpy.percentile
    x, n = sorted(_D.tolist()), len(_D)
    def a_mano(pr):
        h = (n - 1) * pr
        k = int(h)
        return x[k] + (h - k) * (x[min(k + 1, n - 1)] - x[k])
    ok = all(abs(_percentil(100 * pr) - a_mano(pr)) < 1e-9 for pr in (0.25, 0.5, 0.75, 0.9))
    return ok, \
        (f"los cuartiles SON percentiles: Q1 = percentil 25 = {_percentil(25):.0f}, Q3 = percentil 75 = "
         f"{_percentil(75):.0f} (e23) — cuartiles, deciles (e25) y mediana son casos particulares de percentil")


def _v_p_por_ciento_debajo():
    for pp in range(1, 100):
        # Anderson: al menos p% ≤ P_p y al menos (100−p)% ≥ P_p (con la holgura de un dato por interpolar)
        v, uno = _percentil(pp), 1 / len(_D)
        prop = np.mean(_D <= v)
        if prop < pp / 100 - uno or np.mean(_D >= v) < 1 - pp / 100 - uno:
            return False, f"el percentil {pp} no deja ~{pp}% por debajo (dio {prop*100:.0f}%)"
    return True, \
        ("por definición, el percentil p deja aproximadamente el p% de los datos por debajo: percentil 10 → "
         "~10% debajo, percentil 90 → ~90% debajo")


def _v_monotono():
    return _percentil(10) < _percentil(50) < _percentil(90), \
        (f"los percentiles CRECEN con p: P10={_percentil(10):.0f} < P50={_percentil(50):.0f} < "
         f"P90={_percentil(90):.0f} — a mayor nivel, mayor el valor")


MODELO = Modelo(
    id="e24", nivel=2,
    nombre="Los percentiles",
    xlabel="puntaje", ylabel="frecuencia relativa",
    parametros=[
        Parametro("p", _P0["p"], 1.0, 99.0, 1.0, "Nivel del percentil p (%)",
                  grupo="descriptiva", definicion="el percentil p es el valor con el p% de los datos por debajo; p=50 es la mediana"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando te dicen 'estás en el percentil 90', ¿qué significa exactamente — y cómo se calcula cualquier corte de los datos?",
        variables=[("Pₚ", "percentil p: valor con el p% de los datos por debajo"),
                   ("p", "el nivel, de 0 a 100"),
                   ("rango percentil", "la inversa: qué % de los datos queda por debajo de un valor dado")],
        derivacion=["P_p: \\quad \\frac{\\#\\{x_i \\leq P_p\\}}{n} \\geq \\frac{p}{100}, \\quad \\frac{\\#\\{x_i \\geq P_p\\}}{n} \\geq 1 - \\frac{p}{100}",
                    "p = 50: \\text{ al menos la mitad a cada lado} \\;\\Rightarrow\\; P_{50} = \\text{mediana} = Q_2",
                    "p = 25,\\, 75: \\quad P_{25} = Q_1, \\quad P_{75} = Q_3",
                    "\\text{lectura inversa (rango percentil de } v): \\quad 100 \\cdot \\frac{\\#\\{x_i < v\\}}{n}"],
        contexto=("Los percentiles son la forma más flexible de ubicar un valor dentro de una distribución. "
                  "El percentil p es el valor por debajo del cual cae el p% de los datos: el percentil 90 "
                  "de estatura es la altura que supera al 90% de las personas; el percentil 25 de ingresos, "
                  "el umbral bajo el cual está el cuarto más pobre. Generalizan los cuartiles (e23): el "
                  "percentil 50 es la mediana, el 25 y el 75 son Q1 y Q3. Admiten dos lecturas. En una "
                  "dirección se fija un nivel y se obtiene un umbral: '¿cuál es el ingreso del percentil "
                  "90?'. En la otra —el RANGO PERCENTIL— se fija un valor y se obtiene su posición "
                  "relativa: '¿en qué percentil quedó mi puntaje?' (en el ejemplo de Anderson y otros, la "
                  "puntuación bruta de 54 corresponde al percentil 70 del examen). En finanzas, el valor en "
                  "riesgo es una medida basada en cuantiles (Koenker): un percentil bajo de los "
                  "rendimientos, por ejemplo el 5, es la pérdida que solo se supera el 5% de las veces. Los "
                  "percentiles describen la POSICIÓN sin suponer ninguna forma de la distribución; su "
                  "límite es que, al ser posicionales, ignoran las magnitudes."),
        autores=("Las obras citadas: Anderson, Sweeney y Williams (2012), para la definición y el examen "
                 "del percentil 70; Spiegel, Schiller y Srinivasan (2009), para el percentil como corte; "
                 "Mendenhall (2010), para la figura; Koenker (2006), para el valor en riesgo."),
        supuestos=[
            "Datos al menos ORDINALES: los percentiles solo requieren ordenar; describen posición, no magnitud.",
            "Con n finito hay convenciones de interpolación (aquí la lineal de numpy); irrelevantes con muchos datos.",
            "El percentil describe posición relativa DENTRO de la muestra: comparar percentiles entre grupos exige que sean comparables (misma variable, misma referencia).",
        ],
        ecuaciones=[
            Ecuacion("\\frac{\\#\\{x_i \\leq P_p\\}}{n} \\geq \\frac{p}{100}, \\quad \\frac{\\#\\{x_i \\geq P_p\\}}{n} \\geq 1 - \\frac{p}{100}", "percentil p",
                     "por lo menos p% de los datos es menor o igual y por lo menos (100 − p)% es mayor o igual",
                     Fuente(896, "90", 124, "El percentil p-ésimo es un valor tal que por lo menos p por ciento", "definición de percentil"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras"),
            Ecuacion("P_{25} = Q_1, \\quad P_{50} = Q_2 = \\mathrm{mediana}, \\quad P_{75} = Q_3", "cuartiles y mediana son percentiles",
                     "un solo concepto para todos los cortes",
                     Fuente(896, "91", 125, "Observe que el percentil 50 coincide con la mediana", "cuartiles y mediana"), "s. n.", relacion="literal")],
        intuicion=("El percentil es la respuesta a '¿dónde me ubico?' sin necesidad "
                   "de saber cuánto valen los demás en términos absolutos: basta con "
                   "cuántos están por debajo. Esa es su magia y su trampa. Su magia: "
                   "hace comparables cosas de escalas distintas (un percentil 90 en "
                   "matemáticas y un percentil 90 en lectura significan lo mismo "
                   "—mejor que el 90%— aunque los puntajes brutos no se parezcan) y "
                   "resiste a los outliers (mover al más alto no cambia tu "
                   "percentil). Su trampa: al medir posición y no magnitud, esconde "
                   "las distancias —aquí, pasar del percentil 50 al 55 son 9 puntos "
                   "(494 a 503) y pasar del 90 al 95 son 43 (590 a 633), porque los "
                   "datos se apiñan en el centro—. La lección para leer datos "
                   "con percentiles: son perfectos para UBICAR y COMPARAR posiciones, "
                   "pero para hablar de CUÁNTO —cuánta desigualdad, cuánta mejora— "
                   "hay que volver a las magnitudes (la razón entre percentiles, "
                   "como el decil 90/10 de e25, o directamente los valores)."),
        equilibrio=("El percentil Pₚ es único (dada la interpolación) y monótono "
                    "creciente en p. Los centrales son robustos como la mediana; los "
                    "extremos dependen de las colas. "
                    "Describe posición, no magnitud; su lectura inversa es el rango "
                    "percentil."),
        limitaciones=[
            "Posicional, no de magnitud: ignora las distancias entre valores; dos datos en el mismo percentil pueden diferir mucho en valor absoluto.",
            "Depende de la muestra de referencia: un percentil solo tiene sentido respecto a una población concreta; comparar percentiles de poblaciones distintas puede engañar.",
            "Interpolación con n pequeño: distintas convenciones (la de numpy aquí; el redondeo de np/100 en Anderson; (n+1)p en Newbold) dan percentiles algo distintos; y con muy pocos datos los extremos son inestables.",
        ],
        evolucion=("Generalizan los cuartiles (e23) y la mediana (e18) a cualquier "
                   "corte, y se especializan en deciles (e25). Son la base del "
                   "valor en riesgo y de las posiciones relativas en un examen. "
                   "La transformación a percentiles (o a rangos) reaparece en las "
                   "pruebas no paramétricas (e116-e119, que trabajan con rangos en "
                   "vez de valores) y en la estandarización robusta. Conectan la "
                   "descriptiva con la idea de distribución que abre la probabilidad "
                   "(sección III)."),
        fuentes=[Fuente(896, "90", 124, "por lo menos p por ciento de las observaciones es menor o igual que",
                        "definición formal del percentil p"),
                 Fuente(9855, "84", 93, "The median would be the 50th percentile",
                        "el percentil como corte del área; la mediana es el 50")],
        graficos=[FuenteGrafica("reproduce", Fuente(723, "77", 101, "para la variable x es un punto en el eje horizontal",
                                           "el percentil como corte del histograma de frecuencia relativa"),
                                "FIGURA 2.14", ejes="valor de x (x) y frecuencia relativa (y)",
                                como="el histograma de frecuencia relativa con la vertical del percentil p (la obra marca el 60)")],
    ),
    escenarios=[
        Escenario("mediana", "el corte central (p = 50)",
                  {"p": 50.0},
                  "el percentil 50 es la mediana: la mitad de los puntajes queda por debajo. Bajar el "
                  "nivel de 90 a 50 mueve el corte al centro de la distribución.",
                  cadena=["p de 90 a 50", "el corte pasa al dato central", "P50 = mediana = Q2",
                          "la mitad de los datos a cada lado"],
                  fuente=Fuente(896, "91", 125, "Observe que el percentil 50 coincide con la mediana", "el percentil 50")),
        Escenario("percentil_70", "el percentil 70 de un examen",
                  {"p": 70.0},
                  "quien está en el percentil 70 obtuvo más que cerca del 70% de los examinados; el puntaje bruto, por sí "
                  "solo, no lo dice.",
                  cadena=["p de 90 a 70", "el corte baja", "cerca del 70% por debajo", "cerca del 30% por encima"],
                  fuente=Fuente(896, "90", 124, "si la puntuación bruta de 54 corresponde al percentil 70", "el examen del percentil 70")),
        Escenario("primer_cuartil", "el primer cuartil (p = 25)",
                  {"p": 25.0},
                  "el percentil 25 es Q1: deja por debajo un cuarto de los puntajes.",
                  cadena=["p de 90 a 25", "el corte pasa a la cola izquierda", "P25 = Q1", "un cuarto por debajo"],
                  fuente=Fuente(896, "91", 125, "El cálculo de los cuartiles Q1 y Q3 requiere el uso de la regla", "el cálculo del percentil 25")),
    ],
    verificaciones=[
        Verificacion("el percentil 50 es la mediana", _v_p50_es_mediana),
        Verificacion("los cuartiles son percentiles (25, 75)", _v_cuartiles_son_percentiles),
        Verificacion("el percentil p deja ~p% de datos por debajo", _v_p_por_ciento_debajo),
        Verificacion("los percentiles crecen con p (monótonos)", _v_monotono),
    ],
    notas="Percentil p = valor con el p% de datos por debajo. Generaliza mediana (P50) y cuartiles (P25=Q1, P75=Q3). Su lectura inversa (rango percentil) dice qué % queda por debajo de un valor. Posición, no magnitud.",
)
