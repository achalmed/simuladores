"""simuladores/estadistica/modelos/nivel_02/e23_cuartiles.py — los cuartiles y el rango intercuartílico (sección II, tema 23).

Los cuartiles parten los datos ordenados en CUATRO partes iguales: Q1 (25% por
debajo), Q2 (= la mediana, 50%) y Q3 (75%). Su diferencia, el rango
intercuartílico IQR = Q3 − Q1, mide la dispersión del 50% CENTRAL de los datos
—ignorando las colas—, y por eso es una medida de dispersión ROBUSTA (la prima
de la mediana, e18), inmune a los atípicos. Son la base del diagrama de caja
(e15) y de la regla 1.5·IQR para detectar atípicos (e33). El modelo dibuja los
datos y su diagrama de caja, con Q1/Q2/Q3 y los límites marcados, y deja mover un
dato extremo para ver que el IQR no cambia mientras el rango crece.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_BASE = np.array([2, 4, 5, 6, 6, 7, 8, 9, 11, 13], float)   # 10 datos "normales"


def _con_outlier(o):
    return np.append(_BASE, o)


def _cuartiles(x):
    """Convención de numpy (interpolación lineal): posición 1 + (n−1)p en los datos ordenados."""
    return [float(np.percentile(x, q)) for q in (25, 50, 75)]


def _cuartiles_n1(x):
    """La convención de Newbold y otros textos: posición (n+1)p (interpolando), recortada a [1, n]."""
    x, n = np.sort(x), len(x)
    h = [min(max((n + 1) * q, 1), n) for q in (0.25, 0.5, 0.75)]
    return [float(np.interp(k, np.arange(1, n + 1), x)) for k in h]


def _curvas(p):
    x = np.sort(_con_outlier(p["outlier"]))
    q1, q2, q3 = _cuartiles(x)
    a, b = np.unique(x, return_counts=True)
    alto = np.concatenate([np.arange(1, c + 1) for c in b])          # los datos, apilados como en un gráfico de puntos
    return {"lineas": {"datos": (*F.nube(np.repeat(a, b), 0.12 * alto, 2.2 * (x.max() - x.min())), config.GRIS),
                       "diagrama de caja y límites": (*F.caja(x, 1.15, 0.5, limites=True), config.AZUL2)},
            "puntos": [(q1, 1.40, f"Q1 = {q1:.1f}"), (q2, 0.90, f"Q2 = {q2:.1f}"), (q3, 1.40, f"Q3 = {q3:.1f}")],
            "anotacion": (f"IQR = Q3 − Q1 = {q3:.1f} − {q1:.1f} = {q3-q1:.1f} (dispersión del 50% central)\n"
                          f"rango = {x.max():.0f} − {x.min():.0f} = {x.max()-x.min():.1f} (solo ve los dos extremos)\n"
                          "el IQR es ROBUSTO: ignora las colas")}


def _resultados(p):
    x = _con_outlier(p["outlier"])
    q1, q2, q3 = _cuartiles(x)
    return {"Q1 (primer cuartil, 25%)": q1,
            "Q2 (mediana, 50%)": q2,
            "Q3 (tercer cuartil, 75%)": q3,
            "IQR = Q3 − Q1 (robusto)": q3 - q1,
            "rango = máx − mín (NO robusto)": float(x.max() - x.min()),
            "IQR con la posición (n+1)p (Newbold)": _cuartiles_n1(x)[2] - _cuartiles_n1(x)[0]}


def _ecuaciones_calibradas(p):
    x = _con_outlier(p["outlier"])
    q1, q2, q3 = _cuartiles(x)
    return [f"Q_1 = P_{{25}} = {q1:.1f},\\quad Q_2 = P_{{50}} = {q2:.1f}\\ (\\text{{mediana}}),\\quad Q_3 = P_{{75}} = {q3:.1f}",
            f"\\mathrm{{IQR}} = Q_3 - Q_1 = {q3:.1f} - {q1:.1f} = {q3-q1:.1f}"]


_P0 = {"outlier": 13.0}


def _v_q2_es_mediana():
    x = _con_outlier(13.0)
    q1, q2, q3 = _cuartiles(x)
    return abs(q2 - float(np.median(x))) < 1e-9, \
        (f"Q2 = {q2:.1f} = la mediana (e18): el segundo cuartil es exactamente el valor central, el que deja el "
         "50% a cada lado — los cuartiles generalizan la mediana a cortes de 25%")


def _v_parten_en_cuartos():
    x = _con_outlier(13.0)
    q1, q2, q3 = _cuartiles(x)
    # definición de cuantil: al menos p de los datos ≤ Q y al menos 1−p ≥ Q (Anderson)
    cumple = all(np.mean(x <= q) >= pr - 1 / len(x) and np.mean(x >= q) >= 1 - pr - 1 / len(x)
                 for q, pr in ((q1, 0.25), (q2, 0.5), (q3, 0.75)))
    grande = np.random.default_rng(4).exponential(size=20000)
    cortes = [float(np.mean(grande <= q)) for q in _cuartiles(grande)]
    return cumple and max(abs(c - t) for c, t in zip(cortes, (0.25, 0.5, 0.75))) < 1e-3, \
        (f"los cuartiles parten en cuatro: ~25% de los datos por debajo de Q1 ({q1:.1f}) y ~75% por debajo de "
         f"Q3 ({q3:.1f}) — con 20000 datos los cortes son 25, 50 y 75% hasta la milésima")


def _v_iqr_robusto():
    q1a, _, q3a = _cuartiles(_con_outlier(13.0))
    q1b, _, q3b = _cuartiles(_con_outlier(100.0))
    return abs((q3a - q1a) - (q3b - q1b)) < 1e-9, \
        (f"el IQR es ROBUSTO: llevar el atípico de 13 a 100 NO cambia el IQR (sigue {q3a-q1a:.1f}) — mide el 50% "
         "central e ignora las colas, como la mediana (e18); el rango, en cambio, se dispara")


def _v_iqr_menor_que_rango():
    x = _con_outlier(100.0)
    q1, q2, q3 = _cuartiles(x)
    return (q3 - q1) < (x.max() - x.min()), \
        (f"con un atípico, el IQR ({q3-q1:.1f}) es muchísimo menor que el rango ({x.max()-x.min():.0f}): el IQR "
         "describe la dispersión típica; el rango, la máxima — y el rango se lo come el outlier")


def _v_convenciones():
    # ejemplo de Newbold (25 tiempos de espera): posición (n+1)p = 6,5 y 19,5
    a, b = _cuartiles_n1(np.arange(1, 26)), _cuartiles(np.arange(1, 26))
    gr = np.random.default_rng(6).normal(size=5000)
    dif = max(abs(u - v) for u, v in zip(_cuartiles(gr), _cuartiles_n1(gr)))
    return abs(a[0] - 6.5) < 1e-12 and abs(a[2] - 19.5) < 1e-12 and abs(b[0] - 7) < 1e-12 and dif < 0.002, \
        (f"hay varias convenciones: con 25 datos Q1 está en la posición {a[0]:.1f} según (n+1)p y en la {b[0]:.0f} según "
         f"la interpolación de numpy; con 5000 datos la diferencia máxima es {dif:.4f}")


MODELO = Modelo(
    id="e23", nivel=2,
    nombre="Los cuartiles y el rango intercuartílico",
    xlabel="valor", ylabel="datos apilados y diagrama de caja",
    parametros=[
        Parametro("outlier", _P0["outlier"], 5.0, 100.0, 1.0, "Valor del dato extremo",
                  grupo="descriptiva", definicion="al alejarlo, el IQR (50% central) no se mueve; el rango sí"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se mide la dispersión de los datos sin que un atípico la arruine — y qué es el 50% central?",
        variables=[("Q1, Q2, Q3", "primer cuartil (25%), mediana (50%), tercer cuartil (75%)"),
                   ("IQR", "rango intercuartílico = Q3 − Q1, dispersión del 50% central"),
                   ("límites", "Q1 − 1,5·IQR y Q3 + 1,5·IQR: fuera de ellos, un dato es atípico")],
        derivacion=["Q_1 = P_{25}, \\quad Q_2 = P_{50} = \\text{mediana}, \\quad Q_3 = P_{75}",
                    "\\text{posición de } P_{100p} \\text{ en los datos ordenados: } 1 + (n-1)\\,p \\quad (n = 11: \\text{ 3,5, 6 y 8,5})",
                    "\\mathrm{IQR} = Q_3 - Q_1",
                    "\\text{un dato mayor que los de las posiciones 8 y 9 no cambia } Q_1,\\, Q_2 \\text{ ni } Q_3 \\Rightarrow \\text{tampoco el IQR}"],
        contexto=("Los cuartiles responden a la misma necesidad que la mediana —describir los datos sin que "
                  "los extremos manden— con más resolución: en lugar de dos mitades, cuatro cuartos. Q1 "
                  "deja el 25% de los datos por debajo; Q2 es la mediana (50%); Q3, el 75%. Su diferencia, "
                  "el rango intercuartílico IQR = Q3 − Q1, mide la extensión del 50% CENTRAL de los datos "
                  "—del primer al tercer cuartil— e ignora las colas. Eso lo hace ROBUSTO: es a la "
                  "dispersión lo que la mediana es al centro. Mientras el rango (máximo − mínimo) y la "
                  "desviación estándar (e27) crecen con un solo atípico, el IQR no cambia: puedes llevar el "
                  "dato más alto tan lejos como quieras y sigue igual. Los cuartiles son, además, la "
                  "materia prima del DIAGRAMA DE CAJA (e15) —la caja va de Q1 a Q3, con la mediana adentro, "
                  "y los bigotes llegan al último dato dentro de los límites— y de la regla para detectar "
                  "atípicos (e33): un dato se señala si cae por debajo de Q1 − 1,5·IQR o por encima de Q3 + "
                  "1,5·IQR. Al reportar la dispersión de datos que podrían tener extremos (ingresos, "
                  "tiempos, precios), el IQR describe lo típico; el rango, solo los extremos."),
        autores=("Las obras citadas: Anderson, Sweeney y Williams (2012), para los cuartiles y el diagrama "
                 "de caja; Newbold, Carlson y Thorne (2008), para el RIC y la posición (n+1)p; Diez, "
                 "Çetinkaya-Rundel y Barr (2019), para su robustez."),
        supuestos=[
            "Datos al menos ORDINALES: los cuartiles solo requieren ordenar (como la mediana), no distancias.",
            "Hay varias convenciones: aquí, la de numpy (posición 1 + (n−1)p, interpolación lineal); Newbold y otros textos usan la posición (n+1)p, que da cuartiles más separados con n pequeño. Las diferencias desaparecen con n grande.",
            "El IQR describe el 50% central; NO informa de las colas (para eso están el rango, e26, o los percentiles extremos, e24) — es robusto justamente porque las ignora.",
        ],
        ecuaciones=[
            Ecuacion("Q_1,\\; Q_2,\\; Q_3: \\;\\; \\text{percentiles } 25,\\; 50,\\; 75", "los tres cuartiles",
                     "dividen los datos ordenados en cuatro partes; Q2 es la mediana",
                     Fuente(896, "91", 125, "Q2 segundo cuartil, o percentil 50 (también la mediana)", "definición de cuartiles"), "s. n.", relacion="literal"),
            Ecuacion("\\mathrm{RIC} = Q_3 - Q_1", "rango intercuartílico", "la dispersión del 50% central",
                     Fuente(715, "56", 80, "mide la dispersión que hay en el 50 por ciento central de los datos", "definición"), "(3.4)", relacion="literal",
                     notacion="RIC → IQR")],
        intuicion=("La imagen es la de repartir a los datos ordenados en cuatro "
                   "filas del mismo tamaño: los cuartiles son las tres líneas que "
                   "las separan, y el IQR es el ancho de las dos filas del medio. "
                   "Ese 'ancho del medio' es una idea poderosa: describe cómo de "
                   "dispersos están los datos TÍPICOS, sin dejarse impresionar por "
                   "el más rico, el más lento o el más caro. Por eso, cuando quieres "
                   "saber si dos grupos son parecidos, comparar sus cajas (Q1, "
                   "mediana, Q3) dice mucho más que comparar sus promedios: revela "
                   "el centro, la dispersión y la asimetría de un vistazo, y aguanta "
                   "los outliers. La regla 1.5·IQR es la formalización de "
                   "'¿qué tan lejos es demasiado lejos?': un dato a más de una vez y "
                   "media el ancho de la caja fuera de ella es, estadísticamente, "
                   "sospechoso —candidato a investigar (e33)—. Toda la caja de "
                   "herramientas robusta —mediana, IQR (e32), boxplot— comparte "
                   "el mismo espíritu: mirar la forma antes de calcular un número, y usar "
                   "estadísticos que la realidad sucia no pueda engañar."),
        equilibrio=("Los cuartiles son únicos (dada una convención de "
                    "interpolación); Q2 = mediana. El IQR = Q3 − Q1 es robusto "
                    "(punto de ruptura 25%): inmune a los atípicos de las colas, a "
                    "diferencia del rango (e26) y la desviación (e27). Es la "
                    "dispersión del 50% central."),
        limitaciones=[
            "El IQR ignora las colas por diseño: es su fuerza (robustez) y su límite (no dice nada de los extremos, que a veces son lo importante — un fraude, una crisis).",
            "Convención de interpolación: con muestras muy pequeñas, distintos métodos dan cuartiles algo distintos; irrelevante con n grande.",
            "Menos tratable algebraicamente que la desviación estándar: los cuartiles no tienen fórmulas suaves, lo que complica su teoría de muestreo (aunque hay resultados robustos).",
        ],
        evolucion=("Generalizan la mediana (e18) a cortes de 25% y dan la dispersión "
                   "robusta (IQR), complemento del rango (e26, no robusto) y la "
                   "desviación (e27, no robusta). Se extienden a percentiles (e24) y "
                   "deciles (e25). Son la base del diagrama de caja (e15) y de la "
                   "regla 1.5·IQR para detectar atípicos (e33), cerrando el arco de "
                   "la estadística robusta con la mediana (e18) y las medidas robustas (e32)."),
        fuentes=[Fuente(715, "56", 80, "mide la dispersión que hay en el 50 por ciento central de los datos",
                        "definición del RIC y posición (n+1)p de los cuartiles"),
                 Fuente(896, "91", 125, "Q2 segundo cuartil, o percentil 50 (también la mediana)",
                        "Q1, Q2, Q3 como percentiles 25, 50 y 75")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "110", 144, "Se traza una línea vertical en el cuadro donde se ubica la mediana",
                                           "cómo se construye el diagrama de caja"),
                                "FIGURA 3.5", ejes="valor (x); la altura no significa nada",
                                como="la caja de Q1 a Q3, la mediana, los bigotes, los límites a 1,5 RIC y las observaciones atípicas, con los datos apilados debajo")],
    ),
    escenarios=[
        Escenario("dato_central", "el dato móvil cae en el centro (7)",
                  {"outlier": 7.0},
                  "si el undécimo dato vale 7 en vez de 13, queda en el grueso: Q3 baja y el IQR "
                  "se estrecha, pero el rango no cambia (lo fijan 2 y 13). El IQR responde a "
                  "dónde están los datos del medio; el rango, solo a los dos extremos.",
                  cadena=["dato móvil de 13 a 7", "un dato más en el 50% central", "↓Q3 y ↓IQR",
                          "el rango sigue en 11"],
                  fuente=Fuente(11085, "59", 59, "are only sensitive to numbers near", "el RIC responde a los datos cercanos a Q1 y Q3")),
        Escenario("mas_alla", "el dato móvil algo más lejos (20)",
                  {"outlier": 20.0},
                  "al pasar de 13 a 20 los cuartiles no se mueven: el dato ya estaba por encima de Q3. "
                  "Solo crece el rango, de 11 a 18.",
                  cadena=["dato móvil de 13 a 20", "sigue por encima de Q3", "Q1, Q2, Q3 iguales",
                          "rango: de 11 a 18"],
                  fuente=Fuente(11085, "59", 59, "What would happen to these summary statistics if the observation at 26.3%", "mover el extremo más lejos no cambia mediana ni RIC")),
        Escenario("con_outlier", "dato extremo lejano (100)",
                  {"outlier": 100.0},
                  "al llevar el dato a 100, el rango se dispara a 98 pero el IQR no "
                  "se mueve: el 50% central sigue igual. El IQR describe la "
                  "dispersión típica; el rango, solo los extremos.",
                  cadena=["dato extremo en 100 (lejano)", "el rango salta a 98 (lo fija el outlier)",
                          "pero el IQR no cambia (ignora las colas)", "el IQR es la dispersión robusta"],
                  fuente=Fuente(11085, "59", 59, "moving the most extreme value generally has little influence on these statistics", "el RIC es robusto")),
    ],
    verificaciones=[
        Verificacion("Q2 es la mediana (los cuartiles la generalizan)", _v_q2_es_mediana),
        Verificacion("los cuartiles parten los datos en cuartos (25%/75%)", _v_parten_en_cuartos),
        Verificacion("el IQR es robusto (el atípico no lo mueve)", _v_iqr_robusto),
        Verificacion("con atípico, IQR ≪ rango", _v_iqr_menor_que_rango),
        Verificacion("las convenciones difieren con n pequeño y coinciden con n grande", _v_convenciones),
    ],
    notas="Cuartiles Q1/Q2/Q3 parten los datos en cuartos (Q2=mediana). IQR=Q3−Q1 = dispersión ROBUSTA del 50% central (ignora colas), a diferencia del rango (e26) y la desviación (e27). Base del boxplot (e15) y de la regla 1.5·IQR para atípicos (e33).",
)
