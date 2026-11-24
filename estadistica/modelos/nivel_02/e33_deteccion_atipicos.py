"""simuladores/estadistica/modelos/nivel_02/e33_deteccion_atipicos.py — detección de valores atípicos (sección II, tema 33).

El cierre de la descriptiva: cómo DECIDIR, con una regla, si un dato es
atípico. La regla estándar es la de Tukey, basada en cuartiles (e23): un dato
es atípico si cae por debajo de Q1 − 1.5·IQR o por encima de Q3 + 1.5·IQR.
Su virtud, frente a la regla ingenua de
"más de 3 desviaciones de la media", es la ROBUSTEZ: mientras menos de un cuarto de los
datos sea atípico, las vallas no dependen de cuán lejos estén. La regla x̄ ± 3s se ENMASCARA:
con k datos iguales y muy lejanos entre n, su puntaje z no pasa de
√(k'/k)·√((n−1)/n)  con k' = n − k,  por lejos que estén; con un solo atípico la
cota es (n−1)/√n, menor que 3 si n ≤ 10. El modelo aleja uno, dos o tres
atípicos de once datos normales y compara las dos vallas. Detectar NO es borrar.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_BASE = np.array([9, 11, 12, 12, 13, 14, 14, 15, 16, 18, 19], float)   # 11 datos "normales"


def _datos(o, m):
    return np.append(_BASE, [float(o)] * int(round(m)))


def _vallas_tukey(x, k=1.5):
    q1, q3 = np.percentile(x, 25), np.percentile(x, 75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def _valla_media(x, k=3.0):
    return float(x.mean() + k * x.std(ddof=1))       # valla superior ingenua x̄ + 3s


def _z_maximo(n, k):
    """Cota del puntaje z = (x−x̄)/s de k datos iguales entre n, cuando se alejan sin límite."""
    return math.sqrt((n - k) / k) * math.sqrt((n - 1) / n)


def _curvas(p):
    o, m = p["outlier"], int(round(p["m"]))
    x = _datos(o, m)
    t, v = _vallas_tukey(x)[1], _valla_media(x)
    return {"lineas": {"diagrama de caja y límites de Tukey": (*F.caja(x, 1.0, 0.6, limites=True), config.AZUL2),
                       "x̄ ± 3s": (np.array([2 * x.mean() - v, 2 * x.mean() - v, np.nan, v, v]),
                                  np.array([0.5, 1.5, np.nan, 0.5, 1.5]), config.ROJO)},
            "puntos": [(o, 1.0, f"{m} dato(s) en {o:.0f}")],
            "anotacion": (f"{m} dato(s) en {o:.0f}: Tukey {t:.1f}, x̄ + 3s {v:.1f}\n"
                          f"Tukey lo detecta: {'SÍ' if o > t else 'no'};  x̄ + 3s: {'SÍ' if o > v else 'NO'}\n"
                          f"z máximo posible de {m} dato(s) entre {11 + m}: {_z_maximo(11 + m, m):.2f}")}


def _resultados(p):
    o, m = p["outlier"], int(round(p["m"]))
    x = _datos(o, m)
    inf, sup = _vallas_tukey(x)
    return {"posición del atípico": float(o),
            "valla inferior Tukey (Q1−1.5·IQR)": inf,
            "valla superior Tukey (Q3+1.5·IQR)": sup,
            "valla superior ingenua (x̄+3s)": _valla_media(x),
            "puntaje z del atípico": float((o - x.mean()) / x.std(ddof=1)),
            "z máximo posible por lejos que esté": _z_maximo(11 + m, m),
            "¿Tukey lo detecta?": 1.0 if o > sup else 0.0,
            "¿x̄+3s lo detecta?": 1.0 if o > _valla_media(x) else 0.0}


def _ecuaciones_calibradas(p):
    o, m = p["outlier"], int(round(p["m"]))
    x = _datos(o, m)
    inf, sup = _vallas_tukey(x)
    return [f"\\text{{atípico si }} x < {inf:.1f}\\ \\text{{o}}\\ x > Q_3 + 1.5\\,\\mathrm{{IQR}} = {sup:.1f}",
            f"\\bar x + 3s = {x.mean():.1f} + 3({x.std(ddof=1):.1f}) = {_valla_media(x):.1f}",
            f"z \\leq \\sqrt{{\\frac{{{11}}}{{{m}}}}}\\sqrt{{\\frac{{{10 + m}}}{{{11 + m}}}}} = {_z_maximo(11 + m, m):.2f}"]


_P0 = {"outlier": 40.0, "m": 1.0}


def _v_tukey_detecta():
    x = _datos(40.0, 1)
    inf, sup = _vallas_tukey(x)
    return 40.0 > sup and _BASE.max() <= sup and _BASE.min() >= inf, \
        (f"la regla de Tukey marca el 40 (valla {sup:.1f}) y ninguno de los 11 datos normales (valla inferior "
         f"{inf:.1f}): es la regla del diagrama de caja (e15)")


def _v_moderado_vs_extremo():
    # con datos normales: P(fuera de 1,5·IQR) = 0,70% y P(fuera de 3·IQR) ≈ 0,0002%
    z75 = 0.6744897501960817
    p15 = math.erfc(z75 * (1 + 2 * 1.5) / math.sqrt(2))
    p30 = math.erfc(z75 * (1 + 2 * 3.0) / math.sqrt(2))
    m = np.random.default_rng(5).normal(size=400000)
    f15 = float(np.mean(np.abs(m) > z75 * 4))
    return abs(p15 - 0.006977) < 1e-5 and abs(f15 - p15) < 4 * math.sqrt(p15 / 400000) and p30 < 3e-6, \
        (f"en una normal, fuera de 1.5·IQR queda el {100 * p15:.2f}% (simulado {100 * f15:.2f}%) y fuera de 3·IQR el "
         f"{100 * p30:.4f}%: cuanto más lejos la valla, menos datos corrientes quedan fuera")


def _v_robusta_vs_media():
    t = [_vallas_tukey(_datos(o, 1))[1] for o in (40.0, 78.0)]
    v = [_valla_media(_datos(o, 1)) for o in (40.0, 78.0)]
    return abs(t[1] - t[0]) < 1e-9 and v[1] - v[0] > 20, \
        (f"al alejar el atípico de 40 a 78 la valla de Tukey no se mueve ({t[0]:.1f}) y la de x̄ + 3s pasa de {v[0]:.1f} "
         f"a {v[1]:.1f}: el propio dato la empuja")


def _v_enmascaramiento():
    # cota algebraica contra el cálculo, y su consecuencia: dos atípicos entre 13 nunca pasan de z = 3
    peor = 0.0
    for m in (1, 2, 3):
        x = _datos(1e7, m)
        peor = max(peor, abs((x[-1] - x.mean()) / x.std(ddof=1) - _z_maximo(11 + m, m)))
    nunca = all(o <= _valla_media(_datos(o, m)) for m in (2, 3) for o in (25, 40, 80, 1e4))
    siempre = all(o > _vallas_tukey(_datos(o, m))[1] for m in (1, 2, 3) for o in (40, 80, 1e4))
    pocos = all((n - 1) / math.sqrt(n) < 3 for n in range(3, 11)) and 10 / math.sqrt(11) > 3
    return peor < 1e-5 and nunca and siempre and pocos, \
        (f"z no pasa de {_z_maximo(12, 1):.2f}, {_z_maximo(13, 2):.2f} y {_z_maximo(14, 3):.2f} con 1, 2 y 3 atípicos: "
         "con dos o más, x̄ + 3s NUNCA los marca (enmascaramiento) y Tukey siempre; y con n ≤ 10 ni siquiera uno")


MODELO = Modelo(
    id="e33", nivel=2,
    nombre="Detección de valores atípicos",
    xlabel="valor", ylabel="diagrama de caja",
    parametros=[
        Parametro("outlier", _P0["outlier"], 18.0, 80.0, 1.0, "Posición del dato atípico", grupo="atípicos",
                  definicion="dónde están los datos extremos; al alejarlos, la valla de Tukey se queda y la de x̄ + 3s se expande"),
        Parametro("m", _P0["m"], 1, 3, 1, "Cuántos datos atípicos", grupo="atípicos", unidad="datos",
                  definicion="cuántos datos hay en esa posición; con dos o más, la regla x̄ + 3s nunca los detecta"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se decide, con una regla, si un dato es 'demasiado raro' — sin que el propio dato raro engañe a la regla?",
        variables=[("Q1, Q3, IQR", "cuartiles y rango intercuartílico (e23)"),
                   ("valla de Tukey", "Q1−1.5·IQR y Q3+1.5·IQR: fuera = atípico"),
                   ("enmascaramiento", "cuando el outlier infla la referencia y se esconde")],
        derivacion=["\\text{vallas de la caja: } [\\,Q_1 - 1.5\\,\\mathrm{IQR},\\; Q_3 + 1.5\\,\\mathrm{IQR}\\,], \\text{ que no dependen de cuán lejos esté el extremo}",
                    "k \\text{ de } n \\text{ datos a una distancia } D \\to \\infty \\text{ de los demás: } \\bar x \\to \\frac{kD}{n}, \\quad x - \\bar x \\to \\frac{n-k}{n}\\,D",
                    "s^2 = \\frac{\\sum (x_i-\\bar x)^2}{n-1} \\to \\frac{k\\,(n-k)}{n\\,(n-1)}\\,D^2",
                    "z = \\frac{x-\\bar x}{s} \\to \\sqrt{\\frac{n-k}{k}}\\,\\sqrt{\\frac{n-1}{n}} \\quad (k = 1:\\; \\frac{n-1}{\\sqrt n} < 3 \\text{ si } n \\leq 10)"],
        contexto=("Detectar valores atípicos es el paso que cierra la descriptiva: un solo dato erróneo o "
                  "extraordinario puede arruinar medias, desviaciones y modelos. La pregunta es cómo decidir, con una "
                  "regla objetiva, qué es «demasiado raro». La regla ingenua, marcar todo lo que esté a más de 3 "
                  "desviaciones de la media (|z| > 3), tiene un defecto que ya asomó en e32: se ENMASCARA. Como la "
                  "media y la desviación NO son robustas, los propios atípicos las arrastran (corren x̄, inflan s) y "
                  "así expanden la valla. Con un solo atípico entre n datos, su z no puede pasar de (n−1)/√n, que es "
                  "menor que 3 si n ≤ 10; con dos o tres juntos la cota baja más (2,25 entre 13 y 1,85 entre 14), y "
                  "quedan adentro por lejos que estén. La solución es basar la detección en estadísticos ROBUSTOS. La "
                  "regla del diagrama de caja, o de Tukey, se construye con cuartiles (e23): un dato es atípico si cae "
                  "por debajo de Q1 − 1.5·IQR o por encima de Q3 + 1.5·IQR. Como los cuartiles describen el 50% "
                  "central, la valla no depende de cuán lejos se vayan unos pocos atípicos, mientras sean menos de un "
                  "cuarto de los datos; agregar uno más sí la corre un poco (de 23,25 a 27 con dos). Es la regla del "
                  "diagrama de caja (boxplot, e15): los bigotes llegan al último dato dentro de 1.5·IQR, y todo lo que "
                  "asoma más allá es un punto marcado. Pero la lección más importante no es una fórmula: detectar un "
                  "atípico NO es borrarlo. Una regla estadística solo señala CANDIDATOS a investigar, y siempre hay que"
                  " buscar sus causas posibles: a veces es un error de tipeo o de sensor que hay que corregir; otras, "
                  "el dato más informativo del conjunto. Borrar atípicos a ciegas para que los datos «queden bonitos» "
                  "es una mala práctica: la regla marca y el juicio decide, y esa decisión exige entender POR QUÉ el "
                  "dato está ahí, no solo que está lejos."),
        autores=("La regla de los límites: el diagrama de caja de Mendenhall y de OpenIntro (el nombre «de Tukey» "
                 "es el usual); la advertencia contra borrar atípicos: Newbold, Carlson y Thorne."),
        supuestos=[
            "La detección se basa en estadísticos ROBUSTOS (cuartiles e IQR) para evitar el enmascaramiento; usar x̄ ± ks es frágil justamente ante lo que busca detectar.",
            "El umbral 1.5·IQR es una convención razonable, no una ley: marca candidatos, no veredictos.",
            "Detectar ≠ eliminar: la regla identifica; la decisión de corregir, mantener o excluir es SUSTANTIVA (por qué está el dato), no estadística.",
        ],
        ecuaciones=[
            Ecuacion("[\\,Q_1 - 1.5\\,(\\mathrm{IQR}), \\;\\; Q_3 + 1.5\\,(\\mathrm{IQR})\\,]", "límites del diagrama de caja",
                     "lo que queda fuera es un resultado atípico",
                     Fuente(723, "81", 105, "La gráfica de caja usa el IQR para crear", "los límites"), "s. n.", relacion="literal"),
            Ecuacion("z = \\frac{x - \\bar x}{s}, \\quad |z| > 3", "la regla de las tres desviaciones",
                     "se toma como atípico un valor a más de tres desviaciones de la media",
                     Fuente(723, "76", 100, "Las observaciones con puntajes z mayores a 3 en valor absoluto se presentan menos del", "la regla de z"), "s. n.", relacion="literal"),
            Ecuacion("z \\leq \\sqrt{\\frac{n-k}{k}}\\,\\sqrt{\\frac{n-1}{n}}", "cota del puntaje z",
                     "con k datos iguales y muy lejanos entre n, su z no pasa de aquí por lejos que estén: por eso x̄ ± 3s los pierde",
                     Fuente(896, "104", 138, "muestra cómo se calcula la puntuación z para cada xi", "el puntaje z"), "(3.9)", relacion="algebra",
                     pasos="de z_i = (x_i − x̄)/s, la (3.9), con k datos a una distancia D enorme de los n − k restantes: x̄ queda a kD/n, la suma de cuadrados tiende a D²·k(n−k)/n, s² = D²·k(n−k)/[n(n−1)] y z → [(n−k)/n]·D/s = √((n−k)/k)·√((n−1)/n)")],
        intuicion=("Detectar atípicos bien es, ante todo, no dejarse engañar por ellos. Si usas la media y la "
                   "desviación para cazar outliers, el outlier, que ya infló la desviación, se sienta dentro de una "
                   "valla que él mismo ensanchó. Por eso las herramientas robustas (mediana, IQR, boxplot) usan "
                   "estadísticos a los que no les importa cuán lejos se fue el dato raro: la valla se queda y lo "
                   "delata. La segunda mitad es de criterio: un atípico es una PREGUNTA, no una respuesta. Cuando la "
                   "regla marca un dato, lo correcto no es borrarlo para que el análisis «funcione», sino ir a mirar "
                   "qué pasó, y documentar lo que se hace con él. Con esto se cierra la estadística descriptiva: "
                   "sabemos describir un conjunto de datos por su centro, su dispersión, su forma y sus rarezas, sin "
                   "que unos pocos valores extremos dicten la conclusión."),
        equilibrio=("Las vallas de Tukey (Q1−1.5IQR, Q3+1.5IQR) son robustas: el "
                    "valor extremo no las mueve por lejos que esté, así que no se enmascara —a diferencia de "
                    "x̄ ± ks, que sí—. La regla detecta; la decisión de qué hacer es "
                    "sustantiva. No hay 'equilibrio': es un criterio de decisión robusto."),
        limitaciones=[
            "Ninguna regla es infalible: 1.5·IQR marca el 0,70% de los datos de una población normal como atípicos (falsos positivos; más en muestras pequeñas) y puede perder atípicos en distribuciones muy sesgadas o multimodales.",
            "Univariada: la regla de Tukey detecta atípicos en UNA variable; un punto puede ser atípico en su COMBINACIÓN de variables sin serlo en ninguna sola (para eso, distancia de Mahalanobis, e188).",
            "Detectar no resuelve: la parte difícil (¿por qué está este dato aquí? ¿corregir, mantener, excluir?) es sustantiva y humana, no estadística.",
        ],
        evolucion=("Cierra la estadística descriptiva y toda la línea robusta "
                   "—mediana (e18), IQR (e23, e32)— con un criterio de decisión "
                   "(las vallas de Tukey), materializando el boxplot (e15). La idea "
                   "de no dejar que un dato secuestre la conclusión reaparece en la "
                   "regresión robusta y el diagnóstico (observaciones influyentes "
                   "e149, distancia de Cook e151, leverage e150) y en la detección "
                   "multivariada (Mahalanobis, e188). Con la sección II completa "
                   "—centro, dispersión, forma y atípicos—, el laboratorio pasa de "
                   "DESCRIBIR datos a razonar sobre el azar que los generó: la "
                   "PROBABILIDAD (sección III)."),
        fuentes=[Fuente(723, "81", 105, "La gráfica de caja usa el IQR para crear",
                        "las vallas Q1 − 1,5·IQR y Q3 + 1,5·IQR"),
                 Fuente(11085, "58", 58, "Any observation lying beyond the whiskers is labeled with a dot",
                        "los bigotes y los atípicos del diagrama de caja"),
                 Fuente(715, "52", 76, "Siempre que hay casos atípicos en los datos, hay que buscar las causas posibles",
                        "detectar no es borrar")],
        graficos=[FuenteGrafica("reproduce", Fuente(723, "81", 105, "Los límites superior e inferior se muestran con líneas interrumpidas en la figura 2.17",
                                           "el diagrama de caja con sus límites y un atípico"),
                                "FIGURA 2.17", ejes="valor (x); la altura no significa nada",
                                como="la caja, los bigotes, los límites a 1,5 RIC y los atípicos con un aspa; se añade la regla x̄ ± 3s para compararla")],
    ),
    escenarios=[
        Escenario("moderado", "un atípico más cercano (30): x̄ + 3s lo pierde",
                  {"outlier": 30.0},
                  "el 30 queda fuera de la valla de Tukey (23,25), pero dentro de x̄ + 3s (31,6; z = 2,71): el dato infló s lo "
                  "justo para esconderse. Entre los dos umbrales, las reglas discrepan.",
                  cadena=["atípico en 30", "infla x̄ y s", "x̄ + 3s = 31,6 queda por encima de 30: NO lo marca",
                          "Tukey sí lo marca"],
                  fuente=Fuente(723, "76", 100, "está cercano lo suficiente para que usted pueda sospechar que x", "un dato extremo entre diez cuyo z no llega a 3")),
        Escenario("extremo", "un solo atípico muy lejano (75): las dos lo detectan",
                  {"outlier": 75.0},
                  "con un único dato en 75 entre 12, z llega a 3,13, casi su máximo posible (3,18): x̄ + 3s lo marca por poco. "
                  "Alejar un solo atípico no lo esconde; lo que lo esconde es tener compañía (o una muestra menor).",
                  cadena=["atípico en 75", "z se acerca a su cota (n−1)/√n = 3,18", "apenas supera 3",
                          "Tukey lo marca con holgura"],
                  fuente=Fuente(723, "76", 100, "Las observaciones con puntajes z mayores a 3 en valor absoluto se presentan menos del", "z mayor que 3")),
        Escenario("enmascarado", "dos atípicos juntos en 75: x̄ + 3s no ve ninguno",
                  {"outlier": 75.0, "m": 2.0},
                  "con dos datos en 75 entre 13, ningún z puede pasar de 2,25: la valla x̄ + 3s se va a "
                  "92,6 y los dos quedan ADENTRO por lejos que estén. Tukey marca los dos.",
                  cadena=["dos atípicos en 75", "inflan x̄ y s a la vez", "z máximo = 2,25 < 3",
                          "x̄ + 3s no los ve: enmascaramiento", "Tukey los detecta"],
                  fuente=Fuente(896, "110", 144, "necesariamente identifican", "las dos reglas no marcan los mismos datos")),
    ],
    verificaciones=[
        Verificacion("la regla de Tukey (1.5·IQR) detecta el atípico", _v_tukey_detecta),
        Verificacion("cuánto marca la valla en una normal: 1.5·IQR y 3·IQR", _v_moderado_vs_extremo),
        Verificacion("la valla de Tukey no se mueve; la de x̄ ± 3s, sí", _v_robusta_vs_media),
        Verificacion("cota de z y enmascaramiento con varios atípicos", _v_enmascaramiento),
    ],
    notas="Detección de atípicos: regla de Tukey (fuera de Q1−1.5·IQR o Q3+1.5·IQR), robusta porque usa cuartiles (no depende de cuán lejos estén unos pocos atípicos). La regla x̄±3s se enmascara: z ≤ (n−1)/√n con un atípico y menos con varios. Es el boxplot (e15). REGLA DE ORO: detectar NO es borrar — investigar por qué.",
)
