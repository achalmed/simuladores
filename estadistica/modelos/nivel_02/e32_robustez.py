"""simuladores/estadistica/modelos/nivel_02/e32_robustez.py — medidas robustas y detección de atípicos (sección II, temas 32-33).

Qué estadísticos resisten a un valor extremo y
cuáles no. Al mover un dato atípico, la MEDIA y la DESVIACIÓN ESTÁNDAR lo
persiguen sin límite (punto de ruptura 0%), mientras que la MEDIANA (e18) y la
RIC (rango intercuartílico) apenas cambian. El
modelo grafica cómo responde cada medida a la posición del outlier —las no
robustas trepan, las robustas quedan planas— y usa los límites del diagrama de
caja (Q1 − 1,5·RIC y Q3 + 1,5·RIC) para DETECTAR el atípico. La versión interactiva con slider
es demos/robustez_interactiva.py.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_BASE = np.array([4, 5, 5, 6, 6, 6, 7, 7, 8], float)   # 9 datos "normales" (mediana=6)


def _ric(x):
    """Rango intercuartílico Q3 − Q1: la dispersión que los cuartiles protegen del dato extremo."""
    return float(np.subtract(*np.percentile(x, [75, 25])))


def _stats(outlier):
    x = np.append(_BASE, outlier)
    return {"media": float(x.mean()), "mediana": float(np.median(x)),
            "desv": float(x.std()), "ric": _ric(x)}


def _limites(x):
    """Límites del diagrama de caja: Q1 − 1,5·RIC y Q3 + 1,5·RIC; fuera de ellos, atípico."""
    q1, q3 = np.percentile(x, [25, 75])
    return float(q1 - 1.5 * (q3 - q1)), float(q3 + 1.5 * (q3 - q1))


def _atipico(x, dato):
    inf, sup = _limites(x)
    return dato < inf or dato > sup


def _curvas(p):
    o = p["outlier"]
    grid = np.linspace(0, 40, 161)
    m = np.column_stack([np.tile(_BASE, (len(grid), 1)), grid])     # una muestra por fila: los 9 datos y el que se mueve
    media, mediana, desv = m.mean(axis=1), np.median(m, axis=1), m.std(axis=1)
    ric = np.subtract(*np.percentile(m, [75, 25], axis=1))
    return {"lineas": {"media (NO robusta, la persigue)": (grid, media, config.AZUL2),
                       "desv. estándar (NO robusta, trepa)": (grid, desv, config.ROJO),
                       "mediana (robusta, plana)": (grid, mediana, config.DORADO),
                       "RIC (robusto, acotado)": (grid, ric, config.VERDE)},
            "puntos": [(o, _stats(o)["media"], f"outlier = {o:.0f}")],
            "anotacion": (f"al alejar el dato extremo (eje x):\n"
                          f"media y desv. lo PERSIGUEN (ruptura 0%)\n"
                          f"la mediana no se mueve y el RIC apenas")}


def _resultados(p):
    o = p["outlier"]
    s = _stats(o)
    x = np.append(_BASE, o)
    return {"dato extremo (outlier)": o,
            "media": s["media"],
            "mediana": s["mediana"],
            "desviación estándar": s["desv"],
            "RIC (dispersión robusta)": s["ric"],
            "límite inferior (Q1−1.5·RIC)": _limites(x)[0],
            "límite superior (Q3+1.5·RIC)": _limites(x)[1],
            "¿outlier detectado? (fuera de los límites)": 1.0 if _atipico(x, o) else 0.0}


def _ecuaciones_calibradas(p):
    o = p["outlier"]
    s = _stats(o)
    return [f"\\bar x = \\frac{{54 + {o:.0f}}}{{10}} = {s['media']:.1f},\\quad \\mathrm{{mediana}} = \\frac{{6 + 6}}{{2}} = {s['mediana']:.1f}",
            f"\\sigma = \\sqrt{{\\frac{{\\sum (x_i - {s['media']:.1f})^2}}{{10}}}} = {s['desv']:.2f}",
            f"\\mathrm{{RIC}} = Q_3 - Q_1 = {s['ric']:.2f}",
            f"[\\,Q_1 - 1.5\\,\\mathrm{{RIC}},\\; Q_3 + 1.5\\,\\mathrm{{RIC}}\\,] = [{_limites(np.append(_BASE, o))[0]:.1f},\\; {_limites(np.append(_BASE, o))[1]:.1f}]"]


_P0 = {"outlier": 8.0}


def _v_media_persigue():
    lejos, cerca = _stats(38.0)["media"], _stats(8.0)["media"]
    return lejos > cerca + 2.5, \
        (f"la MEDIA persigue al outlier: al moverlo de 8 a 38 sube de {cerca:.1f} a {lejos:.1f} — punto de "
         "ruptura 0%, un solo dato la arrastra sin límite (e17); lo mismo la desviación estándar (e28)")


def _v_mediana_resiste():
    valores = [_stats(v)["mediana"] for v in (0.0, 8.0, 20.0, 40.0)]
    return max(valores) - min(valores) < 1e-9, \
        (f"la MEDIANA no se inmuta: con el outlier en 0, 8, 20 o 40 sigue valiendo {valores[0]:.0f} — punto de "
         "ruptura 50% (e18); a ella solo le importa el LADO del dato, no cuán lejos")


def _v_rupturas():
    """Se corrompen m de 100 datos con valores enormes: hasta dónde aguanta cada medida."""
    x = np.random.default_rng(1).normal(0, 1, 100)
    def arruina(medida, m):
        y = x.copy()
        y[:m] = 1e9
        return abs(medida(y)) > 1e6
    def iqr(y):
        return float(np.subtract(*np.percentile(y, [75, 25])))
    primero = {nom: next(m for m in range(1, 100) if arruina(f, m))
               for nom, f in (("media", np.mean), ("desviación", np.std), ("IQR", iqr), ("mediana", np.median))}
    ok = (primero["media"], primero["desviación"]) == (1, 1) and 25 <= primero["IQR"] <= 26 \
        and 50 <= primero["mediana"] <= 51
    return ok, ("datos de 100 que hay que corromper para arruinar cada medida: "
                + ", ".join(f"{k} {v}" for k, v in primero.items()) + " — ruptura 0%, 0%, 25% y 50%")


def _v_ric_robusto():
    """La tabla de la figura 2.12: al alejar el dato extremo, la mediana y el RIC no cambian; la media y s suben."""
    cerca, lejos = _stats(20.0), _stats(38.0)
    ok = cerca["ric"] == lejos["ric"] and cerca["mediana"] == lejos["mediana"] and lejos["desv"] > 1.8 * cerca["desv"] and lejos["media"] > cerca["media"]
    rango = [_stats(v)["ric"] for v in np.linspace(0, 40, 81)]
    return ok and max(rango) - min(rango) < 1, \
        (f"de 20 a 38: mediana {cerca['mediana']:.0f} y RIC {cerca['ric']:.2f} iguales; desviación de {cerca['desv']:.1f} a {lejos['desv']:.1f}. "
         f"En todo el rango el RIC va de {min(rango):.2f} a {max(rango):.2f}")


def _v_deteccion():
    x_lejos, x_cerca = np.append(_BASE, 38.0), np.append(_BASE, 8.0)
    z = (38.0 - x_lejos.mean()) / x_lejos.std(ddof=1)
    return _atipico(x_lejos, 38.0) and not _atipico(x_cerca, 8.0) and z < 3, \
        (f"los límites del diagrama de caja DETECTAN el atípico: 38 está por encima de {_limites(x_lejos)[1]:.2f} y 8 no pasa de "
         f"{_limites(x_cerca)[1]:.2f}; la regla z > 3 lo pierde (z = {z:.2f}), porque el propio outlier infla la desviación")


MODELO = Modelo(
    id="e32", nivel=2,
    nombre="Medidas robustas y detección de atípicos",
    xlabel="posición del dato extremo (outlier)", ylabel="valor del estadístico",
    parametros=[
        Parametro("outlier", _P0["outlier"], 0.0, 40.0, 1.0, "Posición del dato extremo",
                  grupo="robustez", definicion="al alejarlo, las medidas no robustas lo persiguen; las robustas resisten"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando un dato está claramente fuera de lugar, ¿qué estadísticos siguen siendo confiables — y cómo se detecta ese atípico?",
        variables=[("punto de ruptura", "% de datos que hay que corromper para arruinar la medida"),
                   ("media, desv. estándar", "NO robustas (ruptura 0%: un dato basta)"),
                   ("mediana", "la más robusta (ruptura 50%)"),
                   ("RIC", "robusto, con ruptura 25%: cada cuartil cede con un cuarto de los datos"),
                   ("Q1 − 1.5·RIC, Q3 + 1.5·RIC", "límites del diagrama de caja: fuera de ellos, atípico")],
        derivacion=["\\text{nueve datos fijos (suman 54) y uno que se mueve, } o: \\quad \\bar x = \\frac{54 + o}{10} = 6 + \\frac{o-6}{10}",
                    "\\sigma^2 = \\frac{\\sum (x_i-\\bar x)^2}{10} = 1.2 + 0.09\\,(o-6)^2 \\;\\to\\; \\infty \\text{ si } |o| \\to \\infty",
                    "\\mathrm{mediana} = \\frac{x_{(5)} + x_{(6)}}{2} = \\frac{6+6}{2} = 6 \\;\\text{ para todo } o",
                    "\\mathrm{RIC} = Q_3 - Q_1 \\;\\text{ acotado para todo } o",
                    "\\text{atípico si } x < Q_1 - 1.5\\,\\mathrm{RIC} \\;\\text{ o }\\; x > Q_3 + 1.5\\,\\mathrm{RIC}"],
        contexto=("Este modelo junta lo anterior de la descriptiva bajo una pregunta práctica: ¿qué pasa cuando los "
                  "datos están sucios? Hay errores de tipeo, sensores que fallan, casos genuinamente atípicos, y la "
                  "diferencia entre un análisis honesto y uno engañoso suele estar en cómo se tratan esos valores "
                  "extremos. La herramienta conceptual es el PUNTO DE RUPTURA: la menor fracción de los datos que hay "
                  "que corromper para llevar una medida tan lejos como se quiera. La media y la desviación estándar "
                  "tienen punto de ruptura 0%: un solo dato extremo las arrastra sin límite, porque una suma todos los "
                  "valores y la otra suma los cuadrados de las desviaciones (e17, e28). La mediana (e18) tiene punto de ruptura 50% "
                  "—haría falta corromper la MITAD de los datos— y el rango intercuartílico, 25%. El laboratorio "
                  "lo hace visible: al deslizar un dato cada vez más lejos, la media y la desviación lo persiguen "
                  "mientras la mediana queda plana y el RIC apenas cambia. De ahí sale también cómo DETECTAR un atípico: no con la "
                  "desviación estándar (que el propio outlier ya infló, enmascarándose a sí mismo: con el dato en 38, z"
                  " = 2,83 < 3), sino con los límites del diagrama de caja, que se apoyan en los cuartiles y marcan lo "
                  "que queda a más de 1,5 RIC de la caja. La lección de fondo no es «la mediana es mejor que la media»,"
                  " sino que cada medida tiene su dominio: con datos limpios y normales, la media y la desviación son "
                  "más eficientes; con datos sucios o asimétricos, resumen mejor las robustas. Un buen analista mira "
                  "AMBAS: si coinciden, no hay señal de asimetría; si divergen, hay asimetría o atípicos que "
                  "investigar, nunca que borrar a ciegas."),
        autores=("El punto de ruptura en muestras finitas: Donoho y Huber (1983), según Koenker; la visión moderna de la "
                 "robustez: Tukey, Huber y Hampel (Andrews et al., 1974), según Koenker."),
        supuestos=[
            "El punto de ruptura mide robustez ante contaminación arbitraria: no supone ninguna distribución, es una propiedad del estimador.",
            "Los cuartiles se calculan por interpolación (numpy); otra convención mueve un poco los límites.",
            "Detectar un atípico NO es lo mismo que eliminarlo: la regla señala candidatos a investigar; borrar datos exige justificación sustantiva, no estadística.",
        ],
        ecuaciones=[
            Ecuacion("\\bar x = \\frac{\\sum x_i}{n}", "media", "cambia mucho si se mueve el dato extremo",
                     Fuente(715, "50", 74, "es la suma de los valores de los datos dividida por el número de observaciones", "media"), "(3.2)", relacion="literal"),
            Ecuacion("\\sigma = \\sqrt{\\frac{\\sum (x_i - \\mu)^2}{N}}", "desviación típica",
                     "cambia aún más: eleva la distancia al cuadrado",
                     Fuente(715, "58", 82, "La desviación típica mide la dispersión media en torno a la media", "desviación típica"), "(3.7)", relacion="literal",
                     notacion="los diez datos son la población: N → n y μ → x̄"),
            Ecuacion("\\mathrm{mediana} = x_{((n+1)/2)} \\;\\;(n\\text{ impar}), \\quad \\frac{x_{(n/2)}+x_{(n/2+1)}}{2} \\;\\;(n\\text{ par})", "mediana",
                     "mover el dato extremo no la cambia",
                     Fuente(896, "88", 122, "Para un número par de observaciones, la mediana es el promedio de los dos", "mediana"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras: «el valor de en medio» o el promedio de «los dos valores de en medio»; x₍ᵢ₎ es el i-ésimo dato ordenado"),
            Ecuacion("[\\,Q_1 - 1.5\\,(\\mathrm{IQR}), \\;\\; Q_3 + 1.5\\,(\\mathrm{IQR})\\,]", "límites del diagrama de caja",
                     "lo que queda fuera es un resultado atípico",
                     Fuente(723, "81", 105, "La gráfica de caja usa el IQR para crear", "los límites"), "s. n.", relacion="literal"),
            Ecuacion("\\mathrm{IQR} = Q_3 - Q_1", "rango intercuartílico", "mover el dato extremo apenas lo cambia",
                     Fuente(715, "56", 80, "mide la dispersión que hay en el 50 por ciento central de los", "el RIC"), "(3.4)", relacion="literal")],
        intuicion=("Imagina una foto de grupo en la que se cuela una jirafa: la «estatura promedio» se dispara y el "
                   "número no representa a nadie; para la estatura MEDIANA la jirafa apenas cuenta y el número sigue "
                   "describiendo a las personas. Lo mismo con la dispersión: la desviación estándar ve la jirafa y "
                   "estalla; el RIC apenas la nota. Y para DETECTAR a la jirafa, el truco es no medir su rareza con una "
                   "regla que ella misma deformó: el outlier infla la desviación y así se hace parecer normal; por eso "
                   "se mide con la caja (los cuartiles), que él apenas pudo mover. Lo práctico: reportar media y "
                   "mediana juntas. Si están cerca y la figura es simétrica, usa la media (más eficiente). Si divergen,"
                   " hay algo (asimetría, atípicos, dos poblaciones mezcladas) que entender antes de resumir."),
        equilibrio=("No hay equilibrio: hay una jerarquía de robustez medida por el "
                    "punto de ruptura. Media/desviación: 0% (un outlier las rompe). "
                    "Mediana: 50%; IQR: 25%. Los límites del "
                    "diagrama de caja detectan atípicos sin que estos enmascaren la referencia."),
        limitaciones=[
            "La robustez cuesta eficiencia: con datos limpios y normales, la media y la desviación aprovechan mejor los datos que la mediana y el RIC.",
            "El umbral 1.5·RIC (el del boxplot, e15) es una convención razonable, no una ley: marca candidatos, no veredictos.",
            "Detectar ≠ eliminar: un atípico puede ser un error (corregir/quitar con justificación) o el dato más importante (un fraude, una crisis) — la estadística lo señala, el juicio sustantivo decide.",
        ],
        evolucion=("Reúne lo anterior de la descriptiva: centro (media e17 / mediana "
                   "e18) y dispersión (desviación e28 / RIC) bajo la lente de la "
                   "robustez, y conecta con el boxplot (e15, la regla 1.5·IQR) y los "
                   "cuartiles (e23). La idea de 'no dejar que un dato dicte la "
                   "conclusión' reaparece en la regresión robusta (diagnóstico e148, "
                   "distancia de Cook e151) y en toda la estadística aplicada. Con "
                   "esto queda listo el último paso de la sección II: la regla de "
                   "detección de atípicos (e33)."),
        fuentes=[Fuente(11085, "59", 59, "The median and IQR are called robust statistics because extreme observations have little effect",
                        "medidas robustas frente a la media y la desviación"),
                 Fuente(9802, "269", 286, "the median is much less sensitive to extreme values",
                        "la mediana ante los extremos")],
        graficos=[FuenteGrafica("deriva", Fuente(11085, "59", 59, "The median and IQR are called robust statistics because extreme observations have little effect",
                                           "cómo cambian mediana, RIC, media y s al mover el dato extremo"),
                                "Figure 2.12", ejes="posición del dato extremo (x) y valor de cada estadístico (y)",
                                como="la tabla de la obra llevada a curva continua: media, desviación, mediana y RIC, las cuatro columnas de la tabla, al mover un solo dato",
                                busqueda=[715, 896, 723, 11084, 11085, 9802, 250, 542, 383, 733])],
    ),
    escenarios=[
        Escenario("atipico_bajo", "el dato se va por abajo (outlier = 0)",
                  {"outlier": 0.0},
                  "un dato en 0 tira de la media hacia abajo (5,4 frente a 6,2 de la base) y la mediana "
                  "sigue en 6; el 0 queda por debajo del límite inferior, 2,4: también se detecta. La robustez no distingue lados.",
                  cadena=["dato extremo en 0", "↓ media (5,4) y ↑ desviación (2,1)", "mediana = 6",
                          "0 < Q1 − 1,5·RIC = 2,4: ATÍPICO"],
                  fuente=Fuente(715, "53", 77, "si hay observaciones excepcionalmente pequeñas en los datos, el valor de la media disminuye", "un atípico bajo")),
        Escenario("outlier_lejano", "el dato se aleja (outlier = 38)",
                  {"outlier": 38.0},
                  "al llevar el dato a 38, la media y la desviación lo persiguen "
                  "(de 6,2 a 9,2 y de 1,2 a 9,7) mientras la mediana queda clavada y el RIC apenas cambia: las "
                  "robustas resisten. Y el límite superior del diagrama de caja (9,6) lo detecta.",
                  cadena=["dato extremo en 38 (lejos)", "media de 6,2 a 9,2 y desviación de 1,2 a 9,7 (ruptura 0%)",
                          "la mediana no se mueve y el RIC apenas", "38 > Q3 + 1,5·RIC = 9,6: ATÍPICO detectado"],
                  fuente=Fuente(11085, "59", 59, "move 26.3% → 35%", "el extremo más lejos: mediana y RIC iguales; media y s suben")),
    ],
    verificaciones=[
        Verificacion("media y desviación persiguen al outlier (ruptura 0%)", _v_media_persigue),
        Verificacion("la mediana resiste (ruptura 50%)", _v_mediana_resiste),
        Verificacion("puntos de ruptura: 0% (media, σ), 25% (IQR), 50% (mediana)", _v_rupturas),
        Verificacion("mediana y RIC no cambian al alejar el dato; la desviación, sí (tabla 2.12)", _v_ric_robusto),
        Verificacion("los límites del diagrama de caja detectan el atípico; la regla z > 3, no", _v_deteccion),
    ],
    notas="Robustez = punto de ruptura. Media/desviación: 0% (un outlier las arrastra). Mediana: 50%; RIC: 25% (resisten). Detectar atípicos con los límites del diagrama de caja, no con la desviación (que el outlier ya infló). Vista interactiva: demos/robustez_interactiva.py.",
)
