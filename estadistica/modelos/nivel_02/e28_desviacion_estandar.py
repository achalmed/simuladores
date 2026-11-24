"""simuladores/estadistica/modelos/nivel_02/e28_desviacion_estandar.py — la desviación estándar en uso (sección II, tema 28).

Si e27 construyó la varianza y la desviación, este modelo muestra para QUÉ
sirve la desviación en la práctica: es la "unidad de medida" natural de la
dispersión. Dos usos centrales. (1) La REGLA EMPÍRICA: en una distribución
aproximadamente normal, ~68% de los datos caen a ±1σ de la media, ~95% a ±2σ y
~99.7% a ±3σ —la regla 68-95-99.7—. (2) El PUNTAJE Z (estandarización): z =
(x−μ)/σ expresa cada dato en "número de desviaciones respecto a la media",
haciendo comparables variables de escalas distintas. El modelo deja mover k y
ver qué proporción cae dentro de ±kσ, contra la cota universal de Chebyshev.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

_DATOS = np.random.default_rng(8).normal(0.0, 1.0, 100000)   # muestra normal, para contrastar en las verificaciones


def _dentro(k):
    return 2 * D.cdf_normal(k) - 1                   # P(|Z| ≤ k), exacta


def _chebyshev(k):
    return max(0.0, 1.0 - 1.0 / k ** 2) if k >= 1 else 0.0


def _densidad_normal(x):
    return np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)


def _curvas(p):
    k = p["k"]
    xs = np.linspace(-4, 4, 400)
    ys = _densidad_normal(xs)
    dentro = _dentro(k)
    return {"lineas": {"densidad normal": (xs, ys, config.AZUL2),
                       "±1σ, ±2σ y ±3σ": (*F.verticales([-3, -2, -1, 1, 2, 3], [0.40, 0.30, 0.27, 0.27, 0.30, 0.40]), config.GRIS),
                       f"banda ±{k:.1f}σ": (*F.verticales([-k, k], [_densidad_normal(k)] * 2), config.ROJO)},
            "puntos": [(-k, _densidad_normal(-k), f"−{k:.1f}σ"), (k, _densidad_normal(k), f"+{k:.1f}σ")],
            "anotacion": (f"dentro de ±{k:.1f}σ cae el {dentro*100:.1f}% de los datos\n"
                          f"regla empírica (normal): ±1σ→68%, ±2σ→95%, ±3σ→99.7%\n"
                          f"Chebyshev (cualquier distribución): al menos {_chebyshev(k)*100:.0f}%")}


def _resultados(p):
    k = p["k"]
    return {"k (número de desviaciones)": float(k),
            "proporción dentro de ±kσ (normal)": _dentro(k),
            "cota de Chebyshev (cualquier dist.)": _chebyshev(k),
            "dentro de ±1σ (regla: 68%)": _dentro(1),
            "dentro de ±2σ (regla: 95%)": _dentro(2),
            "dentro de ±3σ (regla: 99.7%)": _dentro(3)}


def _ecuaciones_calibradas(p):
    k = p["k"]
    return [f"z = \\frac{{x-\\mu}}{{\\sigma}}\\ \\text{{(desviaciones respecto a la media)}};\\ \\pm{k:.1f}\\sigma \\to {_dentro(k)*100:.1f}\\%",
            f"\\text{{regla empírica}}: \\pm 1\\sigma{{\\to}}68\\%,\\ \\pm 2\\sigma{{\\to}}95\\%,\\ \\pm 3\\sigma{{\\to}}99.7\\%",
            (f"100\\left[1 - \\frac{{1}}{{{k:.1f}^2}}\\right] = {_chebyshev(k)*100:.1f}\\%\\ \\text{{(Chebyshev, cualquier población)}}" if k > 1
             else f"k = {k:.1f} \\leq 1:\\ \\text{{Chebyshev no garantiza nada}}")]


_P0 = {"k": 1.0}


def _v_regla_empirica():
    ok = all(abs(_dentro(k) - v) < 5e-5 for k, v in ((1, 0.6827), (2, 0.9545), (3, 0.9973)))
    for k in (1, 2, 3):                               # y la frecuencia de 100000 datos, a 4 errores estándar
        ee = np.sqrt(_dentro(k) * (1 - _dentro(k)) / len(_DATOS))
        ok = ok and abs(float(np.mean(np.abs(_DATOS) <= k)) - _dentro(k)) < 4 * ee
    return ok, \
        (f"la REGLA EMPÍRICA 68-95-99.7 en una normal: ±1σ contiene {_dentro(1)*100:.0f}%, ±2σ {_dentro(2)*100:.0f}%, "
         f"±3σ {_dentro(3)*100:.1f}% — por eso la desviación es la 'regla de medir' de la dispersión")


def _v_z_estandariza():
    z = (_DATOS - _DATOS.mean()) / _DATOS.std()
    return abs(z.mean()) < 1e-6 and abs(z.std() - 1.0) < 1e-6, \
        (f"estandarizar z=(x−μ)/σ da media 0 y desviación 1 (dio media {z.mean():.0e}, desv {z.std():.3f}): "
         "convierte cualquier variable a 'número de desviaciones', haciendo comparables cosas de escalas distintas (notas, alturas, precios)")


def _v_chebyshev():
    # para CUALQUIER distribución, al menos 1−1/k² cae dentro de ±kσ; la normal supera esa cota
    ok = all(_dentro(k) >= _chebyshev(k) - 1e-9 for k in (1.5, 2, 3))
    # y en una población muy sesgada (exponencial): P(|X−1| ≤ k) = 1 − e^{−(1+k)} para k ≥ 1
    ok = ok and all(1 - np.exp(-(1 + k)) >= _chebyshev(k) for k in np.linspace(1, 6, 51))
    # la cota se alcanza (Rincón, ejercicio): P(X = ±2) = 1/8 cada uno y P(X = 0) = 3/4 tiene σ = 1 y P(|X| < 2) = 3/4
    x, pr = np.array([-2.0, 0.0, 2.0]), np.array([0.125, 0.75, 0.125])
    ok = ok and abs(np.sum(pr * x ** 2) - 1) < 1e-12 and abs(pr[np.abs(x) < 2].sum() - _chebyshev(2)) < 1e-12
    return ok, \
        (f"cota de Chebyshev (sin suponer normalidad): al menos 1−1/k² dentro de ±kσ — a ±2σ, ≥75% en CUALQUIER "
         f"distribución (la normal da {_dentro(2)*100:.0f}%, más ajustado). La desviación acota la dispersión siempre")


def _v_unidades():
    c = 5.0
    return abs(float((c * _DATOS).std()) - c * float(_DATOS.std())) < 1e-6, \
        (f"la desviación está en las UNIDADES de los datos (escalar por c la multiplica por |c|): por eso —y no "
         "la varianza, en unidades²— es comparable con la media y sirve como unidad de medida (la regla empírica)")


MODELO = Modelo(
    id="e28", nivel=2,
    nombre="La desviación estándar en uso: regla empírica y puntaje z",
    xlabel="desviaciones respecto a la media  (x en unidades de σ)", ylabel="densidad",
    parametros=[
        Parametro("k", _P0["k"], 0.5, 3.5, 0.1, "Número de desviaciones ±kσ",
                  grupo="descriptiva", definicion="cuántas desviaciones alrededor de la media; ±1σ→68%, ±2σ→95%, ±3σ→99.7% (normal)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si te dicen que un dato está 'a 2 desviaciones de la media', ¿qué tan raro es? ¿Y cómo comparo cosas de escalas distintas?",
        variables=[("σ", "la desviación estándar: la 'unidad de medida' de la dispersión"),
                   ("z = (x−μ)/σ", "puntaje z: cuántas desviaciones separan a x de la media"),
                   ("±kσ", "banda de k desviaciones alrededor de la media")],
        derivacion=["z_i = \\frac{x_i-\\bar x}{s} \\;\\Rightarrow\\; \\sum z_i = 0, \\quad \\frac{\\sum z_i^2}{n-1} = 1 \\quad (\\text{media } 0, \\text{ desviación } 1)",
                    "|x-\\mu| < k\\sigma \\;\\Leftrightarrow\\; |z| < k",
                    "\\text{normal: } P(|z| < 1)\\approx 0.68,\\; P(|z| < 2)\\approx 0.95,\\; P(|z| < 3)\\approx 0.997",
                    "\\text{cualquier población, } k > 1: \\; \\text{al menos } 100\\,[1 - 1/k^2]\\,\\% \\text{ con } |z| < k"],
        contexto=("La desviación estándar no es solo un número que resume la "
                  "dispersión (eso lo hizo e27): es la UNIDAD DE MEDIDA natural con "
                  "la que se juzga cuán lejos está un dato de lo normal, y este "
                  "modelo muestra sus dos usos que aparecen en todas partes. El "
                  "primero es la REGLA EMPÍRICA, o regla 68-95-99.7: en una "
                  "distribución aproximadamente normal, alrededor del 68% de los datos "
                  "caen a menos de una desviación estándar de la media, el 95% a "
                  "menos de dos, y el 99.7% a menos de tres. Esto convierte a σ en "
                  "una regla graduada: un dato a 1σ es común, a 2σ es notable (solo "
                  "5% está más lejos) y a 3σ es raro (0.3%). El segundo uso es la "
                  "ESTANDARIZACIÓN o puntaje z: z = (x − μ)/σ expresa cada dato como "
                  "el número de desviaciones que lo separan de la media, sin "
                  "unidades. Su poder es hacer COMPARABLES cosas incomparables: un "
                  "puntaje z permite decir si estuviste mejor en el examen de "
                  "matemáticas (donde sacaste 80 sobre media 60, desv 10, z=+2) o en "
                  "el de lenguaje (85 sobre media 82, desv 5, z=+0.6) —en "
                  "matemáticas, mucho mejor—, aunque las escalas brutas no se "
                  "parezcan. Es la operación que subyace a los tests "
                  "estandarizados, a la normalización de datos en machine learning "
                  "(e227) y a toda la inferencia (los estadísticos de prueba son "
                  "puntajes z, e106). Y para los escépticos de la normalidad, la "
                  "COTA DE CHEBYSHEV da una garantía universal, sin suponer forma "
                  "alguna: en CUALQUIER distribución, al menos 1 − 1/k² de los datos "
                  "caen dentro de ±kσ, con k > 1 (al menos 75% a ±2σ, 89% a ±3σ) —más floja que "
                  "la regla empírica, pero siempre cierta—. En ambos casos, la "
                  "desviación estándar es la vara: sin ella, 'lejos de la media' no "
                  "significa nada."),
        autores=("Las obras citadas: Anderson, Sweeney y Williams (2012), para el valor z y la figura; "
                 "Blitzstein y Hwang (2019), para la regla 68-95-99,7; Newbold, Carlson y Thorne (2008), "
                 "para el teorema de Chebychev (la desigualdad es de 1867, según Knight, 2002)."),
        supuestos=[
            "La REGLA EMPÍRICA (68-95-99.7) supone distribución aproximadamente NORMAL; en distribuciones muy sesgadas o de colas pesadas no aplica (ahí vale la cota de Chebyshev, universal pero más floja).",
            "El puntaje z usa la media y la desviación, así que hereda su NO robustez: un outlier infla σ y distorsiona los z (la versión robusta usa los cuartiles, e32).",
            "Estandarizar hace comparables las POSICIONES relativas dentro de cada distribución, no las magnitudes absolutas.",
        ],
        ecuaciones=[
            Ecuacion("z_i = \\frac{x_i - \\bar x}{s}", "puntaje z", "cuántas desviaciones separan un dato de la media",
                     Fuente(896, "104", 138, "puede interpretarse como el número de desviaciones estándar que", "valor z"), "(3.9)", relacion="literal",
                     notacion="x̄, s → μ, σ en una población"),
            Ecuacion("P(|X-\\mu| < \\sigma) \\approx 0.68, \\;\\; P(|X-\\mu| < 2\\sigma) \\approx 0.95, \\;\\; P(|X-\\mu| < 3\\sigma) \\approx 0.997", "regla empírica",
                     "en una normal, la desviación gradúa la rareza",
                     Fuente(9802, "236", 253, "The 68-95-99.7% rule tells us that these probabilities are what the name suggests", "regla 68-95-99,7"), "Theorem 5.4.5", relacion="literal"),
            Ecuacion("100\\left[1 - \\frac{1}{k^2}\\right]\\%", "teorema de Chebyshev",
                     "al menos ese porcentaje está a menos de k desviaciones en cualquier población, con k > 1",
                     Fuente(715, "59", 83, "donde k es el número de desviaciones típicas", "teorema de Chebyshev"), "(3.9)", relacion="literal")],
        intuicion=("La desviación estándar es la que le da sentido a la palabra "
                   "'raro'. Sin ella, saber que alguien mide 190 cm o ganó 200 no "
                   "dice nada —¿es mucho? ¿poco?—; con ella, saber que está a 2.5 "
                   "desviaciones por encima de la media en una normal lo dice todo: está en el 0,6% superior. "
                   "Esa es la magia de estandarizar: traduce cualquier medida a un "
                   "idioma común —'desviaciones respecto a lo normal'— en el que "
                   "todo es comparable. Un jugador de básquet muy alto y un jugador "
                   "de fútbol muy rápido pueden compararse por su z: quién es más "
                   "excepcional en su disciplina. La regla 68-95-99.7 es la tabla de "
                   "conversión mental que todo estadístico lleva puesta: 1σ, "
                   "normalito; 2σ, ceja levantada; 3σ, esto merece explicación. Y la cota de Chebyshev es la red de "
                   "seguridad para cuando no puedes suponer normalidad: aunque no "
                   "sepas nada de la forma, la desviación te garantiza que la mayoría "
                   "de los datos no puede estar muy lejos de la media —matemáticamente, "
                   "no por fe—. Toda la inferencia estadística que viene después "
                   "(pruebas de hipótesis, intervalos) es, en el fondo, aplicar esta "
                   "idea: medir qué tan lejos está lo observado de lo esperado, en "
                   "unidades de desviación (el error estándar, e89)."),
        equilibrio=("La desviación estándar es la escala de la dispersión: en una "
                    "normal, ±1/2/3σ contienen 68/95/99.7%; en cualquier "
                    "distribución, ±kσ contiene al menos 1−1/k² (Chebyshev). El "
                    "puntaje z estandariza a media 0 y desviación 1. No 'converge' a "
                    "otra cosa: es la unidad de medida de lo típico."),
        limitaciones=[
            "La regla 68-95-99.7 SOLO vale para distribuciones ~normales: con sesgo o colas pesadas engaña (ahí, Chebyshev, universal pero flojo).",
            "No robusta: el puntaje z usa μ y σ, que un outlier distorsiona (infla σ y aplasta los z) — la detección robusta usa los cuartiles (e32).",
            "Estandarizar borra las unidades y las magnitudes: dos datos con el mismo z pueden ser muy distintos en valor absoluto; el z habla de posición relativa, no de cantidad.",
        ],
        evolucion=("Pone en uso la desviación de e27 como unidad de medida (regla "
                   "empírica) y herramienta de comparación (puntaje z), apoyándose "
                   "en la normal (e58), la forma a la que tienden las medias "
                   "muestrales (el TCL, e67). El coeficiente de variación (e29) lleva "
                   "esta idea a la dispersión RELATIVA. La estandarización es la base "
                   "de la inferencia (los estadísticos de prueba son puntajes z, "
                   "e106) y del preprocesamiento en machine learning (e227)."),
        fuentes=[Fuente(715, "60", 84, "puede aplicarse a cualquier población",
                        "el teorema de Chebyshev y la regla empírica"),
                 Fuente(896, "104", 138, "puede interpretarse como el número de desviaciones estándar que",
                        "el valor z como posición relativa")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "241", 275, "Áreas bajo la curva de cualquier distribución normal",
                                           "68,3, 95,4 y 99,7%"),
                                "FIGURA 6.4", ejes="x en desviaciones desde µ (x) y densidad (y)",
                                como="la curva normal con las verticales en ±1, ±2 y ±3 desviaciones; se añade la banda ±k del parámetro")],
    ),
    escenarios=[
        Escenario("sigma_y_media", "±1,5σ: la garantía de Chebyshev",
                  {"k": 1.5},
                  "para ±1,5σ Chebyshev garantiza el 55,6% en cualquier población; en la normal está el 86,6%. "
                  "La garantía es válida siempre y, por eso mismo, floja.",
                  cadena=["ensanchar la banda a ±1,5σ", "Chebyshev: al menos 1 − 1/2,25 = 55,6%",
                          "normal: 86,6%", "suponer la forma mejora la cota"],
                  fuente=Fuente(715, "60", 84, "al menos el 55,6 por ciento de los salarios debe encontrarse dentro de", "Chebyshev con k = 1,5")),
        Escenario("tres_sigma", "±3σ: casi todo (99,7%)",
                  {"k": 3.0},
                  "fuera de ±3σ queda el 0,27%: 3 de cada 1000 datos normales. Chebyshev, sin suponer la "
                  "forma, solo garantiza el 88,9%: la diferencia es lo que se gana con el supuesto de normalidad.",
                  cadena=["ensanchar la banda a ±3σ", "en una normal contiene el 99,7%",
                          "Chebyshev garantiza el 88,9%", "fuera: raro (0,27%)"],
                  fuente=Fuente(715, "60", 84, "Casi todas las observaciones se encuentran en el intervalo", "±3σ")),
        Escenario("dos_sigma", "±2σ: el umbral de 'notable' (95%)",
                  {"k": 2.0},
                  "±2σ contiene ~95%: solo el 5% de los datos está más lejos. Un "
                  "dato a más de 2σ es 'notable' —el umbral clásico de significancia "
                  "(e101)—, y a 3σ ya es raro (0.3%).",
                  cadena=["mirar la banda ±2σ", "contiene ~95% (solo 5% más lejos)",
                          "un dato a >2σ es notable (raro)", "el umbral de la significancia estadística (e101)"],
                  fuente=Fuente(723, "76", 100, "se presentan menos del 5% del tiempo y son consideradas un tanto improbables", "±2σ")),
    ],
    verificaciones=[
        Verificacion("regla empírica 68-95-99.7 (normal)", _v_regla_empirica),
        Verificacion("el puntaje z estandariza (media 0, desviación 1)", _v_z_estandariza),
        Verificacion("cota de Chebyshev: ≥1−1/k² en cualquier distribución", _v_chebyshev),
        Verificacion("la desviación está en las unidades de los datos", _v_unidades),
    ],
    notas="La desviación es la 'vara' de la dispersión. Regla empírica (normal): ±1σ→68%, ±2σ→95%, ±3σ→99.7%. Puntaje z=(x−μ)/σ estandariza (media 0, desv 1) y hace comparables escalas distintas. Chebyshev: ≥1−1/k² dentro de ±kσ en CUALQUIER distribución. No robusta (usa μ, σ).",
)
