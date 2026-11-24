"""simuladores/estadistica/modelos/nivel_03/e34_experimentos_aleatorios.py — experimentos aleatorios (sección III, tema 34).

La puerta de entrada a la probabilidad. Un experimento aleatorio es aquel cuyo
resultado individual NO se puede predecir (lanzar una moneda, un dado), pero
cuyo comportamiento COLECTIVO, al repetirlo muchas veces, es sorprendentemente
estable y predecible. Esa es la paradoja fundadora de la probabilidad: del
desorden de cada tirada emerge un orden en el agregado. El modelo lanza una
moneda (posiblemente sesgada) miles de veces y muestra cómo la frecuencia
relativa —caótica al principio— se estabiliza en la probabilidad verdadera. Es
la intuición que la sección V (ley de los grandes números, e64) formalizará.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N = 2000                                            # número de lanzamientos
_RNG_SEMILLA = 12


def _trayectoria(p):
    """Frecuencia relativa acumulada de 'cara' a lo largo de N lanzamientos."""
    rng = np.random.default_rng(_RNG_SEMILLA)
    caras = (rng.random(_N) < p).astype(float)
    return np.cumsum(caras) / np.arange(1, _N + 1)


def _curvas(p):
    prob = p["p"]
    frec = _trayectoria(prob)
    n = np.arange(1, _N + 1)
    return {"lineas": {"frecuencia relativa de cara (acumulada)": (n, frec, config.AZUL2),
                       f"probabilidad verdadera = {prob:.2f}": (n, np.full(_N, prob), config.ROJO)},
            "puntos": [(10, frec[9], f"n=10: {frec[9]:.2f} (errático)"),
                       (_N, frec[-1], f"n={_N}: {frec[-1]:.3f} (≈{prob:.2f})")],
            "anotacion": (f"una moneda con P(cara) = {prob:.2f}, lanzada {_N} veces\n"
                          f"cada lanzamiento es impredecible, pero la frecuencia se ESTABILIZA en {prob:.2f}\n"
                          "del azar individual emerge un patrón colectivo (→ ley de los grandes números, e64)")}


def _resultados(p):
    prob = p["p"]
    frec = _trayectoria(prob)
    return {"probabilidad verdadera P(cara)": prob,
            "frecuencia tras 10 lanzamientos": float(frec[9]),
            "frecuencia tras 100 lanzamientos": float(frec[99]),
            "frecuencia tras 2000 lanzamientos": float(frec[-1]),
            "error a los 10 (|frec − p|)": float(abs(frec[9] - prob)),
            "error a los 2000 (|frec − p|)": float(abs(frec[-1] - prob))}


def _ecuaciones_calibradas(p):
    prob = p["p"]
    frec = _trayectoria(prob)
    return [f"P(\\text{{cara}}) = \\lim_{{n \\to \\infty}} \\frac{{n(\\text{{cara}})}}{{n}} = {prob:.2f}",
            f"\\bar X_{{10}} = \\frac{{{10 * frec[9]:.0f}}}{{10}} = {frec[9]:.2f},\\quad \\bar X_{{{_N}}} = \\frac{{{_N * frec[-1]:.0f}}}{{{_N}}} = {frec[-1]:.4f}"]


_P0 = {"p": 0.5}


def _v_estabiliza_en_p():
    prob = 0.5
    frec = _trayectoria(prob)
    return abs(frec[-1] - prob) < 4 * np.sqrt(prob * (1 - prob) / _N), \
        (f"la frecuencia relativa se ESTABILIZA en la probabilidad verdadera: tras {_N} lanzamientos de una "
         f"moneda justa da {frec[-1]:.3f} ≈ 0.50 — del azar de cada tirada emerge un patrón colectivo estable")


def _v_corto_plazo_erratico():
    # sin memoria: P(cara | cinco caras seguidas) = P(cara); el exceso de caras no se compensa, se diluye
    x = np.random.default_rng(21).random(400000) < 0.5
    c = np.cumsum(np.insert(x.astype(int), 0, 0))
    racha = (c[5:-1] - c[:-6]) == 5                    # los cinco anteriores fueron cara
    tras = x[5:][racha]
    return abs(tras.mean() - 0.5) < 4 * 0.5 / np.sqrt(len(tras)), \
        (f"tras cinco caras seguidas ({len(tras)} veces en 400000 lanzamientos) la siguiente es cara el "
         f"{100 * tras.mean():.1f}%: creer que 'toca' sello es una FALACIA (e68)")


def _v_error_decrece():
    # la tasa es sobre el error cuadrático medio, no sobre UNA corrida: RMS = √(p(1−p)/n)
    prob, n = 0.5, np.array([10, 100, 1000])
    caras = np.random.default_rng(22).binomial(n, prob, size=(20000, 3)) / n
    rms = np.sqrt(np.mean((caras - prob) ** 2, axis=0))
    teo = np.sqrt(prob * (1 - prob) / n)
    tol = 4 / np.sqrt(2 * 20000)
    return bool(np.all(np.abs(rms / teo - 1) < tol)), \
        (f"el error típico cae como 1/√n: en 20000 repeticiones es {rms[0]:.3f} (n=10), {rms[1]:.3f} (n=100) y "
         f"{rms[2]:.4f} (n=1000), igual a √(p(1−p)/n); una corrida suelta puede alejarse antes de acercarse (e64)")


def _v_sesgada_converge_a_su_p():
    prob = 0.8
    frec = _trayectoria(prob)
    return abs(frec[-1] - prob) < 4 * np.sqrt(prob * (1 - prob) / _N), \
        (f"con una moneda SESGADA (P(cara)=0.8), la frecuencia converge a 0.8 ({frec[-1]:.3f}), no a 0.5: la "
         "estabilización es hacia la probabilidad VERDADERA, sea cual sea — el experimento revela su propia ley")


MODELO = Modelo(
    id="e34", nivel=3,
    nombre="Experimentos aleatorios",
    xlabel="número de lanzamientos  n", ylabel="frecuencia relativa de cara",
    parametros=[
        Parametro("p", _P0["p"], 0.1, 0.9, 0.05, "Probabilidad verdadera de cara",
                  grupo="probabilidad", definicion="la moneda puede estar sesgada; la frecuencia converge a este valor, no siempre a 0.5"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="No puedo predecir un lanzamiento de moneda, pero puedo predecir 10.000 con precisión. ¿Cómo emerge orden del azar?",
        variables=[("experimento aleatorio", "proceso de resultado individual impredecible"),
                   ("frecuencia relativa", "# de éxitos / # de intentos"),
                   ("P(A)", "probabilidad: el valor al que la frecuencia se estabiliza")],
        derivacion=["\\text{un ensayo: resultado impredecible (cara o sello)}",
                    "n \\text{ ensayos: } X_i = 1 \\text{ si sale cara, } 0 \\text{ si no} \\;\\Rightarrow\\; \\frac{n(A)}{n} = \\bar X_n",
                    "\\bar X_n \\to p \\quad (n \\to \\infty)",
                    "\\mathrm{Var}(\\bar X_n) = \\frac{p(1-p)}{n} \\;\\Rightarrow\\; \\text{error típico } \\sqrt{p(1-p)/n}"],
        contexto=("La probabilidad nace de una observación que parece "
                  "contradictoria: hay fenómenos cuyo resultado individual es "
                  "completamente impredecible pero cuyo comportamiento agregado es "
                  "regular. No puedes saber si la próxima moneda "
                  "caerá cara o sello —si pudieras, no sería aleatorio—, y sin "
                  "embargo puedes afirmar con enorme confianza que en un millón de "
                  "lanzamientos habrá cerca de medio millón de caras. Un experimento "
                  "ALEATORIO es precisamente eso: un proceso que se puede repetir en "
                  "condiciones similares, cuyo resultado particular no está "
                  "determinado, pero cuyos resultados posibles se conocen y cuya "
                  "distribución de largo plazo es estable. Lanzar una moneda, tirar "
                  "un dado, extraer una carta, medir cuántos clientes llegan en una "
                  "hora, observar si un paciente responde a un tratamiento: todos "
                  "son experimentos aleatorios. La probabilidad es la disciplina que "
                  "estudia esa regularidad oculta en el azar. El modelo lo hace "
                  "visible con el ejemplo más simple, la moneda: al graficar la "
                  "frecuencia relativa de caras a medida que se acumulan los "
                  "lanzamientos, se ve el fenómeno central —al principio la "
                  "frecuencia salta de forma errática (con 10 lanzamientos puede dar "
                  "0.3 o 0.7), pero conforme n crece, se va calmando y "
                  "converge hacia la probabilidad verdadera—. Esta convergencia de "
                  "la frecuencia hacia la probabilidad es la intuición que funda "
                  "la estadística: es lo que permite estimar "
                  "probabilidades desconocidas repitiendo experimentos (la "
                  "definición frecuentista, e38), lo que la ley de los grandes "
                  "números formaliza (e64), y lo que hace que las muestras "
                  "'representen' a las poblaciones (e02). Y trae una advertencia "
                  "crucial: la estabilidad es de LARGO plazo. A corto plazo el azar "
                  "es errático, y creer que 'tras cinco caras seguidas toca "
                  "sello' —la falacia del jugador, e68— es malentender cómo "
                  "funciona: la moneda no tiene memoria, cada lanzamiento es "
                  "independiente (e41), y la ley de los grandes números no 'corrige' "
                  "los desvíos: los diluye con muchos ensayos más."),
        autores=("La probabilidad como estudio del azar regular: de los juegos de "
                 "azar (Cardano, siglo XVI; Pascal y Fermat, 1654) a los axiomas de "
                 "Kolmogórov (1933): la historia, en Rincón."),
        supuestos=[
            "El experimento es REPETIBLE en condiciones esencialmente iguales y sus ensayos son INDEPENDIENTES (e41): la moneda no tiene memoria.",
            "El resultado individual es impredecible pero el conjunto de resultados posibles (el espacio muestral, e35) se conoce.",
            "La regularidad es de LARGO plazo: a corto plazo la frecuencia es errática; la estabilización requiere muchas repeticiones.",
        ],
        ecuaciones=[
            Ecuacion("P(A) = \\lim_{n \\to \\infty} \\frac{n(A)}{n}", "probabilidad frecuentista",
                     "el valor al que se estabiliza la frecuencia relativa",
                     Fuente(383, "28", 34, "el número de ocurrencias de un evento A en n", "definición 1.4"), "Definición 1.4", relacion="literal"),
            Ecuacion("\\bar X_n \\to p", "ley de los grandes números para la moneda",
                     "la fracción de caras converge en probabilidad a p",
                     Fuente(250, "76", 92, "According to the law of large numbers, X n converges to p in probability", "el ejemplo 5.7"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras: «X̄ₙ converges to p in probability»")],
        intuicion=("El azar tiene leyes, y no hay contradicción: la predictibilidad no está en el evento individual "
                   "sino en el AGREGADO. Es lo que permite que existan las casas de apuestas, las aseguradoras (no "
                   "saben si TÚ tendrás un accidente, pero estiman cuántos de sus asegurados lo tendrán) y las "
                   "encuestas (no saben cómo votarás tú, pero estiman el resultado con una muestra). La trampa mental "
                   "que hay que desarmar es la falacia del jugador (e68): creer que el azar «se acuerda» y «compensa». "
                   "No lo hace. Si salieron diez caras seguidas, la probabilidad de cara en la próxima sigue siendo "
                   "0.5: la moneda no tiene memoria. La frecuencia converge a 0.5 no porque los sellos se apuren para "
                   "emparejar, sino porque diez caras de más se vuelven insignificantes cuando el denominador llega a "
                   "millones. Que la estabilidad es asintótica y sin memoria es el primer paso para pensar con "
                   "probabilidad."),
        equilibrio=("No hay equilibrio que resolver: hay convergencia. La frecuencia "
                    "relativa de un experimento aleatorio se estabiliza en su "
                    "probabilidad verdadera conforme crece el número de ensayos "
                    "independientes, sea cual sea esa probabilidad (0.5 para una "
                    "moneda justa, otra para una sesgada). La estabilidad es de largo "
                    "plazo; el corto plazo es errático."),
        limitaciones=[
            "La regularidad exige repetibilidad e independencia: experimentos que cambian las condiciones o cuyos ensayos se influyen (contagio, por ejemplo) no convergen tan limpiamente.",
            "Es una intuición, no una demostración: que la frecuencia converge se prueba en la ley de los grandes números (e64), bajo supuestos precisos.",
            "No dice NADA del corto plazo: la frecuencia con pocos ensayos es engañosa, y confundir el largo con el corto plazo es la raíz de la falacia del jugador y de sobreinterpretar muestras pequeñas.",
        ],
        evolucion=("Abre la probabilidad estableciendo su objeto —el azar regular— y "
                   "su intuición central —la frecuencia converge a la probabilidad—. "
                   "De aquí se despliega la maquinaria: el espacio muestral (e35) y "
                   "los eventos (e36) formalizan los resultados; las definiciones "
                   "clásica (e37) y frecuentista (e38) dan valor a P; la convergencia "
                   "que aquí se ve se prueba en la ley de los grandes números (e64) y "
                   "se refina en el teorema central del límite (e67). La "
                   "independencia (e41) y la advertencia contra la falacia del "
                   "jugador quedan planteadas."),
        fuentes=[Fuente(383, "3", 9, "el resultado que se observa no siempre es el mismo y tampoco es predecible",
                        "definición de experimento aleatorio"),
                 Fuente(383, "29", 35, "eventualmente el cociente parece estabilizarse en un cierto valor",
                        "la frecuencia relativa se estabiliza"),
                 Fuente(9802, "469", 486, "past tosses are swamped by the infinitely many tosses that are yet to come",
                        "la moneda no tiene memoria: los desvíos se diluyen")],
        graficos=[FuenteGrafica("reproduce", Fuente(383, "29", 35, "eventualmente el cociente parece estabilizarse en un cierto valor",
                                           "la frecuencia relativa al crecer n"),
                                "Figura 1.10", ejes="número de ensayos n (x) y cociente n(A)/n (y)",
                                como="la frecuencia relativa acumulada de una senda y la horizontal de la probabilidad")],
    ),
    escenarios=[
        Escenario("evento_raro", "evento poco probable (p = 0.1)",
                  {"p": 0.1},
                  "con p = 0.1 la frecuencia converge a 0.1 y oscila menos en puntos "
                  "(la desviación es √(0.09/n), no √(0.25/n)), pero más en proporción: "
                  "con pocos ensayos puede no salir ni una vez (aquí, 0 de 10; a los 2000, 0,0995).",
                  cadena=["p de 0.5 a 0.1", "menos varianza por ensayo (0.09 frente a 0.25)",
                          "la frecuencia se estabiliza en 0.1", "el error relativo es mayor: lo raro exige más ensayos"],
                  fuente=Fuente(250, "76", 92, "Consider flipping a coin for which the probability of heads is p", "la moneda con cualquier p")),
        Escenario("moneda_sesgada", "moneda sesgada (p = 0.8)",
                  {"p": 0.8},
                  "con una moneda cargada (80% caras), la frecuencia converge a 0.8 (0,8015 a los 2000), "
                  "no a 0.5: la estabilización es hacia la probabilidad VERDADERA, "
                  "sea cual sea. Repetir el experimento revela su ley oculta — la "
                  "base de estimar probabilidades desconocidas (e38).",
                  cadena=["moneda sesgada P(cara)=0.8", "cada lanzamiento sigue impredecible",
                          "la frecuencia converge a 0.8 (no a 0.5)", "el experimento revela su probabilidad verdadera"],
                  fuente=Fuente(250, "76", 92, "According to the law of large numbers, X n converges to p in probability", "converge a p, sea cual sea")),
    ],
    verificaciones=[
        Verificacion("la frecuencia se estabiliza en la probabilidad verdadera", _v_estabiliza_en_p),
        Verificacion("la moneda no tiene memoria (falacia del jugador, e68)", _v_corto_plazo_erratico),
        Verificacion("el error típico decrece como 1/√n", _v_error_decrece),
        Verificacion("una moneda sesgada converge a SU probabilidad", _v_sesgada_converge_a_su_p),
    ],
    notas="Experimento aleatorio: resultado individual impredecible, comportamiento colectivo estable. La frecuencia relativa converge a la probabilidad verdadera (base de e38 y de la LGN, e64). Estabilidad de LARGO plazo: el corto plazo es errático, y creer que 'toca' compensar es la falacia del jugador (moneda sin memoria, e41).",
)
