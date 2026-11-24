"""simuladores/estadistica/modelos/nivel_03/e37_probabilidad_clasica.py — la probabilidad clásica (sección III, tema 37).

La primera definición de probabilidad (la clásica, o de Laplace): cuando todos los resultados
del espacio muestral (e35) son IGUALMENTE probables, la probabilidad de un
evento es el cociente casos favorables / casos totales. Simple, pero exige dos
condiciones fuertes: Ω finito y equiprobabilidad. Su aplicación estrella —y una
de las más contraintuitivas de toda la estadística— es la PARADOJA DEL
CUMPLEAÑOS: basta con 23 personas para que la probabilidad de que dos compartan
cumpleaños supere el 50%. El modelo la calcula (contando, vía complemento) y la
contrasta con simulación, mostrando que la intuición humana es pésima para la
probabilidad de coincidencias.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _p_comparten(n):
    """P(al menos dos de n personas comparten cumpleaños) — clásica, vía complemento."""
    n = int(n)
    if n > 365:
        return 1.0
    p_distintos = 1.0
    for i in range(n):
        p_distintos *= (365 - i) / 365
    return 1.0 - p_distintos


def _p_simulada(n, reps=20000, semilla=2024):
    b = np.sort(np.random.default_rng(semilla).integers(0, 365, size=(reps, int(n)), dtype=np.int16), axis=1)
    return float((b[:, 1:] == b[:, :-1]).any(axis=1).mean())


def _curvas(p):
    n = int(p["n"])
    ns = np.arange(1, 61)
    ps = np.array([_p_comparten(k) for k in ns])
    return {"lineas": {"P(dos comparten cumpleaños)": (ns, ps, config.AZUL2),
                       "umbral 50%": (np.array([1, 60]), np.array([0.5, 0.5]), config.GRIS)},
            "puntos": [(23, _p_comparten(23), f"n=23 → {_p_comparten(23)*100:.0f}% (¡>50%!)"),
                       (n, _p_comparten(n), f"n={n} → {_p_comparten(n)*100:.0f}%")],
            "anotacion": (f"P = casos favorables / casos totales (todos equiprobables)\n"
                          f"con {n} personas: P(coincidencia) = {_p_comparten(n)*100:.1f}%\n"
                          "basta con 23 para pasar el 50%: la intuición se equivoca con coincidencias")}


def _resultados(p):
    n = int(p["n"])
    return {"número de personas n": float(n),
            "P(al menos dos comparten) — clásica": _p_comparten(n),
            "P — simulada (frecuentista, e38)": _p_simulada(n),
            "P(23 personas) — la paradoja": _p_comparten(23),
            "P(57 personas) — casi seguro": _p_comparten(57),
            "P(todos distintos) = 1 − P(comparten)": 1 - _p_comparten(n)}


def _ecuaciones_calibradas(p):
    n = int(p["n"])
    num = "365 \\cdot 364" + ("" if n == 2 else f" \\cdots {366 - n}")
    return [f"P(\\text{{sin coincidencia}}) = \\frac{{{num}}}{{365^{{{n}}}}} = {1 - _p_comparten(n):.3f}",
            f"P(\\text{{al menos una}}) = 1 - {1 - _p_comparten(n):.3f} = {_p_comparten(n):.3f}"]


_P0 = {"n": 23}


def _v_favorable_sobre_total():
    # contar de verdad: la baraja entera y las 6³ tiradas de tres dados con alguna coincidencia
    from itertools import product
    baraja = [(v, p) for v in range(1, 14) for p in ("corazón", "diamante", "trébol", "pica")]
    corazon = sum(p == "corazón" for _v, p in baraja) / len(baraja)
    as_ = sum(v == 1 for v, _p in baraja) / len(baraja)
    repite = sum(len(set(w)) < 3 for w in product(range(6), repeat=3)) / 6 ** 3
    return abs(corazon - 1 / 4) < 1e-12 and abs(as_ - 1 / 13) < 1e-12 and abs(repite - (1 - 5 / 6 * 4 / 6)) < 1e-12, \
        ("probabilidad clásica = casos favorables / casos totales: P(corazón) = 13/52 = 1/4, P(as) = 4/52 = 1/13. "
         "Cuando todos los resultados son equiprobables, basta CONTAR; y con tres dados, P(alguna cara repetida) = 1 − 5/6·4/6 = 4/9 = 0,444")


def _v_paradoja_23():
    tabla = {15: 0.253, 22: 0.476, 23: 0.507, 40: 0.891, 50: 0.970, 70: 0.999}   # Larsen y Marx, tabla 2.7.1
    return _p_comparten(23) > 0.5 > _p_comparten(22) and all(abs(_p_comparten(k) - v) < 6e-4 for k, v in tabla.items()), \
        (f"la PARADOJA DEL CUMPLEAÑOS: con solo 23 personas, P(dos comparten cumpleaños) = {_p_comparten(23)*100:.1f}% "
         "> 50% — contraintuitivo (hay 253 PARES posibles entre 23 personas, muchas más ocasiones de coincidir de las que uno imagina); coincide con la tabla 2.7.1 de Larsen y Marx")


def _v_casi_seguro_57():
    return _p_comparten(57) > 0.99, \
        (f"con 57 personas la coincidencia es casi segura ({_p_comparten(57)*100:.1f}%): la probabilidad crece "
         "rapidísimo porque el número de PARES crece con n² — la intuición lineal falla ante lo cuadrático")


def _v_clasica_coincide_frecuentista():
    n = 23
    return abs(_p_comparten(n) - _p_simulada(n)) < 4 * 0.5 / np.sqrt(20000), \
        (f"la probabilidad CLÁSICA (contando: {_p_comparten(n)*100:.1f}%) coincide con la FRECUENTISTA (simulando "
         f"20000 grupos: {_p_simulada(n)*100:.1f}%): contar los casos y repetir el experimento dan lo mismo (e38) — dos caras de la probabilidad")


MODELO = Modelo(
    id="e37", nivel=3,
    nombre="La probabilidad clásica (paradoja del cumpleaños)",
    xlabel="número de personas  n", ylabel="P(dos comparten cumpleaños)",
    parametros=[
        Parametro("n", _P0["n"], 2, 60, 1, "Número de personas",
                  grupo="probabilidad", definicion="P(coincidencia) cruza el 50% en n=23 y pasa del 99% en n=57"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuántas personas hacen falta para que sea más probable que no que dos compartan cumpleaños? (Sorpresa: 23.)",
        variables=[("casos favorables", "resultados en los que ocurre el evento"),
                   ("casos totales", "todos los resultados posibles (|Ω|, e35)"),
                   ("P(A)", "favorables / totales, si todos son equiprobables")],
        derivacion=["\\text{si todos los resultados son equiprobables:}",
                    "P(A) = \\frac{|A|}{|\\Omega|} = \\frac{\\text{casos favorables}}{\\text{casos totales}}",
                    "\\text{cumpleaños: } |\\Omega| = 365^n, \\quad |\\text{todos distintos}| = 365 \\cdot 364 \\cdots (365-n+1)",
                    "P(\\text{todos distintos}) = \\frac{365 \\cdot 364 \\cdots (365-n+1)}{365^n} = \\prod_{i=0}^{n-1}\\frac{365-i}{365}",
                    "P(\\text{coincidencia}) = 1 - P(\\text{todos distintos}) \\;(\\text{complemento, e36})"],
        contexto=("La probabilidad clásica es la primera definición que se formuló: si un experimento tiene un número "
                  "finito de resultados y todos son igualmente probables, la probabilidad de un evento es el cociente "
                  "entre los casos FAVORABLES (los que cumplen el evento) y los casos TOTALES (todos los del espacio "
                  "muestral). Sacar un corazón de una baraja: 13 favorables sobre 52 totales, 1/4. Sacar par con un "
                  "dado: 3 sobre 6, 1/2. Su virtud es que reduce la probabilidad a CONTAR; su limitación, que exige "
                  "equiprobabilidad (una condición que hay que justificar) y un espacio finito. Pero aun dentro de sus "
                  "límites esconde resultados que desafían la intuición, y el más famoso es la PARADOJA DEL CUMPLEAÑOS:"
                  " ¿cuántas personas hacen falta en una sala para que sea más probable que no que al menos dos "
                  "compartan cumpleaños? La intuición dice «muchísimas»: hay 365 días. La respuesta es 23: la "
                  "probabilidad ya supera el 50% (50,7%), y con 57 es casi segura (99,0%). El cálculo combina la "
                  "probabilidad clásica con el complemento (e36): en vez de contar las maneras en que puede haber una "
                  "coincidencia, se calcula la probabilidad de que TODOS tengan cumpleaños distintos (el primero "
                  "cualquiera, 365/365; el segundo distinto, 364/365; el tercero, 363/365…) y se resta de 1. La razón "
                  "de que 23 baste es que lo que importa no es el número de PERSONAS sino el de PARES, y entre 23 "
                  "personas hay 253: 253 oportunidades de coincidir. La intuición piensa linealmente (23 frente a 365) "
                  "cuando los pares crecen con n²."),
        autores=("La definición clásica: Cardano, según Larsen y Marx; Laplace, cuyo nombre también lleva, la estableció de "
                 "manera sistemática, según Rincón."),
        supuestos=[
            "TODOS los resultados del espacio muestral son EQUIPROBABLES: es la condición central de la definición clásica; sin ella, contar no da la probabilidad (hay que usar la frecuentista, e38).",
            "El espacio muestral es FINITO: la definición clásica no aplica a resultados continuos (infinitos), donde cada punto tiene probabilidad 0.",
            "En el cumpleaños se supone que los 365 días son igualmente probables y las personas independientes (aproximación razonable; los nacimientos reales tienen estacionalidad, que solo puede aumentar la probabilidad de coincidir).",
        ],
        ecuaciones=[
            Ecuacion("P(A) = \\frac{|A|}{|\\Omega|}", "probabilidad clásica",
                     "casos del evento entre casos totales, si todos tienen el mismo peso",
                     Fuente(383, "18", 24, "presupone que todos los elementos de Ω son igualmente probables", "definición 1.2"), "Definición 1.2", relacion="literal",
                     notacion="#A, #Ω → |A|, |Ω|"),
            Ecuacion("P(\\text{sin coincidencia}) = \\frac{365 \\cdot 364 \\cdots (365-k+1)}{365^k}", "cumpleaños distintos",
                     "un muestreo sin reposición de los 365 días",
                     Fuente(9802, "13", 30, "This amounts to sampling the 365 days of the year without replacement", "todos distintos"), "s. n.", relacion="literal",
                     notacion="k → n"),
            Ecuacion("P(\\text{al menos una}) = 1 - \\frac{365 \\cdot 364 \\cdots (365-k+1)}{365^k}", "el complemento",
                     "es más fácil contar lo contrario",
                     Fuente(9802, "13", 30, "and the probability of at least one birthday match is", "coincidencia"), "s. n.", relacion="literal",
                     notacion="k → n")],
        intuicion=("Cuando el terreno es equiprobable, la probabilidad es combinatoria: contar bien. Y la paradoja del "
                   "cumpleaños enseña que la intuición para las coincidencias falla porque cuenta mal el número de "
                   "oportunidades. En una sala de 23 hay 253 pares; con suficientes oportunidades, una coincidencia que"
                   " en un caso concreto es improbable ocurre a menudo en alguno. Confundir «improbable en un caso» con"
                   " «improbable en alguno» lleva a sobreinterpretar patrones en los datos (las pruebas múltiples y el "
                   "p-hacking, e103). La lección: no te impresiones por una coincidencia sin preguntarte primero "
                   "cuántas oportunidades hubo de que ocurriera alguna."),
        equilibrio=("La probabilidad clásica P=favorable/total requiere Ω finito y "
                    "equiprobable. En el cumpleaños, P(coincidencia) pasa de 0,5 en n = 23 y de 0,99 en n = 57; la "
                    "aproximación de Poisson, 1 − e^(−n(n−1)/730), muestra que depende del número de pares. Coincide con la "
                    "frecuentista (e38) al simular. No hay 'equilibrio': es conteo "
                    "sobre un espacio equiprobable."),
        limitaciones=[
            "Exige EQUIPROBABILIDAD: si los resultados no son igualmente probables (un dado cargado, una ruleta sesgada), contar da la respuesta equivocada — hay que estimar por frecuencia (e38).",
            "Solo para espacios FINITOS: no aplica a variables continuas (infinitos resultados), donde se usan densidades (e47).",
            "Contar puede ser durísimo: en problemas grandes, el número de casos favorables/totales exige combinatoria avanzada, y a veces solo la simulación (e38, Monte Carlo, e176) resuelve.",
        ],
        evolucion=("Da la primera definición operativa de probabilidad (favorable/"
                   "total sobre Ω, e35), usando complemento y operaciones de eventos "
                   "(e36). Su límite —exigir equiprobabilidad— motiva la definición "
                   "FRECUENTISTA (e38), que estima P repitiendo el experimento; ambas "
                   "coinciden cuando aplican (verificado por simulación). La paradoja "
                   "del cumpleaños ilustra por qué conviene el "
                   "escepticismo ante las coincidencias. El conteo combinatorio que "
                   "exige es la base de las distribuciones discretas (binomial, e50)."),
        fuentes=[Fuente(9802, "13", 30, "for which the probability of a match exceeds 0.5 is k = 23",
                        "el problema del cumpleaños por complemento, 23 y 57"),
                 Fuente(383, "18", 24, "presupone que todos los elementos de Ω son igualmente probables",
                        "definición de probabilidad clásica y su supuesto"),
                 Fuente(542, "94", 105, "as we will see, is strongly contrary to our intuition",
                        "el problema del cumpleaños y la intuición")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "13", 30, "This probability first exceeds 0.5 when k = 23",
                                           "la probabilidad de coincidencia según k"),
                                "FIGURE 1.5", ejes="número de personas k (x) y probabilidad de coincidencia (y)",
                                como="la curva 1 − 365·364···(365−k+1)/365^k y la horizontal de 0,5")],
    ),
    escenarios=[
        Escenario("quince", "un grupo pequeño (15 personas): 25%",
                  {"n": 15},
                  "con 15 personas hay 105 pares y P(coincidencia)=25,3%: con dos tercios de las personas, la mitad de "
                  "la probabilidad, porque los pares caen de 253 a 105.",
                  cadena=["n de 23 a 15", "los pares caen de 253 a 105", "↓P(coincidencia) a 25,3%",
                          "la relación no es lineal en n"],
                  fuente=Fuente(542, "95", 106, "how the P(A)’s greatly exceed what our intuition would suggest", "tabla 2.7.1, k = 15: 0,253")),
        Escenario("aula_de_cuarenta", "un aula (40 personas): 89%",
                  {"n": 40},
                  "con 40 personas hay 780 pares y la coincidencia es casi segura: 89,1%, la cifra de la tabla de "
                  "Larsen y Marx para los primeros 40 presidentes de EE. UU. (Harding y Polk la cumplen).",
                  cadena=["n de 23 a 40", "780 pares", "P(todos distintos) = 10,9%", "P(coincidencia) = 89,1%"],
                  fuente=Fuente(542, "95", 106, "two did have the same birthday", "tabla 2.7.1, k = 40: 0,891")),
        Escenario("casi_seguro", "grupo grande (57 personas): ~99%",
                  {"n": 57},
                  "con 57 personas la coincidencia es casi segura (99,0%): hay 1596 pares, y los pares crecen con n². Con 70 "
                  "personas llega a 99,9%, y aún estamos lejos de 365.",
                  cadena=["57 personas", "1596 pares posibles (crece con n²)",
                          "casi imposible que todos sean distintos", "P(coincidencia)≈99%: casi seguro"],
                  fuente=Fuente(9802, "13", 30, "the probability of a match already exceeds 99%", "k = 57")),
    ],
    verificaciones=[
        Verificacion("probabilidad clásica = favorables / totales", _v_favorable_sobre_total),
        Verificacion("paradoja del cumpleaños: n=23 → P>50%", _v_paradoja_23),
        Verificacion("n=57 → P>99% (crece con los pares, n²)", _v_casi_seguro_57),
        Verificacion("clásica (contar) = frecuentista (simular)", _v_clasica_coincide_frecuentista),
    ],
    notas="Probabilidad clásica: P=casos favorables/casos totales, si todos equiprobables. Paradoja del cumpleaños: con 23 personas P(coincidencia)>50% (hay 253 PARES: el número de pares crece con n²) — la intuición falla con coincidencias. Se calcula por complemento (1−P(todos distintos)). Coincide con la frecuentista (e38).",
)
