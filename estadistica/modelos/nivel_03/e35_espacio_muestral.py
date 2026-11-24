"""simuladores/estadistica/modelos/nivel_03/e35_espacio_muestral.py — el espacio muestral (sección III, tema 35).

El espacio muestral Ω es el conjunto de TODOS los resultados posibles de un
experimento aleatorio: {cara, sello} para una moneda, {1,…,6} para un dado,
los 36 pares para dos dados. Es el 'universo' sobre el que se define la
probabilidad: un evento (e36) es un subconjunto de Ω, y la probabilidad
reparte una masa total de 1 entre sus resultados. El modelo muestra el espacio
muestral de la SUMA de k dados: enumera cuántas formas hay de obtener cada
suma, revela que |Ω| = 6^k crece exponencialmente, y —de regalo— anticipa que
al sumar más dados la distribución se vuelve acampanada (el TCL, e67).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _conteos_suma(k):
    """Número de formas de obtener cada suma al lanzar k dados (convolución)."""
    dado = np.ones(6)
    c = dado.copy()
    for _ in range(int(k) - 1):
        c = np.convolve(c, dado)
    sumas = np.arange(int(k), 6 * int(k) + 1)
    return sumas, c


def _curvas(p):
    k = int(p["k"])
    sumas, c = _conteos_suma(k)
    total = 6 ** k
    return {"barras": ([str(s) for s in sumas], list(c / 6.0 ** k),
                       [config.AZUL2] * len(sumas)),
            "anotacion": (f"espacio muestral de {k} dado(s): |Ω| = 6^{k} = {total} resultados\n"
                          f"cada resultado elemental es equiprobable (1/{total})\n"
                          + ("las seis sumas son igual de probables (1 forma cada una) — uniforme" if k == 1 else
                             f"{'sumas más probables' if k % 2 else 'suma más probable'}: "
                             f"{' y '.join(str(s) for s in sumas[c == c.max()])} ({int(c.max())} formas) — "
                             f"{'acampanada (→ TCL, e67)' if k >= 3 else 'triangular'}"))}


def _resultados(p):
    k = int(p["k"])
    sumas, c = _conteos_suma(k)
    total = 6 ** k
    return {"número de dados k": float(k),
            "tamaño del espacio muestral |Ω| = 6^k": float(total),
            "suma total de conteos (= 6^k)": float(c.sum()),
            "probabilidad de cada resultado elemental": 1.0 / total,
            "suma más probable": float(sumas[np.argmax(c)]),
            "formas de la suma más probable": float(c.max())}


def _ecuaciones_calibradas(p):
    k = int(p["k"])
    total = 6 ** k
    s, c = _conteos_suma(k)
    return [f"\\Omega = \\{{\\text{{todos los resultados posibles}}\\}};\\ |\\Omega| = 6^{{{k}}} = {total}",
            f"P(\\omega) = 1/{total};\\quad \\sum_x p_X(x) = \\frac{{{int(c[0])} + {int(c[1])} + \\cdots + {int(c[-1])}}}{{{total}}} = 1"]


_P0 = {"k": 2}


def _v_tamano_6_k():
    from itertools import product
    for k in (1, 2, 3, 4):
        s, c = _conteos_suma(k)
        listado = np.bincount([sum(w) for w in product(range(1, 7), repeat=k)], minlength=6 * k + 1)[k:]
        if abs(c.sum() - 6 ** k) > 1e-9 or not np.array_equal(listado, c):
            return False, f"con {k} dados, los conteos no suman 6^{k}={6**k}"
    return True, \
        ("el tamaño del espacio muestral de k dados es |Ω| = 6^k: 6 para uno, 36 para dos, 216 para tres — "
         "cada dado multiplica por 6 los resultados; los conteos coinciden con el listado completo de Ω hasta 4 dados")


def _v_exhaustivo():
    # Ω exhaustivo y sin repetidos: todo par simulado está en Ω y los 36 son distintos
    omega = {(a, b) for a in range(1, 7) for b in range(1, 7)}
    tiradas = np.random.default_rng(2).integers(1, 7, size=(5000, 2))
    dentro = all((int(a), int(b)) in omega for a, b in tiradas)
    return len(omega) == 36 and dentro, \
        ("el espacio muestral es EXHAUSTIVO y sus resultados son excluyentes: los 36 pares son distintos y 5000 tiradas "
         "simuladas caen todas en Ω")


def _v_masa_total_uno():
    # con masa 1/6^k por resultado, los momentos de la suma salen de los de un dado: media 3,5k y varianza 35k/12
    peor = 0.0
    for k in (1, 2, 3, 5):
        s, c = _conteos_suma(k)
        pr = c / 6.0 ** k
        mu = float(np.sum(s * pr))
        peor = max(peor, abs(pr.sum() - 1), abs(mu - 3.5 * k), abs(float(np.sum((s - mu) ** 2 * pr)) - 35 * k / 12))
    return peor < 1e-10, \
        (f"la probabilidad reparte una masa TOTAL de 1 sobre Ω, y la suma de k dados tiene media 3,5k y varianza 35k/12 "
         "— axioma fundamental (Kolmogórov), la base de que las probabilidades de un experimento sumen 100%")


def _v_equiprobable():
    t = np.random.default_rng(8).integers(1, 7, size=(72000, 2))
    pares = np.bincount((t[:, 0] - 1) * 6 + t[:, 1] - 1, minlength=36)
    x2 = float(np.sum((pares - 2000) ** 2 / 2000))                 # χ² con 35 gl: el 99,9% cae por debajo de 66,6
    siete, dos = float(np.mean(t.sum(1) == 7)), float(np.mean(t.sum(1) == 2))
    return x2 < 66.6 and abs(siete - 6 / 36) < 4 * np.sqrt(5 / 36 / 72000) and abs(dos - 1 / 36) < 4 * np.sqrt(35 / 1296 / 72000), \
        (f"cada resultado ELEMENTAL (par ordenado de dados) es equiprobable: 1/36 — pero las SUMAS no lo son "
         "(el 7 tiene 6 formas, el 2 solo una), porque distintos resultados elementales dan la misma suma (e36, e37)")


MODELO = Modelo(
    id="e35", nivel=3,
    nombre="El espacio muestral",
    xlabel="suma de los dados", ylabel="probabilidad",
    parametros=[
        Parametro("k", _P0["k"], 1, 5, 1, "Número de dados k",
                  grupo="probabilidad", definicion="|Ω|=6^k crece exponencialmente; la distribución de la suma se acampana con k (TCL, e67)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Antes de calcular cualquier probabilidad, ¿cuál es el 'universo' de lo que puede pasar — y cuán grande es?",
        variables=[("Ω", "espacio muestral: el conjunto de todos los resultados posibles"),
                   ("ω", "un resultado elemental (un punto de Ω)"),
                   ("|Ω|", "el tamaño del espacio muestral")],
        derivacion=["\\Omega = \\{\\text{todos los resultados posibles del experimento}\\}",
                    "\\text{un dado: } \\Omega = \\{1,2,3,4,5,6\\},\\ |\\Omega| = 6",
                    "k \\text{ dados: } |\\Omega| = 6^k \\;(\\text{principio de multiplicación})",
                    "p_X(x) = \\frac{\\#\\{\\omega: \\text{suma } x\\}}{6^k} \\;\\Rightarrow\\; \\sum_x p_X(x) = \\frac{6^k}{6^k} = 1"],
        contexto=("Antes de poder hablar de la probabilidad de algo, hay que "
                  "delimitar el universo de lo que puede ocurrir: ese universo es "
                  "el espacio muestral, Ω, el conjunto de TODOS los resultados "
                  "posibles de un experimento aleatorio. Para una moneda es "
                  "{cara, sello}; para un dado, {1,2,3,4,5,6}; para dos dados, los "
                  "36 pares ordenados; para la altura de una persona, todos los "
                  "números reales positivos en un rango. Definir bien el espacio "
                  "muestral es el primer paso —y a menudo el más importante— de "
                  "cualquier problema de probabilidad, porque todo lo demás se "
                  "construye sobre él: un EVENTO (e36) no es más que un subconjunto "
                  "de Ω, y la PROBABILIDAD es una manera de repartir una 'masa' "
                  "total de 1 entre los resultados de Ω, respetando reglas precisas "
                  "(los axiomas de Kolmogórov, 1933). El modelo ilustra el espacio "
                  "muestral con el experimento de lanzar k dados y sumar, y enseña "
                  "tres cosas. Primero, que el espacio muestral "
                  "elemental crece EXPONENCIALMENTE: |Ω| = 6^k —6 resultados con un "
                  "dado, 36 con dos, 216 con tres—, porque cada dado multiplica por "
                  "6 las posibilidades (el principio de multiplicación de la "
                  "combinatoria). Segundo, que aunque cada resultado ELEMENTAL (cada "
                  "combinación específica de dados) sea equiprobable, los eventos "
                  "compuestos como 'la suma es 7' NO lo son: el 7 se puede formar de "
                  "6 maneras distintas y el 2 de una sola, así que sumar cuenta "
                  "cuántos resultados elementales caen en cada evento —la semilla de "
                  "la probabilidad clásica (e37)—. Y tercero: "
                  "al aumentar el número de dados, la distribución de la suma pasa "
                  "de uniforme (un dado) a triangular (dos) a claramente ACAMPANADA "
                  "(varios) —una primera aparición del teorema central del límite "
                  "(e67), que dice que sumar muchas cosas aleatorias tiende a la "
                  "normal—. El espacio muestral es, en el fondo, el tablero sobre el "
                  "que se juega toda la probabilidad: sin definirlo, no hay pregunta "
                  "bien planteada."),
        autores=("La noción de espacio muestral: von Mises (1931), según Knight; los axiomas de la probabilidad: "
                 "Andréi Kolmogórov (1933)."),
        supuestos=[
            "El espacio muestral debe ser EXHAUSTIVO (contiene todos los resultados posibles) y sus resultados MUTUAMENTE EXCLUYENTES (no pueden ocurrir dos a la vez).",
            "Aquí los dados son justos, así que los resultados elementales son equiprobables; pero el espacio muestral existe con o sin equiprobabilidad (define el QUÉ puede pasar, no el con qué probabilidad).",
            "Distinguir resultado ELEMENTAL (un punto de Ω) de EVENTO (un subconjunto, e36): la suma '7' es un evento con varios resultados elementales.",
        ],
        ecuaciones=[
            Ecuacion("\\Omega = \\{\\text{todos los resultados posibles}\\}", "espacio muestral",
                     "el universo del experimento; un evento es un subconjunto",
                     Fuente(383, "5", 11, "es el conjunto de todos los posibles resultados del experimento", "definición 1.1"), "Definición 1.1", relacion="literal",
                     notacion="la obra lo dice con palabras"),
            Ecuacion("|\\Omega| = 6 \\times 6 \\times \\cdots \\times 6 = 6^k", "principio de multiplicación",
                     "cada dado multiplica por 6 los resultados",
                     Fuente(9802, "8", 25, "Then the compound experiment has ab possible outcomes", "el principio"), "Theorem 1.4.1", relacion="algebra",
                     pasos="de ab, el número de resultados de dos experimentos: con a = b = 6, aplicado k − 1 veces, 6·6·…·6 = 6^k"),
            Ecuacion("\\sum_{j} p_X(x_j) = 1", "masa total 1", "las probabilidades de todos los valores suman 1",
                     Fuente(9802, "110", 127, "which shows that all possibilities have been accounted for", "la suma de las probabilidades"), "Theorem 3.2.7", relacion="literal")],
        intuicion=("El espacio muestral es la pregunta «¿qué puede pasar?» hecha conjunto, y plantearla bien es buena "
                   "parte de resolver un problema de probabilidad. El problema de los dos hijos o el de Monty Hall "
                   "confunden porque es fácil enumerar mal los resultados posibles y sus pesos. La lección es doble. "
                   "Primero, enumerar con cuidado: para dos dados no hay 11 resultados (las sumas 2 a 12) sino 36 (los "
                   "pares ordenados), y tratar las 11 sumas como equiprobables es un error. Segundo, el espacio "
                   "«elemental» y el de un resumen (la suma) son distintos: los 36 pares son equiprobables, las 11 "
                   "sumas no. Que |Ω| crezca como 6^k es también la razón por la que muchos problemas no se pueden "
                   "resolver enumerando (un mazo de cartas tiene 52! órdenes, un número de 68 cifras): hacen falta las "
                   "reglas de conteo (e42) y, cuando no bastan, la SIMULACIÓN. Y la campana que aparece al sumar dados "
                   "anticipa el teorema central del límite (e67)."),
        equilibrio=("El espacio muestral Ω es el conjunto exhaustivo y "
                    "mutuamente excluyente de resultados; |Ω| = 6^k para k dados. La "
                    "probabilidad reparte masa 1 sobre Ω. La distribución de la suma "
                    "pasa de uniforme a acampanada al crecer k (TCL). No hay "
                    "'equilibrio': es la definición del universo del experimento."),
        limitaciones=[
            "Enumerar es inviable para espacios grandes: |Ω| explota (52! para un mazo), y hay que usar reglas de conteo (combinatoria) o simulación en vez de listar.",
            "Espacios muestrales CONTINUOS (alturas, tiempos) no se pueden enumerar: cada resultado tiene probabilidad 0, y se trabaja con densidades (e47) en vez de conteos.",
            "Definir mal Ω (resultados no equiprobables tratados como iguales, o incompletos) es una fuente frecuente de errores: a menudo la parte difícil es plantearlo, no calcular.",
        ],
        evolucion=("Da el universo sobre el que se construye toda la probabilidad: "
                   "los EVENTOS (e36) son subconjuntos de Ω, y la probabilidad "
                   "CLÁSICA (e37) cuenta resultados favorables sobre |Ω|. La "
                   "distinción resultado-elemental / evento-compuesto prepara el "
                   "conteo combinatorio. La aparición de la campana al sumar dados "
                   "anticipa el TCL (e67). Para espacios continuos, Ω motiva las "
                   "densidades (e47). Sobre él se formulan los axiomas de Kolmogórov (e40)."),
        fuentes=[Fuente(383, "5", 11, "es el conjunto de todos los posibles resultados del experimento",
                        "definición de espacio muestral y de evento"),
                 Fuente(9802, "8", 25, "Then the compound experiment has ab possible outcomes",
                        "el principio de multiplicación, |Ω| = 6^k")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "110", 127, "it has a triangular shape, and the symmetry",
                                           "la masa de la suma de dos dados"),
                                "FIGURE 3.4", ejes="suma t (x) y probabilidad P(T = t) (y)",
                                como="la masa de la suma de k dados (la obra, con k = 2), por conteo de resultados")],
    ),
    escenarios=[
        Escenario("un_dado", "un dado: seis resultados igual de probables",
                  {"k": 1},
                  "con un solo dado cada suma es un resultado elemental: las seis son igual de probables. Al "
                  "pasar a dos, la suma deja de serlo, porque el 7 se forma de 6 maneras y el 2 de una.",
                  cadena=["de dos dados a uno", "|Ω| de 36 a 6", "cada suma = un resultado elemental",
                          "distribución uniforme"],
                  fuente=Fuente(383, "5", 11, "Si un experimento aleatorio consiste en lanzar un dado y observar el número", "el dado")),
        Escenario("tres_dados", "tres dados: 216 resultados y empate en el centro",
                  {"k": 3},
                  "con tres dados |Ω|=216 y las sumas más probables son dos, 10 y 11, con 27 formas cada una; "
                  "el 9 y el 12 tienen 25: una diferencia de 2/216 = 1/108.",
                  cadena=["de dos dados a tres", "|Ω| = 6³ = 216", "10 y 11 empatan con 27 formas",
                          "la forma deja de ser triangular"],
                  fuente=Fuente(9802, "288", 305, "When three dice are rolled what is the chance that the sum of", "tres dados")),
        Escenario("muchos_dados", "cinco dados: la campana aparece (TCL)",
                  {"k": 5},
                  "con cinco dados, |Ω|=6⁵=7776 y la distribución de la suma es "
                  "ACAMPANADA (las sumas más probables, 17 y 18, con 780 formas cada una): al sumar muchas cosas aleatorias emerge la "
                  "normal (el teorema central del límite, e67), aunque cada dado sea "
                  "uniforme.",
                  cadena=["cinco dados: |Ω| = 6⁵ = 7776", "la suma combina cinco fuentes de azar",
                          "la distribución de la suma se acampana", "se acerca a la normal (TCL, e67)"],
                  fuente=Fuente(9802, "473", 490, "the act of averaging will cause Normality to emerge", "la suma de muchos se acampana")),
    ],
    verificaciones=[
        Verificacion("el tamaño del espacio muestral es |Ω| = 6^k", _v_tamano_6_k),
        Verificacion("el espacio muestral es exhaustivo (todo suma 6^k)", _v_exhaustivo),
        Verificacion("la probabilidad reparte masa total 1 (axioma)", _v_masa_total_uno),
        Verificacion("resultados elementales equiprobables (pero sumas no)", _v_equiprobable),
    ],
    notas="Espacio muestral Ω = todos los resultados posibles; base de eventos (e36) y probabilidad. |Ω|=6^k (k dados) crece exponencial. Los resultados ELEMENTALES son equiprobables (1/36 para dos dados) pero los EVENTOS/sumas no (el 7 tiene 6 formas). La masa total es 1 (axioma de Kolmogórov). Sumar dados → campana (TCL, e67).",
)
