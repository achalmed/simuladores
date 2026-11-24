"""simuladores/estadistica/modelos/nivel_03/e42_conteo.py — permutaciones, combinaciones y las cuatro maneras de contar (sección III).

Elegir k de n objetos:
  con reemplazo y con orden        n^k
  sin reemplazo y con orden        n(n−1)…(n−k+1)
  sin reemplazo y sin orden        C(n,k) = n!/[(n−k)! k!]
  con reemplazo y sin orden        C(n+k−1, k)
La paradoja del cumpleaños, que compara las dos primeras, es el modelo e37.
"""

import itertools
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_KMAX = 20


def _leer(p):
    return int(round(p["n"])), int(round(p["k"]))


def _cuentas(n, k):
    """(con reemplazo y orden, sin reemplazo y con orden, sin reemplazo ni orden, con reemplazo sin orden)."""
    return n ** k, math.perm(n, k), math.comb(n, k), math.comb(n + k - 1, k)


def _cifra(v):
    return f"{v:,}".replace(",", " ") if v < 10 ** 10 else f"{v:.3g}"


def _resultados(p):
    n, k = _leer(p)
    a, b, c, d = _cuentas(n, k)
    return {"con reemplazo, con orden": float(a), "sin reemplazo, con orden": float(b), "sin reemplazo, sin orden": float(c),
            "con reemplazo, sin orden": float(d), "órdenes de una misma elección k!": float(math.factorial(k)),
            "probabilidad de no repetir ninguno": b / a}


def _curvas(p):
    n, k = _leer(p)
    tope = min(_KMAX, max(k, 12))
    ks = np.arange(0, tope + 1)
    c = [_cuentas(n, int(j)) for j in ks]

    def serie(i, color):
        y = np.array([math.log10(v[i]) if v[i] > 0 else np.nan for v in c])
        return ks.astype(float), y, color

    a, b, comb, be = _cuentas(n, k)
    puntos = [(float(k), math.log10(a), _cifra(a))]
    if b > 0:
        puntos += [(float(k), math.log10(comb), _cifra(comb))]
    return {"lineas": {"con reemplazo, con orden": serie(0, config.AZUL2), "sin reemplazo, con orden": serie(1, config.ROJO),
                       "con reemplazo, sin orden": serie(3, config.VERDE), "sin reemplazo, sin orden": serie(2, config.DORADO)},
            "puntos": puntos,
            "anotacion": (f"n = {n}, k = {k}\n"
                          f"sin reemplazo: {_cifra(b)} con orden\n"
                          f"cada elección se ordena de {k}! = {_cifra(math.factorial(k))} maneras")}


def _ecuaciones_calibradas(p):
    n, k = _leer(p)
    a, b, c, d = _cuentas(n, k)
    return [f"n^k = {n}^{{{k}}} = {a:.6g}",
            f"n(n-1)\\cdots(n-k+1) = {b:.6g}",
            f"\\binom{{{n}}}{{{k}}} = \\frac{{{b:.6g}}}{{{k}!}} = {c:.6g}",
            f"\\binom{{n+k-1}}{{k}} = \\binom{{{n + k - 1}}}{{{k}}} = {d:.6g}"]


_P0 = {"n": 10.0, "k": 3.0}


def _v_enumeracion():
    """Las cuatro fórmulas frente a la lista completa de elecciones."""
    for n, k in ((4, 2), (5, 3), (6, 4), (3, 5), (7, 2)):
        o = range(n)
        listas = (len(list(itertools.product(o, repeat=k))), len(list(itertools.permutations(o, k))),
                  len(list(itertools.combinations(o, k))), len(list(itertools.combinations_with_replacement(o, k))))
        if listas != _cuentas(n, k):
            return False, f"n = {n}, k = {k}: {listas} frente a {_cuentas(n, k)}"
    return True, "listadas todas las elecciones para cinco pares (n, k), incluido k > n"


def _v_blitzstein():
    ok = math.perm(10, 3) == 720 and _cuentas(4, 2)[2] == 6 and _cuentas(100, 2)[2] == 4950
    mano = _cuentas(52, 5)[2]
    full = 13 * _cuentas(4, 3)[2] * 12 * _cuentas(4, 2)[2]
    return ok and mano == 2598960 and full == 3744 and abs(full / mano - 0.00144) < 5e-6, \
        f"carrera de 10: 720 podios; C(100,2) = 4950; full: {full}/{mano} = {full / mano:.5f}"


def _v_palabras():
    """LALALAAA y STATISTICS: las permutaciones distintas, contadas de otra manera que con la fórmula."""
    la = len(set(itertools.permutations("LALALAAA")))
    st = math.factorial(10) // (math.factorial(3) ** 2 * math.factorial(2))
    libre = _cuentas(10, 3)[2] * _cuentas(7, 3)[2] * _cuentas(4, 2)[2] * 2
    return la == 56 == _cuentas(8, 5)[2] and st == libre == 50400, f"LALALAAA: {la} ordenaciones distintas; STATISTICS: {libre}"


def _v_no_repetir():
    """La proporción de muestras sin repetidos, simulada, es el cociente de las dos cuentas con orden."""
    g, reps = np.random.default_rng(42), 100000
    m = np.sort(g.integers(0, 10, (reps, 3)), axis=1)
    f = float(np.mean(np.all(np.diff(m, axis=1) > 0, axis=1)))
    q = _resultados(_P0)["probabilidad de no repetir ninguno"]
    return abs(f - q) < 4 * math.sqrt(q * (1 - q) / reps), f"100 000 muestras de 3 entre 10: sin repetir {f:.4f} (720/1000 = {q:.2f})"


def _v_simetria():
    peor = max(abs(_cuentas(n, k)[2] - _cuentas(n, n - k)[2]) for n in (5, 10, 20) for k in range(1, n))
    suma = all(1 + sum(_cuentas(n, k)[2] for k in range(1, n + 1)) == 2 ** n for n in (3, 10, 20))
    return peor == 0 and suma, "C(n,k) = C(n,n−k), y los subconjuntos de todos los tamaños suman 2^n"


MODELO = Modelo(
    id="e42", nivel=3, nombre="Técnicas de conteo: permutaciones y combinaciones",
    xlabel="Objetos que se eligen (k)", ylabel="Número de maneras (potencia de 10)",
    parametros=[
        Parametro("n", _P0["n"], 2, 60, 1, "Objetos disponibles n", grupo="elección", unidad="objetos",
                  definicion="tamaño del conjunto del que se elige; los objetos llevan etiqueta y son distintos"),
        Parametro("k", _P0["k"], 1, _KMAX, 1, "Objetos que se eligen k", grupo="elección", unidad="objetos",
                  definicion="cuántas veces se elige"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿De cuántas maneras se pueden elegir k objetos entre n, y cuánto cambia la cuenta si importa el orden o si se puede repetir?",
        contexto="La probabilidad clásica es una división de dos conteos, y en cuanto los conjuntos crecen no se pueden listar. Contar bien exige decir antes dos cosas: "
                 "si el orden distingue dos resultados y si un objeto puede salir otra vez.",
        autores="Blitzstein y Hwang (2019), capítulo 1; el conteo sin orden y con reemplazo es el de Bose y Einstein (años veinte).",
        supuestos=["Los n objetos son distinguibles.", "Cada elección se hace de una en una.", "Para usar las cuentas como probabilidades, los resultados contados han de ser igualmente probables."],
        variables=[("n, k", "objetos disponibles y elegidos — exógenas"), ("n^k, n(n−1)…, C(n,k), C(n+k−1,k)", "número de maneras — endógenas")],
        ecuaciones=[
            Ecuacion("n^k", "con reemplazo y con orden", "cada una de las k elecciones tiene n posibilidades (regla de la multiplicación)",
                     Fuente(9802, "12", 29, "Thus, by the multiplication rule there are", "con reemplazo"), "s. n.", relacion="literal"),
            Ecuacion("n\\,(n-1)\\cdots(n-k+1)", "sin reemplazo y con orden (permutaciones)", "en cada elección queda un objeto menos",
                     Fuente(9802, "12", 29, "choices from them, one at a time without replacement", "sin reemplazo"), "Theorem 1.4.8", relacion="literal"),
            Ecuacion("\\binom{n}{k} = \\frac{n(n-1)\\cdots(n-k+1)}{k!} = \\frac{n!}{(n-k)!\\,k!}", "sin reemplazo y sin orden (combinaciones)",
                     "la cuenta con orden repite cada subconjunto k! veces: se divide entre k!",
                     Fuente(9802, "15", 32, "Binomial coefficient formula", "coeficiente binomial"), "Theorem 1.4.15", relacion="literal"),
            Ecuacion("\\binom{n+k-1}{k}", "con reemplazo y sin orden", "cuántas listas de frecuencias hay: k partículas iguales en n cajas",
                     Fuente(9802, "19", 36, "known as a Bose-Einstein problem", "Bose-Einstein"), "s. n.", relacion="literal"),
            Ecuacion("P(\\text{sin repetir}) = \\frac{n(n-1)\\cdots(n-k+1)}{n^k}", "probabilidad de no repetir",
                     "sin repetidos sobre todas las muestras con orden, que son igualmente probables",
                     Fuente(9802, "13", 30, "Therefore the probability of no birthday", "cumpleaños"), "s. n.", relacion="literal", notacion="365 → n")],
        derivacion=["\\text{primera elección: } n; \\quad \\text{segunda: } n-1; \\quad \\dots \\quad \\text{la } k\\text{-ésima: } n-k+1",
                    "\\text{con orden: } n(n-1)\\cdots(n-k+1) = \\frac{n!}{(n-k)!}",
                    "\\text{cada subconjunto aparece } k! \\text{ veces} \\quad \\Rightarrow \\quad \\binom{n}{k} = \\frac{n!}{(n-k)!\\,k!}",
                    "\\text{con reemplazo y sin orden: elegir } k \\text{ lugares entre } n+k-1 \\quad \\Rightarrow \\quad \\binom{n+k-1}{k}"],
        intuicion="Olvidar el orden divide entre k! y permitir repetición agranda la cuenta. Por eso la curva de las combinaciones va siempre por debajo y, sin reemplazo, sube "
                  "hasta k = n/2 y vuelve a bajar: elegir a quiénes entran es elegir a quiénes quedan fuera.",
        equilibrio="Para todo k > 1: sin reemplazo y sin orden ≤ con reemplazo y sin orden ≤ n^k; las cuatro coinciden en k = 1.",
        limitaciones=["Las listas sin orden y con reemplazo no son igualmente probables: no sirven para calcular probabilidades de muestras.",
                      "Ninguna obra consultada dibuja estas curvas: se trazan con las cuatro fórmulas, en potencias de 10."],
        evolucion="La paradoja del cumpleaños es e37; el coeficiente binomial es el que reparte los éxitos en la binomial (e50).",
        fuentes=[Fuente(9802, "16", 33, "This overcounts each subset of interest by a factor of k", "por qué se divide entre k!"),
                 Fuente(9802, "20", 37, "unordered samples (where all that matters is how many times each person was", "las listas sin orden no son equiprobables"),
                 Fuente(542, "74", 85, "Counting Permutations (when the objects are all distinct)", "permutaciones")],
        graficos=[FuenteGrafica("deriva", Fuente(9802, "12", 29, "Thus, by the multiplication rule there are", "las cuentas"),
                                "Theorem 1.4.8", "k en el horizontal y el logaritmo decimal del número de maneras en el vertical",
                                "cada curva es una de las cuatro fórmulas (teoremas 1.4.7, 1.4.8 y 1.4.15 y ejemplo 1.4.22) evaluada en k = 0, 1, 2…",
                                busqueda=[9802, 542, 715, 896])],
    ),
    escenarios=[
        Escenario("complemento", "elegir 7 de 10", {"k": 7.0},
                  "Las combinaciones son 120, las mismas que con k = 3: decir quiénes forman el comité es decir quiénes quedan fuera. Con orden, en cambio, son 604 800.",
                  cadena=["k = 7", "elegir 7 es dejar fuera 3", "C(10,7) = C(10,3) = 120", "con orden: 7! veces más"],
                  fuente=Fuente(9802, "20", 37, "committee is to specify which n − k people are not on the committee", "complemento")),
        Escenario("poquer", "cinco cartas de 52", {"n": 52.0, "k": 5.0},
                  "Hay 2 598 960 manos: el denominador de cualquier probabilidad de póquer. El full tiene 3744 y su probabilidad es 0,00144.",
                  cadena=["↑n, ↑k", "las cuentas con orden se disparan", "entre 5! = 120", "2 598 960 manos igualmente probables"],
                  fuente=Fuente(9802, "17", 34, "possible hands are equally likely by symmetry", "manos de póquer")),
        Escenario("todos", "poner en fila a los diez", {"k": 10.0},
                  "Con k = n hay una sola elección sin orden y 10! = 3 628 800 filas: aquí todo lo que hay que contar es el orden.",
                  cadena=["k = n", "C(n,n) = 1", "con orden: n!", "el orden es lo único que distingue"],
                  fuente=Fuente(9802, "12", 29, "ways in which n people can line up for ice cream", "permutaciones de n")),
    ],
    verificaciones=[
        Verificacion("las cuatro fórmulas, listando todas las elecciones", _v_enumeracion),
        Verificacion("ejemplos de Blitzstein y Hwang (carrera, comité, full)", _v_blitzstein),
        Verificacion("permutaciones de palabras con letras repetidas", _v_palabras),
        Verificacion("probabilidad de no repetir, por simulación", _v_no_repetir),
        Verificacion("simetría del coeficiente binomial y suma 2^n", _v_simetria),
    ],
)
