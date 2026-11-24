"""simuladores/estadistica/modelos/nivel_03/e39_probabilidad_condicional_bayes.py — condicional y Bayes (sección III).

La prueba diagnóstica. P(A|B) = P(A∩B)/P(B) no es P(B|A): el teorema de Bayes pasa de una a otra con la prevalencia.
  P(+) = s·π + (1−e)(1−π)                        (probabilidad total, e43)
  P(D|+) = s·π / P(+) ,   P(Dᶜ|−) = e(1−π)/P(−)   (Bayes, e44)
  momios posteriores = momios previos × s/(1−e)
Con k resultados positivos independientes dado el estado, el cociente de verosimilitudes se multiplica k veces.
Reúne los temas e39 (condicional), e43 (probabilidad total) y e44 (Bayes) del temario, y usa la independencia (e41).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _leer(p):
    return p["prev"] / 100, p["sens"] / 100, p["esp"] / 100, int(round(p["k"]))


def _posterior(prev, s, fp, k=1):
    """P(D | k positivos) con sensibilidad s y tasa de falsos positivos fp; `prev` admite arreglos."""
    a = s ** k * prev
    return a / (a + fp ** k * (1 - prev))


def _resultados(p):
    prev, s, e, k = _leer(p)
    pos = s ** k * prev + (1 - e) ** k * (1 - prev)
    neg = (1 - s) * prev + e * (1 - prev)
    return {"P(positivo en las k pruebas)": pos,
            "P(enfermo | positivo)": float(_posterior(prev, s, 1 - e, k)),
            "P(sano | negativo en una prueba)": e * (1 - prev) / neg,
            "cociente de verosimilitudes (s/(1−e))^k": (s / (1 - e)) ** k,
            "momios previos": prev / (1 - prev),
            "momios posteriores": prev / (1 - prev) * (s / (1 - e)) ** k,
            "verdaderos positivos por 10 000": 1e4 * s ** k * prev,
            "falsos positivos por 10 000": 1e4 * (1 - e) ** k * (1 - prev)}


def _curvas(p):
    prev, s, e, k = _leer(p)
    x = np.linspace(0.001, 0.999, 250)
    neg = (1 - s) * x / ((1 - s) * x + e * (1 - x))
    v = float(_posterior(prev, s, 1 - e, k))
    r = _resultados(p)
    return {"lineas": {"tras el positivo: $P(D|+)$": (100 * x, 100 * _posterior(x, s, 1 - e, k), config.ROJO),
                       "tras un negativo: $P(D|-)$": (100 * x, 100 * neg, config.VERDE),
                       "sin prueba": (100 * x, 100 * x, config.GRIS)},
            "puntos": [(100 * prev, 100 * v, f"$P(D|+)$ = {100 * v:.1f}%")],
            "anotacion": (f"de 10 000 personas, {1e4 * prev:.0f} enfermas\n"
                          f"positivos: {r['verdaderos positivos por 10 000']:.0f} enfermos y "
                          f"{r['falsos positivos por 10 000']:.0f} sanos")}


def _ecuaciones_calibradas(p):
    prev, s, e, k = _leer(p)
    r = _resultados(p)
    return [f"P(+) = {s:.3f}^{{{k}}}({prev:.3f}) + {1 - e:.3f}^{{{k}}}({1 - prev:.3f}) = {r['P(positivo en las k pruebas)']:.4f}",
            f"P(D|+) = \\frac{{{s:.3f}^{{{k}}}({prev:.3f})}}{{{r['P(positivo en las k pruebas)']:.4f}}} = {r['P(enfermo | positivo)']:.3f}",
            f"\\text{{momios: }} {r['momios previos']:.4f} \\times {r['cociente de verosimilitudes (s/(1−e))^k']:.1f} = {r['momios posteriores']:.3f}"]


_P0 = {"prev": 1.0, "sens": 95.0, "esp": 95.0, "k": 1.0}


def _v_ejemplo():
    uno, dos = _resultados(_P0), _resultados(dict(_P0, k=2.0))
    ok = abs(uno["P(enfermo | positivo)"] - 0.16) < 0.005 and abs(dos["momios posteriores"] - 361 / 99) < 1e-9
    ok = ok and abs(uno["verdaderos positivos por 10 000"] - 95) < 1e-9 and abs(uno["falsos positivos por 10 000"] - 495) < 1e-9
    return ok, (f"prevalencia 1% y exactitud 95%: {uno['P(enfermo | positivo)']:.3f} (0,16) con 95 y 495 positivos por 10 000; "
                f"un segundo positivo lleva los momios a {dos['momios posteriores']:.3f} = 361/99 (0,78)")


def _v_poligrafo():
    """Larsen y Marx, ejemplo 2.4.14: P(inocente | el polígrafo dice culpable) = 0,14."""
    v = 1 - float(_posterior(0.12, 0.90, 0.02))
    return abs(v - 0.14) < 0.0051, f"polígrafo de Larsen y Marx: P(inocente | «culpable») = {v:.4f} (publican 0,14)"


def _v_simulacion():
    rng = np.random.default_rng(39)
    n = 400000
    peor = 0.0
    for prev, s, e in ((0.01, 0.95, 0.95), (0.2, 0.8, 0.9), (0.5, 0.6, 0.7)):
        d = rng.random(n) < prev
        t = np.where(d, rng.random(n) < s, rng.random(n) >= e)
        v = float(_posterior(prev, s, 1 - e))
        peor = max(peor, abs(d[t].mean() - v) / np.sqrt(v * (1 - v) / t.sum()))
    return peor < 4, f"400 000 personas simuladas en tres casos: P(D|+) a {peor:.1f} errores estándar de Bayes como mucho"


def _v_total():
    """Probabilidad total y promedio de las posteriores: P(D) = P(D|+)P(+) + P(D|−)P(−)."""
    peor = 0.0
    for prev in (0.01, 0.3, 0.8):
        p = dict(_P0, prev=100 * prev)
        r = _resultados(p)
        pos = r["P(positivo en las k pruebas)"]
        peor = max(peor, abs(r["P(enfermo | positivo)"] * pos + (1 - r["P(sano | negativo en una prueba)"]) * (1 - pos) - prev))
    return peor < 1e-12, f"P(D|+)P(+) + P(D|−)P(−) = P(D): la creencia media no cambia antes de ver el resultado (error {peor:.0e})"


def _v_inutil():
    v = [float(_posterior(pr, 0.7, 0.7)) for pr in (0.05, 0.4)]
    inv = float(_posterior(0.01, 0.95, 0.05))
    return abs(v[0] - 0.05) < 1e-12 and abs(v[1] - 0.4) < 1e-12 and abs(inv - 0.95) > 0.7, \
        (f"si s = 1 − e la prueba es independiente de la enfermedad y la posterior es la previa; y P(D|+) = {inv:.2f} no es "
         "P(+|D) = 0,95 (confundirlas es la falacia de la condicional transpuesta)")


MODELO = Modelo(
    id="e39", nivel=3, nombre="Probabilidad condicional y Bayes: la prueba diagnóstica",
    xlabel="Prevalencia de la enfermedad (%)", ylabel="Probabilidad de estar enfermo (%)",
    parametros=[
        Parametro("prev", _P0["prev"], 0.1, 60, 0.1, "Prevalencia π", grupo="población", unidad="%",
                  definicion="proporción de enfermos antes de ver la prueba: la probabilidad previa P(D)"),
        Parametro("sens", _P0["sens"], 50, 99.5, 0.5, "Sensibilidad s", grupo="prueba", unidad="%",
                  definicion="P(positivo | enfermo): qué parte de los enfermos detecta"),
        Parametro("esp", _P0["esp"], 50, 99.5, 0.5, "Especificidad e", grupo="prueba", unidad="%",
                  definicion="P(negativo | sano): qué parte de los sanos descarta"),
        Parametro("k", _P0["k"], 1, 3, 1, "Pruebas positivas seguidas k", grupo="prueba", unidad="pruebas",
                  definicion="cuántos positivos independientes (dado el estado de la persona) se han observado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Una prueba acierta el 95% de las veces y te da positivo: ¿cuál es la probabilidad de que estés enfermo?",
        contexto="Thomas Bayes (publicado en 1763, tras su muerte) y Laplace (1812, el enunciado explícito) resolvieron el problema inverso: conocida la probabilidad "
                 "del resultado según la causa, hallar la de la causa según el resultado. La respuesta depende de un dato que "
                 "es fácil olvidar: cuán frecuente era la causa antes de mirar el resultado.",
        autores="Bayes (1763) y Laplace (1812), según Larsen y Marx; Gigerenzer y Hoffrage, sobre cómo mejorar el razonamiento, en Blitzstein y Hwang.",
        supuestos=["La prevalencia es la del grupo del que sale la persona.",
                   "La sensibilidad y la especificidad no cambian entre grupos.",
                   "Con varias pruebas, los resultados son independientes dado el estado de la persona."],
        variables=[("D, +", "estar enfermo; dar positivo"),
                   ("π = P(D)", "prevalencia o probabilidad previa — exógena"),
                   ("s, e", "sensibilidad y especificidad — exógenas"),
                   ("P(D|+)", "probabilidad posterior o valor predictivo positivo — endógena")],
        ecuaciones=[
            Ecuacion("P(A|B) = \\frac{P(A \\cap B)}{P(B)}", "probabilidad condicional",
                     "la parte de B que también es A: condicionar es cambiar el total",
                     Fuente(383, "60", 66, "La probabilidad condicional del evento A dado el evento B se denota por", "definición"), "Definición 1.9", relacion="literal"),
            Ecuacion("P(B) = \\sum_i P(B|A_i)\\,P(A_i)", "probabilidad total",
                     "el positivo llega por dos caminos: enfermos detectados y sanos mal clasificados",
                     Fuente(250, "12", 28, "The Law of Total Probability", "teorema 1.16"), "1.16 Theorem", relacion="literal",
                     notacion="B → +; A₁, A₂ → D, Dᶜ; P(+|D) = s, P(+|Dᶜ) = 1 − e, P(D) = π"),
            Ecuacion("P(A_i|B) = \\frac{P(B|A_i)\\,P(A_i)}{\\sum_j P(B|A_j)\\,P(A_j)}", "teorema de Bayes",
                     "de los positivos, qué parte llegó por el camino de los enfermos",
                     Fuente(250, "12", 28, "the prior probability of A and", "teorema 1.17"), "(1.5)", relacion="literal",
                     notacion="como la anterior: P(D|+) = sπ/[sπ + (1−e)(1−π)]"),
            Ecuacion("\\frac{P(A|B)}{P(A^c|B)} = \\frac{P(B|A)}{P(B|A^c)}\\,\\frac{P(A)}{P(A^c)}", "Bayes en momios",
                     "los momios previos por el cociente de verosimilitudes s/(1−e)",
                     Fuente(9802, "54", 71, "which is known in statistics as the likelihood ratio", "momios"), "Theorem 2.3.5", relacion="literal",
                     notacion="A → D; B → +")],
        derivacion=["P(D \\cap +) = P(+|D)\\,P(D) = s\\,\\pi",
                    "P(D^c \\cap +) = P(+|D^c)\\,P(D^c) = (1-e)(1-\\pi)",
                    "P(+) = s\\,\\pi + (1-e)(1-\\pi)",
                    "P(D|+) = \\frac{P(D \\cap +)}{P(+)} = \\frac{s\\,\\pi}{P(+)}",
                    "\\frac{P(D|+)}{P(D^c|+)} = \\frac{s}{1-e}\\,\\frac{\\pi}{1-\\pi} \\;\\Rightarrow\\; k \\text{ positivos independientes dado el estado: } \\left(\\frac{s}{1-e}\\right)^k\\frac{\\pi}{1-\\pi}"],
        intuicion="Con una enfermedad rara hay tantos sanos que el 5% de error sobre ellos produce más positivos que el 95% de "
                  "acierto sobre los pocos enfermos. Contar personas en vez de porcentajes (95 frente a 495) lo hace evidente.",
        equilibrio="La posterior crece con la prevalencia y (con 0 < π < 1) vale lo mismo que la previa solo si s = 1 − e. Cada positivo "
                   "independiente multiplica los momios por el mismo factor.",
        limitaciones=["La sensibilidad y la especificidad se estiman y suelen variar con la gravedad y el grupo.",
                      "Repetir la misma prueba rara vez da resultados independientes: un error sistemático se repite.",
                      "Valores ilustrativos: los del caso base son los del ejemplo de Blitzstein y Hwang."],
        evolucion="Usa los eventos (e36) y la independencia (e41). Con la probabilidad total (e43) y Bayes (e44) lleva al "
                  "enfoque bayesiano (e161), donde la incógnita es un parámetro; y su confusión típica reaparece al leer un "
                  "valor-p como P(H₀|datos) (e99, e102).",
        fuentes=[Fuente(9802, "56", 73, "is known as the sensitivity or true positive rate of the test",
                        "sensibilidad, especificidad y el ejemplo base (0,16)"),
                 Fuente(9802, "58", 75, "are far outnumbered by the 495 false positives",
                        "la lectura en frecuencias: 95 y 495 de 10 000"),
                 Fuente(250, "12", 28, "the prior probability of A and",
                        "probabilidad total, Bayes y los nombres previa y posterior")],
        graficos=[FuenteGrafica("deriva", Fuente(250, "12", 28, "The Law of Total Probability",
                                           "Bayes con la partición enfermo-sano"),
                                "(1.5)", ejes="prevalencia π (x) y probabilidad posterior (y)",
                                como="P(D|+) y P(D|−) de la ecuación 1.5 al variar la previa, con la recta de la previa",
                                busqueda=[9802, 250, 542, 383, 733, 715, 896, 723, 11085])],
    ),
    escenarios=[
        Escenario("segundo_positivo", "un segundo positivo independiente (k = 2)", {"k": 2.0},
                  "El segundo positivo vuelve a multiplicar los momios por 19: la probabilidad pasa de 16% a 78%. Pedir una "
                  "segunda prueba funciona si no comparte los errores de la primera.",
                  cadena=["posterior de 16%: nueva previa", "× 19 en los momios", "momios 361/99", "P(D|++) = 78%"],
                  fuente=Fuente(9802, "68", 85, "jumps from 0.16 to 0.78", "el segundo positivo")),
        Escenario("poligrafo", "el polígrafo de Larsen y Marx (12% de culpables, 90% y 98% de acierto)",
                  {"prev": 12.0, "sens": 90.0, "esp": 98.0},
                  "Cien detenidos, doce culpables: si la máquina dice «culpable», la probabilidad de que sea inocente es 0,14. La "
                  "misma cuenta de la enfermedad con otros nombres.",
                  cadena=["P(culpable) = 0,12", "P(«culpable» | inocente) = 0,02", "Bayes", "P(inocente | «culpable») = 0,14"],
                  fuente=Fuente(542, "50", 61, "shows that the probability a suspect is innocent given that the polygraph says", "el polígrafo")),
        Escenario("grupo_de_riesgo", "la prueba se hace a un grupo con 20% de prevalencia", {"prev": 20.0},
                  "Con la misma prueba, el positivo significa otra cosa: 83% en vez de 16%. Lo que cambió es a quién se le hace.",
                  cadena=["↑π de 1% a 20%", "más enfermos y menos sanos entre los probados", "↑ verdaderos positivos",
                          "P(D|+) = 83%"],
                  fuente=Fuente(9802, "56", 73, "appropriately weighing the rarity of the disease against the rarity of a mistaken", "la prevalencia manda")),
    ],
    verificaciones=[
        Verificacion("ejemplo de Blitzstein y Hwang (0,16; 0,78 con dos positivos)", _v_ejemplo),
        Verificacion("ejemplo del polígrafo de Larsen y Marx (0,14)", _v_poligrafo),
        Verificacion("la simulación coincide con Bayes", _v_simulacion),
        Verificacion("probabilidad total y ley de la esperanza iterada", _v_total),
        Verificacion("prueba sin información y condicional transpuesta", _v_inutil),
    ],
)
