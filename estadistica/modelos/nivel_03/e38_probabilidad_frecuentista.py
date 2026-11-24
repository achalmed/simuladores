"""simuladores/estadistica/modelos/nivel_03/e38_probabilidad_frecuentista.py — la probabilidad frecuentista (sección III, tema 38).

La segunda definición de probabilidad, la que rescata los casos que la clásica
(e37) no puede: cuando los resultados NO son equiprobables o no se pueden
contar, se ESTIMA la probabilidad repitiendo el experimento muchas veces y
tomando la frecuencia relativa —P(A) = límite de #éxitos/n cuando n→∞ (e34)—.
Su poder práctico es la SIMULACIÓN DE MONTE CARLO: estimar cualquier
probabilidad (o área, o integral) tirando 'dardos' al azar. El modelo estima π
lanzando dardos al cuadrado [−1, 1]² y contando los que caen en el círculo unidad,
y muestra la ley clave de la estimación por simulación: el error decrece como
1/√n —para reducirlo a la mitad hay que CUADRUPLICAR los ensayos—.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_DIBUJADOS = 1500                                    # dardos que se dibujan (la estimación usa todos)


def _estimar_pi(n, semilla=2024):
    """Estimación de π por Monte Carlo: 4 × fracción de dardos en el círculo (por simetría, un cuarto de círculo en [0, 1]²)."""
    rng = np.random.default_rng(semilla)
    x = rng.random(int(n)); y = rng.random(int(n))
    dentro = (x ** 2 + y ** 2) <= 1.0
    frac = np.cumsum(dentro) / np.arange(1, int(n) + 1)
    return 4.0 * frac                                 # trayectoria de la estimación


def _curvas(p):
    N = int(p["n"])
    est = _estimar_pi(N)
    rng = np.random.default_rng(2024)                 # los mismos dardos de la estimación, llevados a [−1, 1]²
    x, y = rng.random(N), rng.random(N)
    signo = np.where(np.random.default_rng(5).random((2, N)) < 0.5, -1, 1)
    x, y = (x * signo[0])[:_DIBUJADOS], (y * signo[1])[:_DIBUJADOS]
    d = x ** 2 + y ** 2 <= 1
    a = np.linspace(0, 2 * np.pi, 200)
    return {"lineas": {"dardos dentro": (*F.nube(x[d], y[d], 3), config.AZUL2),
                       "dardos fuera": (*F.nube(x[~d], y[~d], 3), config.ROJO),
                       "círculo de radio 1": (np.cos(a), np.sin(a), config.GRIS)},
            "anotacion": (f"P(dardo en el círculo) = π/4: área del círculo entre la del cuadrado\n"
                          f"se ESTIMA repitiendo: {N} dardos → π ≈ {est[-1]:.3f} (verdadero 3.1416)\n"
                          f"error estándar 4√(p(1−p)/n) = {4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / N):.3f}")}


def _resultados(p):
    N = int(p["n"])
    est = _estimar_pi(N)
    # error estándar TEÓRICO del estimador: est = 4·p̂, p = π/4, Var(p̂)=p(1−p)/n
    se_teorico = 4.0 * np.sqrt((np.pi / 4) * (1 - np.pi / 4) / N)
    return {"número de dardos n": float(N),
            "estimación de π": float(est[-1]),
            "π verdadero": float(np.pi),
            "error |estimación − π| (esta corrida)": float(abs(est[-1] - np.pi)),
            "error estándar teórico  4√(p(1−p)/n)": float(se_teorico),
            "n necesario para 1 decimal más (×100)": float(N * 100),
            "P(dardo en el círculo) = π/4": float(np.pi / 4)}


def _ecuaciones_calibradas(p):
    N = int(p["n"])
    est = _estimar_pi(N)
    return [f"\\hat I = \\frac{{4\\, n(A)}}{{n}} = \\frac{{4 \\times {N * est[-1] / 4:.0f}}}{{{N}}} = {est[-1]:.4f}\\ (\\pi = 3.1416)",
            f"4\\,\\mathrm{{se}} = 4\\sqrt{{\\frac{{{np.pi / 4:.4f}\\,(1-{np.pi / 4:.4f})}}{{{N}}}}} = {4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / N):.4f}"]


_P0 = {"n": 5000}


def _v_estima_probabilidad():
    est = _estimar_pi(50000)
    return abs(est[-1] - np.pi) < 4 * 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / 50000), \
        (f"la probabilidad frecuentista ESTIMA por repetición: 50000 dardos dan π ≈ {est[-1]:.3f} (verdadero "
         "3.1416) — sin contar ni suponer equiprobabilidad, solo repitiendo el experimento y midiendo la frecuencia")


def _v_tasa_raiz_n():
    # la tasa 1/√n es sobre la MAGNITUD ESPERADA del error (RMS/error estándar), NO sobre
    # una corrida: el error de Monte Carlo es aleatorio y una realización aislada puede subir.
    # Se promedia sobre muchas corridas independientes y se comprueba que al cuadruplicar n
    # el error RMS se reduce ~a la mitad (factor √4 = 2).
    def rms_error(n, corridas=400, semilla=99):
        rng = np.random.default_rng(semilla)
        x = rng.random((corridas, n)); y = rng.random((corridas, n))
        est = 4.0 * ((x ** 2 + y ** 2) <= 1.0).mean(axis=1)   # una estimación por corrida
        return float(np.sqrt(np.mean((est - np.pi) ** 2)))    # error cuadrático medio
    e_n = rms_error(2500)
    e_4n = rms_error(10000)                                    # 4× los dardos
    ratio = e_n / e_4n                                         # debería ≈ 2 = √4
    teo = 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / 2500)      # el RMS es el error estándar 4√(p(1−p)/n)
    return abs(ratio / 2 - 1) < 4 / np.sqrt(400) and abs(e_n / teo - 1) < 4 / np.sqrt(800), \
        (f"el error decrece como 1/√n —sobre la magnitud ESPERADA, promediando 400 corridas, no una sola—: al "
         f"cuadruplicar n (2500→10000) el error RMS baja de {e_n:.4f} a {e_4n:.4f}, factor {ratio:.2f}× ≈ 2 = √4. "
         "Para UN dígito decimal más de precisión hacen falta ~100× más ensayos")


def _v_monte_carlo():
    # estimar P(suma de dos dados ≥ 10) por simulación, comparar con la clásica (6/36)
    rng = np.random.default_rng(7)
    d = rng.integers(1, 7, (100000, 2)).sum(axis=1)
    p_sim = float(np.mean(d >= 10))
    return abs(p_sim - 6 / 36) < 4 * np.sqrt(5 / 36 / 100000), \
        (f"Monte Carlo estima CUALQUIER probabilidad: P(suma≥10) simulando = {p_sim:.3f} ≈ clásica 6/36 = {6/36:.3f}. "
         "Cuando contar es difícil o imposible, simular resuelve — el motor de la estadística computacional (e176)")


def _v_coincide_clasica():
    # P(dardo en el círculo) frecuentista ≈ π/4 (probabilidad geométrica), con otra semilla y contra una malla regular
    est = _estimar_pi(50000, semilla=5)[-1] / 4       # fracción en el círculo
    g = (np.arange(1000) + 0.5) / 1000
    malla = float(np.mean(g[:, None] ** 2 + g[None, :] ** 2 <= 1))
    return abs(est - np.pi / 4) < 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4) / 50000) and abs(malla - np.pi / 4) < 1e-3, \
        (f"frecuentista y clásica coinciden: la fracción de dardos en el círculo ({est:.3f}) ≈ el área π/4 "
         f"({np.pi/4:.3f}) — la probabilidad geométrica (área favorable/área total) es la clásica en continuo, y la frecuencia la confirma")


MODELO = Modelo(
    id="e38", nivel=3,
    nombre="La probabilidad frecuentista (Monte Carlo)",
    xlabel="x", ylabel="y",
    parametros=[
        Parametro("n", _P0["n"], 100, 20000, 100, "Número de dardos (ensayos)",
                  grupo="probabilidad", definicion="más dardos, mejor estimación; el error decrece como 1/√n (lento)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando no se puede contar (resultados no equiprobables o infinitos), ¿cómo se obtiene una probabilidad?",
        variables=[("frecuencia relativa", "#éxitos / #ensayos"),
                   ("P(A)", "el límite de la frecuencia relativa cuando n→∞"),
                   ("se = √(p(1−p)/n)", "error estándar de la frecuencia: cae con √n")],
        derivacion=["P(A) = \\lim_{n\\to\\infty} \\frac{n(A)}{n} \\;\\Rightarrow\\; \\hat p = \\frac{n(A)}{n} \\;\\text{ con } n \\text{ ensayos}",
                    "\\text{puntos uniformes en } [-1,1]^2: \\quad p = \\frac{\\text{área del círculo}}{\\text{área del cuadrado}} = \\frac{\\pi}{4}",
                    "w = 4\\cdot 1\\{x^2+y^2 \\leq 1\\} \\;\\Rightarrow\\; \\hat I = \\frac{1}{n}\\sum w(X_i) = 4\\,\\hat p \\to \\pi",
                    "\\mathrm{se}(\\hat I) = 4\\,\\mathrm{se}(\\hat p) = 4\\sqrt{\\frac{p(1-p)}{n}} \\approx \\frac{1.64}{\\sqrt{n}}"],
        contexto=("La definición clásica (e37) se rompe en cuanto los resultados no son equiprobables (un dado cargado,"
                  " la probabilidad de que un paciente sane) o no se pueden enumerar. La definición FRECUENTISTA cubre "
                  "esos casos con la idea que vimos estabilizarse en e34: la probabilidad de un evento es el valor al "
                  "que tiende su frecuencia relativa cuando el experimento se repite indefinidamente, P(A) = lím "
                  "n(A)/n. En la práctica no se puede repetir infinitas veces, así que se ESTIMA con muchas: la "
                  "frecuencia observada en n ensayos es un estimador de la probabilidad verdadera. Su versión "
                  "computacional es la SIMULACIÓN DE MONTE CARLO: para estimar una probabilidad, un área o una integral"
                  " se simula el experimento muchas veces y se cuenta. El modelo lo muestra estimando π: se tiran "
                  "dardos al azar en el cuadrado [−1, 1]², de área 4, y como la probabilidad de caer dentro del círculo"
                  " unidad es π/4, la fracción de dardos dentro, multiplicada por 4, estima π. Pero el modelo enseña "
                  "también la LIMITACIÓN de Monte Carlo: la convergencia es LENTA. El error estándar es 1,64/√n: para "
                  "reducirlo a la mitad hay que CUADRUPLICAR el número de simulaciones, y para un dígito decimal más, "
                  "multiplicarlo por 100. Con 20000 dardos es 0,012; para llevarlo a 0,0005 harían falta casi 11 "
                  "millones. Esta tasa es la misma que gobierna el error estándar (e89) y el teorema central del límite"
                  " (e67). Cuando la clásica y la frecuentista aplican, coinciden (la fracción de dardos confirma π/4);"
                  " la frecuentista extiende la probabilidad a donde contar no llega."),
        autores="La definición empírica como límite de m/n: Richard von Mises, según Larsen y Marx.",
        supuestos=[
            "El experimento es repetible en condiciones iguales y los ensayos son independientes (e41): la frecuencia converge a la probabilidad (ley de los grandes números, e64).",
            "La estimación tiene error ~1/√n: es INSESGADA pero de convergencia LENTA; la precisión exige muchísimos ensayos (cada dígito, ~100× más).",
            "Monte Carlo requiere un buen generador de números aleatorios y saber traducir el problema a un experimento simulable (contar éxitos sobre ensayos).",
        ],
        ecuaciones=[
            Ecuacion("P(A) = \\lim_{n \\to \\infty} \\frac{n(A)}{n}", "definición frecuentista",
                     "se estima repitiendo el experimento",
                     Fuente(383, "28", 34, "no es humanamente posible llevar a cabo una infinidad de veces el experimento aleatorio", "definición 1.4"), "Definición 1.4", relacion="literal"),
            Ecuacion("\\hat I = \\frac{1}{N}\\sum_{i=1}^{N} w(X_i) \\to I", "integración de Monte Carlo",
                     "el promedio de los valores simulados estima la integral; con el indicador del círculo, π/4",
                     Fuente(250, "404", 420, "This is the basic Monte Carlo integration method", "Monte Carlo"), "(24.2)", relacion="literal",
                     notacion="w = 4·indicador del círculo"),
            Ecuacion("\\mathrm{se} = \\sqrt{\\frac{p(1-p)}{n}}", "error estándar de la frecuencia",
                     "cae con la raíz de n; el de π̂ es cuatro veces este",
                     Fuente(250, "91", 107, "so pn is unbiased. The standard error is se", "error estándar"), "s. n.", relacion="literal")],
        intuicion=("Cuando no puedes razonar la respuesta, la MIDES repitiendo: es la definición del experimentador y "
                   "de quien corre simulaciones. Monte Carlo convierte problemas difíciles (¿cuánto vale esta "
                   "integral?, ¿cuál es la probabilidad de que falle este sistema?) en algo tan simple como tirar "
                   "dardos y contar. Su costo es la tasa 1/√n: si un decimal cuesta cierto número de ensayos, dos "
                   "cuestan cien veces más y tres, diez mil. Aparece en todas partes: duplicar la muestra de una "
                   "encuesta solo divide su margen de error entre √2, y el error estándar de la media es σ/√n (e89). La"
                   " información crece con la raíz del esfuerzo, no linealmente, y por eso la estadística tiene que "
                   "elegir entre precisión y costo."),
        equilibrio=("La probabilidad frecuentista es el límite de la frecuencia "
                    "relativa (la LGN, e64, la justifica). El estimador #éxitos/n "
                    "es insesgado, con error estándar √(p(1−p)/n) (convergencia lenta). Monte Carlo "
                    "estima cualquier probabilidad/área/integral simulando. Coincide "
                    "con la clásica cuando ambas aplican. No hay 'equilibrio': es "
                    "estimación por repetición."),
        limitaciones=[
            "Convergencia LENTA (1/√n): cada dígito extra de precisión cuesta ~100× más simulaciones — Monte Carlo es versátil pero caro en precisión.",
            "Requiere repetibilidad e independencia: eventos únicos o irrepetibles (¿probabilidad de que este candidato gane esta elección específica?) no tienen frecuencia de largo plazo — ahí el enfoque bayesiano (e161) es más natural.",
            "La estimación es aleatoria: dos corridas dan resultados algo distintos; hay que reportar la incertidumbre de la propia estimación (intervalo de confianza, e92).",
        ],
        evolucion=("Formaliza la convergencia vista en e34 como DEFINICIÓN de "
                   "probabilidad y como método de ESTIMACIÓN (Monte Carlo), rescatando "
                   "los casos que la clásica (e37) no cubre. La tasa 1/√n anticipa el "
                   "error estándar (e89) y el TCL (e67). Monte Carlo es el motor de "
                   "toda la estadística computacional: bootstrap (e174), integración, "
                   "MCMC bayesiano (e170). El contraste frecuentista vs. la "
                   "probabilidad de eventos únicos abre, más adelante, el debate con "
                   "el enfoque bayesiano (e161)."),
        fuentes=[Fuente(383, "28", 34, "no es humanamente posible llevar a cabo una infinidad de veces el experimento aleatorio",
                        "definición frecuentista y su límite práctico"),
                 Fuente(542, "100", 111, "simulating repetitions of an experiment (usually with a computer) are referred to as Monte Carlo",
                        "Monte Carlo como aproximación m/n")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "485", 502, "Monte Carlo estimate of",
                                           "los puntos uniformes en el cuadrado y el disco"),
                                "FIGURE 10.8", ejes="x e y en [−1, 1]",
                                como="los puntos uniformes en el cuadrado, dentro y fuera del círculo unidad (se dibujan hasta 1500)")],
    ),
    escenarios=[
        Escenario("pocos_dardos", "pocos dardos (n = 500): estimación burda",
                  {"n": 500},
                  "con 500 dardos el error estándar sube de 0,023 a 0,073: estimaciones como 3,07 o 3,21 son corrientes, y esta "
                  "corrida da 3,184. La frecuentista necesita MUCHOS ensayos para ser precisa.",
                  cadena=["n de 5000 a 500", "la fracción en el círculo es ruidosa",
                          "error estándar 1,64/√500 = 0,073", "π ≈ 3,184 en esta corrida"],
                  fuente=Fuente(542, "313", 324, "has only a 67% chance of lying in the range from 0.50 to 0.70", "con pocos ensayos la frecuencia es poco precisa")),
        Escenario("muchos_dardos", "muchos dardos (n = 20000): mejor, pero caro",
                  {"n": 20000},
                  "con 20000 dardos, cuatro veces los de la base, el error estándar baja a la mitad (de 0,023 a 0,012). Esta "
                  "corrida da 3,1408, más cerca de lo que el error estándar promete. Para un decimal más habría que "
                  "multiplicar los dardos por 100.",
                  cadena=["n de 5000 a 20000 (×4)", "el error estándar baja solo √4 = 2 veces",
                          "de 0,023 a 0,012", "la tasa 1/√n: la precisión es cara"],
                  fuente=Fuente(542, "313", 324, "the larger sample size produces a more precise estimator", "más ensayos, más precisión")),
    ],
    verificaciones=[
        Verificacion("estima la probabilidad repitiendo (π por Monte Carlo)", _v_estima_probabilidad),
        Verificacion("el error decrece como 1/√n (precisión cara)", _v_tasa_raiz_n),
        Verificacion("Monte Carlo estima cualquier probabilidad", _v_monte_carlo),
        Verificacion("frecuentista y clásica coinciden cuando ambas aplican", _v_coincide_clasica),
    ],
    notas="Probabilidad frecuentista: P(A)=límite de #éxitos/n (e34). Estima P repitiendo, sin equiprobabilidad. Monte Carlo: estima π (o cualquier P/área/integral) simulando. Ley clave: error ~1/√n — cada dígito extra cuesta ~100× más ensayos (precisión cara). Coincide con la clásica (e37) cuando ambas aplican.",
)
