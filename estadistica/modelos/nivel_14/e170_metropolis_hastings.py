"""simuladores/estadistica/modelos/nivel_14/e170_metropolis_hastings.py — cadenas de Markov por Monte Carlo (sección XIV).

Metropolis de paseo aleatorio para la Cauchy f(x) = 1/[π(1 + x²)] (Wasserman, ejemplo 24.10):
  propuesta Y ~ N(X_i, b²);   r = min{f(Y)/f(X_i), 1} = min{(1 + X_i²)/(1 + Y²), 1};   X_{i+1} = Y con probabilidad r, X_i si no.
Reúne los temas e170 (Metropolis-Hastings) y e171 (Gibbs, en las verificaciones) del temario.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config


def f_cauchy(x):
    return 1 / (math.pi * (1 + np.asarray(x, float) ** 2))


@lru_cache(maxsize=64)
def _cadena(b, n, x0, semilla):
    """(la cadena X_0 … X_n, proporción de propuestas aceptadas)."""
    g = np.random.default_rng(semilla)
    pasos, u = (b * g.standard_normal(n)).tolist(), g.random(n).tolist()
    x, salida, acepta = float(x0), [float(x0)], 0
    for e, v in zip(pasos, u):
        y = x + e
        if v * (1 + y * y) < 1 + x * x:                            # U < r
            x = y
            acepta += 1
        salida.append(x)
    return np.array(salida), acepta / n


def _leer(p):
    return _cadena(round(p["b"], 6), int(round(p["n"])), round(p["x0"], 6), int(round(p["semilla"])))


def _resultados(p):
    x, a = _leer(p)
    quieto = np.diff(x) == 0
    larga, actual = 0, 0
    for q in quieto:
        actual = actual + 1 if q else 0
        larga = max(larga, actual)
    return {"proporción de propuestas aceptadas": a, "proporción de la cadena con |X| ≤ 1": float(np.mean(np.abs(x) <= 1)),
            "verdadera P(|X| ≤ 1)": 0.5, "mediana de la cadena": float(np.median(x)), "valor mayor en módulo": float(np.abs(x).max()),
            "pasos seguidos sin moverse (máximo)": float(larga)}


def _curvas(p):
    x, a = _leer(p)
    r = _resultados(p)
    nota = (f"b = {p['b']:g}:  se acepta el {100 * a:.0f}% de las propuestas\n"
            f"en [−1, 1] está el {100 * r['proporción de la cadena con |X| ≤ 1']:.0f}% de la cadena (verdad: 50%)\n"
            f"hasta {r['pasos seguidos sin moverse (máximo)']:.0f} pasos seguidos quieta")
    if p["densidad"] >= 0.5:
        hx, hy = F.histograma(x, -8, 8, 48)
        g = np.linspace(-8, 8, 300)
        return {"lineas": {"histograma de la cadena": (hx, hy, config.AZUL2), "densidad de Cauchy": (g, f_cauchy(g), config.ROJO)}, "anotacion": nota}
    paso = max(1, len(x) // 2000)
    return {"lineas": {"cadena $X_i$": (np.arange(len(x))[::paso].astype(float), x[::paso], config.AZUL2)}, "anotacion": nota}


def _ecuaciones_calibradas(p):
    x, a = _leer(p)
    y = x[0] + p["b"]
    r = min(1.0, (1 + x[0] ** 2) / (1 + y * y))
    return [f"Y \\sim N(X_i,\\; {p['b']:g}^2)",
            f"r({x[0]:g},\\, {y:.2f}) = \\min\\left\\{{\\frac{{1 + ({x[0]:g})^2}}{{1 + ({y:.2f})^2}},\\, 1\\right\\}} = {r:.3f}",
            f"\\text{{aceptadas: }} {a:.3f}, \\qquad \\frac{{1}}{{N}}\\,\\sum I(|X_i| \\leq 1) = {_resultados(p)['proporción de la cadena con |X| ≤ 1']:.3f} \\quad (E_f = 0.5)"]


_P0 = {"b": 1.0, "n": 1000.0, "x0": 0.0, "semilla": 2.0, "densidad": 0.0}


def _aceptacion_teorica(b):
    """E[r] con X de la Cauchy: integral doble por el ángulo de X (X = tan θ) y los cuantiles de la normal."""
    from statistics import NormalDist
    th = (np.arange(800) + 0.5) / 800 * math.pi - math.pi / 2
    z = np.array([NormalDist().inv_cdf((k + 0.5) / 800) for k in range(800)])
    x = np.tan(th)[:, None]
    return float(np.minimum(1.0, (1 + x ** 2) / (1 + (x + b * z[None, :]) ** 2)).mean())


def _v_balance():
    """Balance detallado (24.7): f(x)p(x, y) = f(y)p(y, x) en una malla, con p(x, y) = q(y|x)r(x, y)."""
    v = np.linspace(-9, 9, 181)
    x, y = np.meshgrid(v, v, indexing="ij")
    peor = 0.0
    for b in (0.1, 1.0, 10.0):
        q = np.exp(-0.5 * ((y - x) / b) ** 2) / b
        flujo = f_cauchy(x) * q * np.minimum(1, f_cauchy(y) / f_cauchy(x))
        peor = max(peor, float(np.abs(flujo - flujo.T).max()))
    return peor < 1e-15, f"f(x)p(x,y) − f(y)p(y,x) en 32 761 pares y tres valores de b: máximo {peor:.0e}"


def _v_cadena_larga():
    """300 cadenas largas en paralelo: la media por cadenas de I(|X| ≤ 1), I(X ≤ −1) e I(|X| ≤ 3) frente a la Cauchy."""
    g, K, N, b = np.random.default_rng(170), 300, 4000, 3.0
    x = g.standard_cauchy(K)                                        # se parte de la estacionaria
    s = np.zeros((3, K))
    for _ in range(N):
        y = x + b * g.standard_normal(K)
        x = np.where(g.random(K) * (1 + y * y) < 1 + x * x, y, x)
        s += np.abs(x) <= 1, x <= -1, np.abs(x) <= 3
    s /= N
    verdad = np.array([0.5, 0.25, 2 * math.atan(3) / math.pi])
    z = (s.mean(1) - verdad) / (s.std(1, ddof=1) / math.sqrt(K))
    return bool(np.all(np.abs(z) < 4)), f"medias {s.mean(1)[0]:.4f}, {s.mean(1)[1]:.4f} y {s.mean(1)[2]:.4f} frente a 0,5, 0,25 y {verdad[2]:.4f} (desvíos en errores estándar: {', '.join(f'{v:.1f}' for v in z)})"


def _v_aceptacion():
    """La tasa de aceptación de cadenas largas frente a la integral doble; y baja al subir b."""
    t = [_aceptacion_teorica(b) for b in (0.5, 2.0, 8.0)]
    g, K, N = np.random.default_rng(24), 400, 800
    fr = []
    for b in (0.5, 2.0, 8.0):
        x, n = g.standard_cauchy(K), 0
        for _ in range(N):
            y = x + b * g.standard_normal(K)
            ok = g.random(K) * (1 + y * y) < 1 + x * x
            x, n = np.where(ok, y, x), n + int(ok.sum())
        fr.append(n / (K * N))
    return max(abs(a - c) for a, c in zip(t, fr)) < 0.012 and t[0] > t[1] > t[2], \
        "b = 0,5, 2 y 8: " + ", ".join(f"{a:.3f} (simulada {c:.3f})" for a, c in zip(t, fr))


def _v_tres_b():
    """Lo que dice la figura 24.2: con b = 0,1 la cadena no explora; con b = 10 se atasca."""
    r = {b: [_resultados(dict(_P0, b=b, semilla=s)) for s in range(1, 21)] for b in (0.1, 1.0, 10.0)}
    med = lambda b, k: float(np.median([v[k] for v in r[b]]))
    mx, qu, ac = "valor mayor en módulo", "pasos seguidos sin moverse (máximo)", "proporción de propuestas aceptadas"
    ok = med(0.1, mx) < 0.5 * med(1.0, mx) and med(10.0, qu) > 1.5 * med(1.0, qu) and med(0.1, ac) > 0.95 and med(10.0, ac) < 0.3
    return ok, (f"20 cadenas de 1000: el mayor |X| es {med(0.1, mx):.1f}, {med(1.0, mx):.1f} y {med(10.0, mx):.0f}; "
                f"el atasco más largo, {med(0.1, qu):.0f}, {med(1.0, qu):.0f} y {med(10.0, qu):.0f} pasos")


def _v_gibbs():
    """Gibbs para la normal bivariada de e57: alternar X|Y y Y|X da la conjunta con correlación 0,75."""
    g, K, N, rho = np.random.default_rng(171), 2000, 60, 0.75
    t = math.sqrt(1 - rho * rho)
    x, y = np.full(K, 5.0), np.full(K, -5.0)                         # se arranca lejos
    for _ in range(N):
        x = rho * y + t * g.standard_normal(K)
        y = rho * x + t * g.standard_normal(K)
    c = float(np.corrcoef(x, y)[0, 1])
    q = float(np.mean((x <= 1) & (y <= 0.5)))
    ee = (1 - rho ** 2) / math.sqrt(K)
    return abs(c - rho) < 4 * ee and abs(x.var() - 1) < 4 * math.sqrt(2 / K) and abs(q - 0.6609) < 4 * math.sqrt(0.224 / K), \
        f"2000 cadenas tras 60 pasos: correlación {c:.3f} (0,75), varianza {x.var():.3f} (1) y P(X ≤ 1, Y ≤ 0,5) = {q:.3f} (0,661)"


MODELO = Modelo(
    id="e170", nivel=14, nombre="Cadenas de Markov por Monte Carlo: Metropolis-Hastings",
    xlabel="Paso $i$ (o valor $x$)", ylabel="Valor de la cadena $X_i$ (o densidad)",
    parametros=[
        Parametro("b", _P0["b"], 0.1, 20, 0.1, "Tamaño del salto b", grupo="algoritmo", unidad="", definicion="desviación de la propuesta normal, centrada en el valor actual"),
        Parametro("n", _P0["n"], 500, 5000, 500, "Largo de la cadena N", grupo="algoritmo", unidad="pasos", definicion="pasos de la cadena"),
        Parametro("x0", _P0["x0"], -30, 30, 1, "Punto de partida X₀", grupo="algoritmo", unidad="", definicion="valor en que arranca la cadena"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Simulación (semilla)", grupo="algoritmo", unidad="", definicion="qué números al azar se usan"),
        Parametro("densidad", _P0["densidad"], 0, 1, 1, "Histograma (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0 se dibuja la trayectoria de la cadena; con 1, su histograma y la densidad de Cauchy"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se sacan valores de una distribución de la que solo se conoce la forma, salvo una constante, y cómo se sabe si la cadena ya se parece a ella?",
        contexto="La posteriori bayesiana se conoce salvo su constante de normalización. Metropolis-Hastings construye una cadena de Markov que solo necesita cocientes de "
                 "densidades, así que la constante se cancela, y cuya distribución estacionaria es la buscada.",
        autores="Metropolis y Hastings dan nombre al algoritmo; Gibbs, al de las condicionales. Exposición de Wasserman (2003), capítulo 24.",
        supuestos=["La propuesta es simétrica: normal centrada en el valor actual.", "La densidad objetivo es positiva en toda la recta.", "Los valores seguidos no son independientes."],
        variables=[("X_i", "valor de la cadena en el paso i — endógena"), ("Y, r", "propuesta y probabilidad de aceptarla"), ("b, N, X₀", "ajustes del algoritmo — exógenos")],
        ecuaciones=[
            Ecuacion("r(x,y) = \\min\\left\\{\\frac{f(y)}{f(x)}\\,\\frac{q(x|y)}{q(y|x)},\\, 1\\right\\}", "probabilidad de aceptar", "solo intervienen cocientes: la constante de f se cancela",
                     Fuente(250, "412", 428, "A simple way to execute step (3) is to generate", "probabilidad de aceptar"), "s. n.", relacion="literal"),
            Ecuacion("r = \\min\\left\\{\\frac{f(Y)}{f(X_i)},\\, 1\\right\\}", "con propuesta simétrica", "se acepta siempre lo más probable y a veces lo menos probable",
                     Fuente(250, "412", 428, "In this case, the proposal density q is symmetric", "propuesta simétrica"), "24.9 Remark", relacion="literal"),
            Ecuacion("f(x) = \\frac{1}{\\pi}\\,\\frac{1}{1+x^2}, \\qquad r(x,y) = \\min\\left\\{\\frac{1+x^2}{1+y^2},\\, 1\\right\\}", "el caso de la Cauchy", "el objetivo del ejemplo: colas muy largas, que la cadena ha de visitar",
                     Fuente(250, "412", 428, "Our goal is to simulate a Markov chain whose stationary distribution is f", "Cauchy"), "24.10 Example", relacion="literal"),
            Ecuacion("X_{i+1} = Y \\ \\text{ con probabilidad } r, \\qquad X_{i+1} = X_i \\ \\text{ con probabilidad } 1-r", "paso de la cadena", "rechazar también cuenta: el valor se repite",
                     Fuente(250, "412", 428, "So the algorithm is to draw", "paso"), "s. n.", relacion="literal"),
            Ecuacion("f(x)\\,p(x,y) = f(y)\\,p(y,x)", "balance detallado", "lo que fluye de x a y es lo que vuelve: por eso f es estacionaria",
                     Fuente(250, "414", 430, "Detailed balance implies that f is a stationary distribution since", "balance detallado"), "(24.7)", relacion="literal")],
        derivacion=["f(x)\\,q(y|x) > f(y)\\,q(x|y) \\quad \\Rightarrow \\quad r(x,y) = \\frac{f(y)}{f(x)}\\,\\frac{q(x|y)}{q(y|x)}, \\quad r(y,x) = 1",
                    "p(x,y) = q(y|x)\\,r(x,y) = \\frac{f(y)}{f(x)}\\,q(x|y) \\quad \\Rightarrow \\quad f(x)\\,p(x,y) = f(y)\\,q(x|y)",
                    "p(y,x) = q(x|y) \\quad \\Rightarrow \\quad f(y)\\,p(y,x) = f(y)\\,q(x|y)",
                    "f(x)\\,p(x,y) = f(y)\\,p(y,x) \\quad \\Rightarrow \\quad \\int f(y)\\,p(y,x)\\,dy = f(x)"],
        intuicion="La cadena camina al azar, pero se resiste a bajar: sube siempre y baja solo a veces, en proporción a lo que pierde. A la larga pasa en cada zona el tiempo que "
                  "le toca según f. Con pasos minúsculos tarda una eternidad en recorrerla; con pasos enormes casi todo lo rechaza.",
        equilibrio="La distribución estacionaria es f, sea cual sea b: lo que b decide es cuánto tarda en notarse. La regla de la obra es aceptar cerca de la mitad de las propuestas.",
        limitaciones=["Los valores son dependientes: mil pasos informan menos que mil datos independientes.", "El comienzo lejos del grueso de f contamina la cadena hasta que lo olvida.",
                      "Que una cadena parezca estable no prueba que haya recorrido toda la distribución."],
        evolucion="Cuando hay conjugación no hace falta: es el beta-binomial (e163). Si la función de distribución se puede invertir, basta la transformada inversa (e177).",
        fuentes=[Fuente(250, "411", 427, "The idea is to construct a Markov chain", "la idea"),
                 Fuente(250, "413", 429, "The middle choice avoids these", "el valor intermedio de b"),
                 Fuente(250, "415", 431, "choose b so that you accept the proposals about 50 percent of the time", "la regla práctica"),
                 Fuente(250, "415", 431, "Gibbs sampling is a way to turn a high-dimensional", "Gibbs")],
        graficos=[FuenteGrafica("reproduce", Fuente(250, "413", 429, "Three Metropolis chains corresponding to", "las tres cadenas"),
                                "FIGURE 24.2", "paso en el horizontal y valor de la cadena en el vertical",
                                "la trayectoria de mil pasos para un valor de b (la figura apila las de b = 0,1, 1 y 10, que aquí son la base y dos escenarios)"),
                  FuenteGrafica("deriva", Fuente(250, "412", 428, "The histogram from the sample does not approximate the true", "el histograma"),
                                "24.10 Example", "valor en el horizontal y densidad en el vertical",
                                "el histograma de la cadena y la densidad de Cauchy del ejemplo, que el texto compara y la obra no dibuja", busqueda=[250, 9802, 492, 776])],
    ),
    escenarios=[
        Escenario("pasos_cortos", "saltos muy cortos (b = 0,1)", {"b": 0.1},
                  "Se acepta casi todo, pero la cadena se arrastra: en mil pasos apenas recorre una parte de la distribución.",
                  cadena=["b pequeño", "propuestas cercanas, r ≈ 1", "se acepta casi todo", "la cadena no explora"],
                  fuente=Fuente(250, "412", 428, "to take small steps", "b = 0,1")),
        Escenario("pasos_largos", "saltos muy largos (b = 10)", {"b": 10.0},
                  "La mayoría de las propuestas cae en las colas y se rechaza: la cadena se queda clavada en el mismo valor muchos pasos.",
                  cadena=["b grande", "propuestas en las colas, r pequeña", "se rechaza casi todo", "la cadena se atasca"],
                  fuente=Fuente(250, "413", 429, "at its current position. The result is that the chain", "b = 10")),
        Escenario("histograma", "el histograma de la cadena con b = 1", {"densidad": 1.0},
                  "El histograma de mil pasos sigue ya la forma de la Cauchy, con irregularidades: los valores seguidos se parecen entre sí.",
                  cadena=["b intermedio", "acepta y explora", "el tiempo en cada zona imita a f", "histograma cercano a la densidad"],
                  fuente=Fuente(250, "413", 429, "extremes and results in a Markov chain sample that better represents the", "b = 1")),
        Escenario("cadena_mas_larga", "cinco mil pasos y b = 3", {"densidad": 1.0, "n": 5000.0, "b": 3.0},
                  "Con más pasos y aceptando cerca de la mitad, el histograma se ajusta mejor: la media de cualquier función de la cadena converge a su valor bajo f.",
                  cadena=["↑N", "ley de los grandes números para cadenas", "las medias de la cadena convergen", "histograma más fiel"],
                  fuente=Fuente(250, "411", 427, "This works because there is a law of large numbers for Markov chains", "convergencia")),
    ],
    verificaciones=[
        Verificacion("balance detallado en una malla", _v_balance),
        Verificacion("cadenas largas frente a la Cauchy", _v_cadena_larga),
        Verificacion("tasa de aceptación: integral y simulación", _v_aceptacion),
        Verificacion("las tres cadenas de la figura 24.2", _v_tres_b),
        Verificacion("Gibbs da la normal bivariada", _v_gibbs),
    ],
)
