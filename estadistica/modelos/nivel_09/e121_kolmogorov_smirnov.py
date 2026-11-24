"""simuladores/estadistica/modelos/nivel_09/e121_kolmogorov_smirnov.py — bondad de ajuste con la función de distribución empírica (sección IX).

Una muestra de n datos y la hipótesis H₀: F = F₀, con F₀ normal de media y desviación dadas:
  F̂_n(x) = (1/n) Σ I(X_i ≤ x)     K_n = √n · sup|F̂_n − F₀| (Kolmogórov-Smirnov)
  A_n² = n ∫ (F̂_n − u)²/[u(1−u)] du (Anderson-Darling)     P(K > x) = 2 Σ (−1)^{j+1} e^{−2j²x²}
  banda de confianza (DKW): F̂_n ± √[log(2/α)/(2n)]     gráfico cuantil-cuantil y su correlación R_n
Reúne los temas e120 (gráfico cuantil-cuantil), e121 (Kolmogórov-Smirnov) y e122 (Shapiro-Wilk, por la correlación del gráfico).
"""

import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_POBLACIONES = (("normal", 10.0, 2.0), ("exponencial", 1.0, 1.0))        # nombre, media y desviación: son las de F₀
_Z = NormalDist()


@lru_cache(maxsize=256)
def _muestra(pob, n, semilla):
    g = np.random.default_rng(semilla)
    x = g.normal(10.0, 2.0, n) if pob == 0 else g.exponential(1.0, n)
    return np.sort(x)


def ks(u):
    """sup|F̂_n(x) − x| de los u ordenados en [0, 1]."""
    n = len(u)
    i = np.arange(1, n + 1)
    return float(max((i / n - u).max(), (u - (i - 1) / n).max()))


def cola_k(x, terminos=100):
    """P(K > x), el límite de la distribución de Kolmogórov-Smirnov."""
    if x < 0.2:
        return 1.0
    j = np.arange(1, terminos + 1)
    return float(np.clip(2 * np.sum((-1.0) ** (j + 1) * np.exp(-2 * j ** 2 * x * x)), 0, 1))


@lru_cache(maxsize=64)
def critico_k(a):
    lo, hi = 0.2, 4.0
    for _ in range(60):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if cola_k(c) > a else (lo, c)
    return lo


def anderson(u):
    """A_n² con la forma cerrada de la integral."""
    n = len(u)
    u = np.clip(u, 1e-15, 1 - 1e-15)
    i = np.arange(1, n + 1)
    return float(-n - np.sum((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))) / n)


@lru_cache(maxsize=256)
def _cuantiles(n):
    return np.array([_Z.inv_cdf(i / (n + 1)) for i in range(1, n + 1)])


def _corr(x, q):
    """Correlación de cada fila de x (ordenada) con q."""
    dx, dq = x - x.mean(axis=-1, keepdims=True), q - q.mean()
    return (dx * dq).sum(axis=-1) / np.sqrt((dx ** 2).sum(axis=-1) * (dq ** 2).sum())


@lru_cache(maxsize=256)
def _nula_r(n):
    """4000 valores de R_n con datos normales: su distribución bajo H₀ no depende de μ ni de σ."""
    g = np.random.default_rng(1965)
    return np.sort(_corr(np.sort(g.standard_normal((4000, n)), axis=1), _cuantiles(n)))


def _leer(p):
    pob = min(1, max(0, int(round(p["poblacion"]))))
    return pob, int(round(p["n"])), int(round(p["semilla"])), p["alfa"] / 100


def _resultados(p):
    pob, n, s, a = _leer(p)
    x = _muestra(pob, n, s)
    _nom, mu, sd = _POBLACIONES[pob]
    u = D.cdf_normal(x, mu, sd)
    d = ks(u)
    r = float(_corr(x[None, :], _cuantiles(n))[0])
    return {"distancia sup|F̂ − F₀|": d, "estadístico K = √n·sup": math.sqrt(n) * d, "valor crítico de K": critico_k(a),
            "valor-p de Kolmogórov-Smirnov": cola_k(math.sqrt(n) * d), "estadístico de Anderson-Darling": anderson(u),
            "semiancho de la banda de confianza": math.sqrt(math.log(2 / a) / (2 * n)),
            "correlación del gráfico cuantil-cuantil": r,
            "valor-p de la correlación": float((np.searchsorted(_nula_r(n), r) + 1) / 4001)}


def _curvas(p):
    pob, n, s, a = _leer(p)
    x = _muestra(pob, n, s)
    nom, mu, sd = _POBLACIONES[pob]
    r = _resultados(p)
    nota = (f"{n} datos de una población {nom}\n"
            f"K = {r['estadístico K = √n·sup']:.2f} (crítico {r['valor crítico de K']:.2f}),  valor-p {r['valor-p de Kolmogórov-Smirnov']:.3f}\n"
            f"cuantiles: correlación {r['correlación del gráfico cuantil-cuantil']:.4f}, valor-p {r['valor-p de la correlación']:.4f}")
    if p["cuantiles"] >= 0.5:
        q = _cuantiles(n)
        z = np.array([q[0], q[-1]])
        return {"lineas": {"recta $\\mu + \\sigma z$": (z, mu + sd * z, config.ROJO)},
                "puntos": [(float(u), float(v), "") for u, v in zip(q, x)], "anotacion": nota}
    eps = r["semiancho de la banda de confianza"]
    margen = 0.12 * (x[-1] - x[0])
    ex = np.concatenate([[x[0] - margen], np.repeat(x, 2), [x[-1] + margen]])
    e = np.concatenate([[0.0, 0.0], np.repeat(np.arange(1, n + 1) / n, 2)])
    g = np.linspace(ex[0], ex[-1], 200)
    return {"lineas": {"distribución empírica $\\hat F_n$": (ex, e, config.AZUL2),
                       f"banda de confianza de {100 * (1 - a):.0f}%": (np.concatenate([ex, [np.nan], ex]),
                                                                    np.concatenate([np.minimum(e + eps, 1), [np.nan], np.maximum(e - eps, 0)]), config.GRIS),
                       "$F_0$: normal": (g, D.cdf_normal(g, mu, sd), config.ROJO)},
            "anotacion": nota}


def _ecuaciones_calibradas(p):
    pob, n, _s, a = _leer(p)
    r = _resultados(p)
    k = r["estadístico K = √n·sup"]
    return [f"K_n = \\sqrt{{{n}}} \\times {r['distancia sup|F̂ − F₀|']:.4f} = {k:.3f}",
            f"P(K > {k:.3f}) = 2\\,\\sum_{{j}} (-1)^{{j+1}} e^{{-2 j^2 ({k:.3f})^2}} = {r['valor-p de Kolmogórov-Smirnov']:.4f}",
            f"\\epsilon_n = \\sqrt{{\\frac{{1}}{{2\\,({n})}}\\,\\log\\frac{{2}}{{{a:g}}}}} = {r['semiancho de la banda de confianza']:.4f}",
            f"R_n = {r['correlación del gráfico cuantil-cuantil']:.4f}, \\qquad A_n^2 = {r['estadístico de Anderson-Darling']:.3f}"]


_P0 = {"poblacion": 0.0, "n": 50.0, "semilla": 4.0, "alfa": 5.0, "cuantiles": 0.0}


def _v_banda():
    """La banda de 95% de Wasserman con 799 datos (0,048) y su cobertura de toda la curva F a la vez."""
    eps = math.sqrt(math.log(2 / 0.05) / (2 * 799))
    g, reps, n = np.random.default_rng(99), 4000, 50
    u = np.sort(g.random((reps, n)), axis=1)
    i = np.arange(1, n + 1)
    sup = np.maximum((i / n - u).max(axis=1), (u - (i - 1) / n).max(axis=1))
    cubre = float(np.mean(sup <= math.sqrt(math.log(40) / (2 * n))))
    return abs(eps - 0.048) < 5e-4 and cubre >= 0.95 - 4 * math.sqrt(0.0475 / reps), f"ε con n = 799: {eps:.3f} (0,048); la banda contiene a toda F en el {100 * cubre:.1f}% de 4000 muestras"


def _v_limite():
    """La serie de P(K > x) frente a 4000 estadísticos simulados con n = 400, y el crítico clásico 1,358."""
    g, reps, n = np.random.default_rng(1933), 4000, 400
    u = np.sort(g.random((reps, n)), axis=1)
    i = np.arange(1, n + 1)
    k = math.sqrt(n) * np.maximum((i / n - u).max(axis=1), (u - (i - 1) / n).max(axis=1))
    peor = max(abs(float(np.mean(k > c)) - cola_k(c)) for c in (0.7, 0.9, 1.1, 1.358))
    return peor < 0.03 and abs(critico_k(0.05) - 1.3581) < 1e-3, f"diferencia máxima {peor:.3f} entre la serie y la simulación; crítico al 5%: {critico_k(0.05):.4f}"


def _v_anderson():
    """La forma cerrada de A² frente a la integral numérica de su definición."""
    peor = 0.0
    for s in (1, 2, 3):
        u = np.sort(np.random.default_rng(s).random(20))
        borde = np.concatenate([[0.0], u, [1.0]])
        total = 0.0
        for j in range(21):                                        # tramo a tramo: F̂ = j/20 es constante
            x = np.linspace(max(borde[j], 1e-12), min(borde[j + 1], 1 - 1e-12), 20001)
            f = (j / 20 - x) ** 2 / (x * (1 - x))
            total += float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(x)))
        peor = max(peor, abs(20 * total - anderson(u)))
    return peor < 1e-2, f"tres muestras: integral por trapecios frente a la forma cerrada, diferencia máxima {peor:.1e}"


def _v_sin_parametros():
    """K_n y R_n no dependen de la normal de que salgan los datos: cambiar μ y σ no los mueve."""
    x = np.sort(np.random.default_rng(5).standard_normal(40))
    u1, u2 = D.cdf_normal(x), D.cdf_normal(3 + 7 * x, 3, 7)
    r1, r2 = float(_corr(x[None, :], _cuantiles(40))[0]), float(_corr((3 + 7 * x)[None, :], _cuantiles(40))[0])
    return abs(ks(u1) - ks(u2)) < 1e-12 and abs(r1 - r2) < 1e-12, f"N(0,1) y N(3, 49) con los mismos z: K y R idénticos (R = {r1:.4f})"


def _v_potencia():
    """Con datos exponenciales, la correlación del gráfico rechaza más a menudo que Kolmogórov-Smirnov; con normales, las dos el 5%."""
    g, reps, n = np.random.default_rng(17), 1500, 50
    i = np.arange(1, n + 1)
    c_r, c_k = float(np.quantile(_nula_r(n), 0.05)), critico_k(0.05)
    f = {}
    for nom, x, mu, sd in (("normal", g.normal(10, 2, (reps, n)), 10, 2), ("exponencial", g.exponential(1, (reps, n)), 1, 1)):
        x = np.sort(x, axis=1)
        u = D.cdf_normal(x.ravel(), mu, sd).reshape(x.shape)
        k = math.sqrt(n) * np.maximum((i / n - u).max(axis=1), (u - (i - 1) / n).max(axis=1))
        f[nom] = (float(np.mean(k > c_k)), float(np.mean(_corr(x, _cuantiles(n)) < c_r)))
    ok = 0.02 < f["normal"][0] < 0.075 and abs(f["normal"][1] - 0.05) < 0.025 and f["exponencial"][1] > max(0.95, f["exponencial"][0])
    return ok, (f"n = 50 al 5%: con normales rechazan {100 * f['normal'][0]:.1f}% (K) y {100 * f['normal'][1]:.1f}% (R); "
                f"con exponenciales, {100 * f['exponencial'][0]:.0f}% (K) y {100 * f['exponencial'][1]:.0f}% (R)")


_KN = "sec. 9.3"                                                  # la edición de Knight de la biblioteca no imprime folio

MODELO = Modelo(
    id="e121", nivel=9, nombre="Kolmogórov-Smirnov y el gráfico cuantil-cuantil",
    xlabel="$x$ (o cuantil de la N(0, 1))", ylabel="Función de distribución (o dato ordenado)",
    parametros=[
        Parametro("poblacion", _P0["poblacion"], 0, 1, 1, "Población (0 normal, 1 exponencial)", grupo="datos", unidad="",
                  definicion="de dónde salen los datos: con 0, H₀ es cierta; con 1, es falsa"),
        Parametro("n", _P0["n"], 10, 200, 5, "Tamaño de muestra n", grupo="datos", unidad="datos", definicion="datos de la muestra"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué muestra al azar se toma"),
        Parametro("alfa", _P0["alfa"], 1, 20, 1, "Nivel de significancia α", grupo="prueba", unidad="%", definicion="nivel de la prueba y complemento de la confianza de la banda"),
        Parametro("cuantiles", _P0["cuantiles"], 0, 1, 1, "Gráfico cuantil-cuantil (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0, la distribución empírica y su banda; con 1, los datos ordenados contra los cuantiles de la normal"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se comprueba que unos datos vienen de una distribución dada, por ejemplo que unos residuos son normales?",
        contexto="La función de distribución empírica se acerca a la verdadera cuando crece la muestra. Las pruebas de bondad de ajuste miden cuánto se separa de la que se "
                 "supone; el gráfico cuantil-cuantil hace lo mismo a ojo y su correlación lo convierte en prueba.",
        autores="Kolmogórov, Smirnov, Cramér, Von Mises, Anderson y Darling dan nombre a los estadísticos; Shapiro y Wilk (1965) y Shapiro y Francia (1972), a las pruebas de "
                "correlación. Exposición de Knight y de Wasserman.",
        supuestos=["Datos independientes de una distribución continua.", "F₀ está dada: su media y su desviación no se estiman con los datos.",
                   "El valor-p de Kolmogórov-Smirnov es el asintótico."],
        variables=[("F̂_n", "distribución empírica — endógena"), ("F₀", "normal que se contrasta"), ("K_n, A_n², R_n", "estadísticos — endógenos"), ("n, α", "diseño — exógenas")],
        ecuaciones=[
            Ecuacion("\\hat F_n(x) = \\frac{1}{n}\\,\\sum_{i=1}^{n} I(X_i \\leq x)", "función de distribución empírica", "la proporción de datos que no pasa de x",
                     Fuente(250, "97", 113, "The empirical distribution function", "distribución empírica"), "(7.1)", relacion="literal"),
            Ecuacion("K_n = \\sqrt n\\,\\sup_x |\\hat F_n(x) - x|", "estadístico de Kolmogórov-Smirnov", "la mayor distancia vertical, tras llevar los datos a [0, 1] con F₀",
                     Fuente(733, _KN, 465, "Now define the test statistics", "Kolmogórov-Smirnov"), "s. n.", relacion="literal"),
            Ecuacion("P(K > x) = 2\\,\\sum_{j=1}^{\\infty} (-1)^{j+1}\\,e^{-2 j^2 x^2}", "distribución límite", "no depende de F₀: sirve para cualquier distribución continua",
                     Fuente(733, _KN, 466, "Thus we have, for example, for the Kolmogorov", "distribución límite"), "s. n.", relacion="literal"),
            Ecuacion("A_n^2 = n\\,\\int_0^1 \\frac{(\\hat F_n(x) - x)^2}{x\\,(1-x)}\\,dx", "estadístico de Anderson-Darling", "pesa más las colas",
                     Fuente(733, _KN, 466, "which is called the Anderson-Darling statistic", "Anderson-Darling"), "s. n.", relacion="literal"),
            Ecuacion("P\\left(\\sup_x |F(x) - \\hat F_n(x)| > \\epsilon\\right) \\leq 2\\,e^{-2 n \\epsilon^2}, \\qquad \\epsilon_n = \\sqrt{\\frac{1}{2n}\\,\\log\\frac{2}{\\alpha}}", "banda de confianza (DKW)", "una banda que contiene a toda la curva F con probabilidad 1 − α",
                     Fuente(250, "99", 115, "From the DKW inequality, we can construct a confidence set as follows", "banda DKW"), "(7.2)", relacion="literal"),
            Ecuacion("X_{(i)} \\approx \\mu + \\sigma\\,E_0(X_{(i)}), \\qquad E_0(X_{(i)}) \\approx F_0^{-1}\\left(\\frac{i}{n+1}\\right)", "gráfico cuantil-cuantil", "si H₀ es cierta los puntos caen cerca de una recta de pendiente σ",
                     Fuente(733, _KN, 468, "two common approximations", "cuantiles"), "s. n.", relacion="literal"),
            Ecuacion("R_n = r(X_n,\\, E_0(X_n))", "correlación del gráfico", "cercana a 1 si H₀ es cierta; su distribución se halla por simulación",
                     Fuente(733, _KN, 469, "we define the test statistic", "correlación"), "s. n.", relacion="literal")],
        derivacion=["Y_i = F_0(X_i) \\sim U(0,1) \\quad \\text{si } H_0 \\text{ es cierta}",
                    "E[\\hat F_n(x)] = F(x), \\qquad Var[\\hat F_n(x)] = \\frac{F(x)(1-F(x))}{n}",
                    "\\sup_x |\\hat F_n(x) - F(x)| \\to 0",
                    "2\\,e^{-2 n \\epsilon^2} = \\alpha \\quad \\Rightarrow \\quad \\epsilon_n = \\sqrt{\\frac{1}{2n}\\,\\log\\frac{2}{\\alpha}}"],
        intuicion="La escalera empírica y la curva supuesta se parecen más cuanto más datos hay, si la hipótesis es cierta. La distancia mayor, multiplicada por la raíz de n, tiene "
                  "entonces una distribución que no depende de qué curva se contrastó.",
        equilibrio="Con H₀ cierta, K_n se estabiliza; con H₀ falsa, la distancia no baja de un mínimo y K_n crece como la raíz de n.",
        limitaciones=["Si la media y la desviación se estiman con los mismos datos, los valores críticos de K cambian (la corrección de Lilliefors no está en la biblioteca: pendiente).",
                      "No rechazar no prueba normalidad: con pocos datos la prueba ve poco.", "Con muchísimos datos se rechaza por desviaciones sin importancia.",
                      "Las poblaciones y las muestras son simuladas (calibración ilustrativa)."],
        evolucion="Con datos en categorías se usa la ji-cuadrado (e113). Los residuos de una regresión se examinan con el mismo gráfico (e150). La banda es la versión para toda la "
                  "curva del intervalo de confianza (e91).",
        fuentes=[Fuente(250, "98", 114, "The Glivenko-Cantelli Theorem", "la empírica converge"),
                 Fuente(733, _KN, 467, "falling close to a line whose slope is σ and whose y-intercept is µ", "el gráfico"),
                 Fuente(733, _KN, 470, "correlation between the order", "Shapiro-Wilk")],
        referencias=["Los pasajes de Knight se citan por sección: la edición de la biblioteca no imprime número de página."],
        graficos=[FuenteGrafica("reproduce", Fuente(250, "98", 114, "line is the empirical distribution function. The lines above and below the middle", "la empírica y su banda"),
                                "FIGURE 7.1", "x en el horizontal y la función de distribución en el vertical",
                                "la distribución empírica y su banda de 95%, con datos simulados en lugar de los 799 tiempos de la obra; se añade F₀"),
                  FuenteGrafica("reproduce", Fuente(733, _KN, 467, "Normal probability plot with normally distributed data", "el gráfico de probabilidad normal"),
                                "Figure 9.2", "cuantiles de la N(0, 1) en el horizontal y datos ordenados en el vertical",
                                "con cuantiles = 1: cincuenta datos normales ordenados contra sus cuantiles, y la recta μ + σz que da el texto"),
                  FuenteGrafica("reproduce", Fuente(733, _KN, 468, "Normal probability plot with non-normally distributed data", "con datos exponenciales"),
                                "Figure 9.3", "cuantiles de la N(0, 1) en el horizontal y datos ordenados en el vertical",
                                "con cuantiles = 1 y población exponencial: la curvatura delata que no es normal")],
    ),
    escenarios=[
        Escenario("exponencial", "los datos son exponenciales", {"poblacion": 1.0},
                  "La empírica empieza en 0 y la normal ya lleva 0,16 acumulado ahí: la distancia crece, pero con 50 datos K = 1,18 no llega al "
                  "crítico 1,36 (en la mayoría de las muestras de este tamaño no llega); la correlación del gráfico, 0,875, sí rechaza.",
                  cadena=["H₀ falsa", "la empírica se separa de F₀ en las colas", "↑ distancia", "↑K, ↓ correlación"],
                  fuente=Fuente(733, _KN, 464, "the Yi ’s will not have a Uniform distribution", "H₀ falsa")),
        Escenario("cuantiles_normal", "gráfico cuantil-cuantil con datos normales", {"cuantiles": 1.0},
                  "Los datos ordenados caen cerca de la recta de pendiente 2 y ordenada 10: las colas bailan un poco, como en cualquier muestra de cincuenta.",
                  cadena=["datos normales", "dato ordenado ≈ μ + σ·cuantil", "puntos cerca de la recta", "correlación cercana a 1"],
                  fuente=Fuente(733, _KN, 467, "we should expect to see these points", "puntos en la recta")),
        Escenario("cuantiles_exponencial", "gráfico cuantil-cuantil con datos exponenciales", {"poblacion": 1.0, "cuantiles": 1.0},
                  "Los puntos forman una curva: la cola izquierda se aplasta en cero y la derecha se dispara.",
                  cadena=["datos asimétricos", "cola derecha larga", "curvatura en el gráfico", "↓ correlación: se rechaza"],
                  fuente=Fuente(733, _KN, 468, "in H0 then we would expect to see some curvature", "curvatura")),
        Escenario("mas_datos", "datos exponenciales, cuatro veces más (n = 200)", {"poblacion": 1.0, "n": 200.0},
                  "La banda se estrecha a la mitad, de 0,192 a 0,096, y deja fuera a la normal: la distancia no baja y K, que la multiplica por la raíz de n, pasa del crítico.",
                  cadena=["↑n", "la empírica se acerca a la F verdadera", "la distancia a F₀ no baja de 0,16", "↑K: se rechaza"],
                  fuente=Fuente(250, "98", 114, "The Glivenko-Cantelli Theorem", "la empírica converge a la F verdadera")),
    ],
    verificaciones=[
        Verificacion("la banda DKW: 0,048 con 799 datos, y su cobertura", _v_banda),
        Verificacion("la distribución límite de Kolmogórov frente a simulación", _v_limite),
        Verificacion("Anderson-Darling: forma cerrada e integral", _v_anderson),
        Verificacion("los estadísticos no dependen de μ ni de σ", _v_sin_parametros),
        Verificacion("tamaño y potencia de las dos pruebas", _v_potencia),
    ],
)
