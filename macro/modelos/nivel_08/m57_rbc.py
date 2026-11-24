"""simuladores/macro/modelos/nivel_08/m57_rbc.py — ciclos reales: el modelo RBC log-lineal (nivel 8).

El modelo de Romer (2011, cap. 5): tecnología Ã = ρA·Ã(−1) + ε, hogares que eligen consumo y trabajo, y las reglas
log-lineales (5.43), (5.44) y (5.53) con los coeficientes que salen de sus condiciones de primer orden (_rbc.py).
El producto es (5.54) y la inversión, lo que deja la identidad Y = C + I + G.

Procedencia: Romer (2011, pp. 207-213), en la biblioteca; calibración de la p. 211.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_08 import _rbc
import config


def _sol(p):
    return _rbc.resolver(p["alpha_n"], p["eta"], p["rho_a"], delta=p["delta"], g_y=p["g_y"])


def _impacto(p):
    """Respuestas de impacto (K̃ = 0) por punto de tecnología: y, c, i."""
    s = _sol(p)
    y = p["alpha_n"] * (1 + s["aLA"])
    return y, s["aCA"], (y - s["c_y"] * s["aCA"]) / s["i_y"]


def _simular(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    rng = np.random.default_rng(int(round(p["semilla"])))
    eps = rng.normal(0.0, p["sigma_a"], T + 1)
    a = np.zeros(T + 1)
    for t in range(1, T + 1):
        a[t] = p["rho_a"] * a[t - 1] + eps[t]
    y, l, c, i, k = _rbc.sendas(a, 0.0, _sol(p))
    return np.arange(T + 1), a, y, l, c, i, k


def _curvas(p):
    t, a, y, l, c, i, k = _simular(p)
    iy, ic, ii = _impacto(p)
    return {"lineas": {"inversión $i_t$ (la más volátil)": (t, i, config.ROJO),
                       "producto $y_t$": (t, y, config.AZUL2),
                       "consumo $c_t$ (el más suave)": (t, c, config.VERDE),
                       "tecnología $a_t$ (el impulso)": (t, a, config.GRIS)},
            "anotacion": (f"impacto por punto de tecnología: $y = {iy:.2f}$\n"
                          f"$c = a_{{CA}} = {ic:.2f}$, $i = {ii:.2f}$\n"
                          "ciclo sin dinero: solo tecnología y elecciones óptimas")}


def _resultados(p):
    t, a, y, l, c, i, k = _simular(p, T=2000)
    iy, ic, ii = _impacto(p)
    return {"impacto en el producto (1−α)(1+aLA)": iy,
            "impacto en el consumo aCA": ic,
            "impacto en la inversión": ii,
            "σ_i/σ_y simulada": float(np.std(i) / np.std(y)),
            "σ_c/σ_y simulada": float(np.std(c) / np.std(y)),
            "sd(y) simulada (%)": float(np.std(y)),
            "autocorr(y)": float(np.corrcoef(y[:-1], y[1:])[0, 1]),
            "autocorr(a) del impulso": float(np.corrcoef(a[:-1], a[1:])[0, 1])}


def _ecuaciones_calibradas(p):
    s = _sol(p)
    return [f"$\\tilde C_t = {s['aCK']:.2f}\\,\\tilde K_t + {s['aCA']:.2f}\\,\\tilde A_t$",
            f"$\\tilde L_t = {s['aLK']:.2f}\\,\\tilde K_t + {s['aLA']:.2f}\\,\\tilde A_t$",
            f"$\\tilde K_{{t+1}} = {s['bKK']:.2f}\\,\\tilde K_t + {s['bKA']:.2f}\\,\\tilde A_t$"]


_P0 = {"rho_a": 0.9, "sigma_a": 1.0, "eta": 2.0, "alpha_n": 0.67,
       "g_y": 0.2, "delta": 0.025, "T": 60.0, "semilla": 42.0}


def _v_coeficientes():
    s = _rbc.resolver(2 / 3, 2.0, 0.95)
    obra = {"aLA": 0.35, "aLK": -0.31, "aCA": 0.38, "aCK": 0.59, "bKA": 0.08, "bKK": 0.95}
    # la obra da dos decimales: media unidad del último, 0,005, más el redondeo de bKK (0,945)
    return all(abs(s[k] - v) < 0.0055 for k, v in obra.items()), \
        ("con la calibración de la p. 211, la solución da aLA = {aLA:.2f}, aLK = {aLK:.2f}, aCA = {aCA:.2f}, "
         "aCK = {aCK:.2f}, bKA = {bKA:.2f} y bKK = {bKK:.3f}: los coeficientes que publica la obra".format(**s))


def _v_jerarquia():
    t, a, y, l, c, i, k = _simular(_P0, T=2000)
    ri, rc = float(np.std(i) / np.std(y)), float(np.std(c) / np.std(y))
    return ri > 1 > rc, (f"σ_i/σ_y = {ri:.2f} y σ_c/σ_y = {rc:.2f}: la inversión varía más que el producto y el "
                         "consumo menos, sin imponerlo: sale de las elecciones óptimas")


def _v_identidad():
    s = _sol(_P0)
    t, a, y, l, c, i, k = _simular(_P0)
    res = np.max(np.abs(y - (s["c_y"] * c + s["i_y"] * i)))
    # la inversión que deja la identidad es la que acumula el capital en (5.53)
    crece = np.exp(_rbc.N + _rbc.G)
    inv = (crece * k[1:] - (1 - _P0["delta"]) * k[:-1]) / (crece - 1 + _P0["delta"])
    return res < 1e-12 and np.max(np.abs(inv - i[:-1])) < 1e-9, \
        "y = (C/Y)c + (I/Y)i en toda la muestra, y esa inversión es la que mueve el capital de (5.53)"


def _v_euler():
    s = _sol(_P0)
    rng = np.random.default_rng(7)
    k0, a0 = rng.normal(size=50), rng.normal(size=50)
    k1, a1 = s["bKK"] * k0 + s["bKA"] * a0, _P0["rho_a"] * a0            # valores esperados
    c0, c1 = s["aCK"] * k0 + s["aCA"] * a0, s["aCK"] * k1 + s["aCA"] * a1
    l1 = s["aLK"] * k1 + s["aLA"] * a1
    res = np.max(np.abs(c0 - (c1 - s["phi"] * (a1 + l1 - k1))))
    return res < 1e-12, f"las reglas cumplen la ecuación de Euler (5.23) log-lineal en 50 estados (residuo {res:.1e})"


MODELO = Modelo(
    id="m57", nivel=8,
    nombre="Ciclos reales (RBC)",
    xlabel="Período $t$", ylabel="Desviaciones (%)",
    parametros=[
        Parametro("rho_a", _P0["rho_a"], 0.0, 0.98, 0.02, "Persistencia del impulso ρ_a", grupo="impulso",
                  definicion="fracción de la productividad que pasa al período siguiente"),
        Parametro("sigma_a", _P0["sigma_a"], 0.3, 3, 0.1, "Volatilidad tecnológica σ_a", grupo="impulso",
                  unidad="%",
                  definicion="desviación estándar del shock de productividad"),
        Parametro("eta", _P0["eta"], 0.2, 3, 0.1, "Elasticidad del trabajo η", grupo="propagación",
                  definicion="(1 − ℓ*)/ℓ*: cuánto responde el trabajo al salario, con el consumo dado"),
        Parametro("alpha_n", _P0["alpha_n"], 0.5, 0.8, 0.01, "Participación del trabajo α_n", grupo="tecnología",
                  definicion="1 − α, elasticidad del producto respecto del trabajo"),
        Parametro("semilla", _P0["semilla"], 1, 999, 1, "Semilla (reproducibilidad)", grupo="experimento",
                  definicion="fija la historia de shocks que se sortea"),
        Parametro("T", _P0["T"], 30, 120, 5, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
        Parametro("g_y", _P0["g_y"], 0.0, 0.4, 0.05, "Gasto público en el producto G/Y", grupo="estructura",
                  definicion="participación del gasto público en la senda equilibrada"),
        Parametro("delta", _P0["delta"], 0.01, 0.1, 0.005, "Depreciación δ", grupo="estructura",
                  definicion="fracción del capital que se desgasta por trimestre"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Puede el ciclo económico ser la respuesta EFICIENTE a la tecnología — sin dinero, rigideces ni fallas que corregir?",
        variables=[("Ã", "tecnología AR(1) — el único impulso"),
                   ("L̃, Ỹ", "trabajo y producto — respuestas óptimas, (5.44) y (5.54)"),
                   ("C̃, I", "consumo suave e inversión volátil — cómo se reparte el choque"),
                   ("K̃", "capital heredado, que se mueve con (5.53)")],
        derivacion=[("\\tilde L_t = a_{LK}\\tilde K_t + a_{LA}\\tilde A_t \\;\\;(5.44), \\quad a_{CA} + "
                     "\\Big(\\frac{\\ell^*}{1-\\ell^*}+\\alpha\\Big)a_{LA} = 1-\\alpha \\;\\;(5.49)"),
                    "\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t) \\;\\;(5.54)",
                    ("\\Rightarrow\\; \\tilde Y_t = [\\alpha+(1-\\alpha)a_{LK}]\\tilde K_t + "
                     "(1-\\alpha)(1+a_{LA})\\tilde A_t")],
        contexto=("Kydland y Prescott (1982) hicieron la pregunta más incómoda posible: ¿y si el ciclo NO es "
                  "una falla? Tomaron el modelo de crecimiento (m26-m29), le pusieron shocks de productividad "
                  "(los ε de m17, ahora con nombre) y agentes que optimizan: las fluctuaciones salen como "
                  "respuesta de equilibrio, sin dinero, sin Phillips y sin demanda agregada. Galí (2008, cap. "
                  "1, pp. 2-3) resume la provocación en tres tesis: el ciclo es eficiente, lo mueve la "
                  "tecnología y el dinero cuenta poco; y en un método (equilibrio, optimización, calibración) "
                  "que el nuevo keynesianismo de m56 heredó."),
        autores=("Kydland y Prescott (1982), según Galí (2008); la versión log-lineal que se resuelve es la de"
                 " Romer (2011, cap. 5)."),
        supuestos=[
            "El impulso es SOLO tecnológico (Ã): medible como residuo de Solow (m29), con todos "
            "sus problemas; el gasto público se queda en su senda.",
            ("Utilidad logarítmica en consumo y en ocio: la elasticidad del trabajo es η = (1 − ℓ*)/ℓ*; la "
             "evidencia micro halla una elasticidad baja (Romer, p. 228)."),
            "Sin dinero ni rigideces: la neutralidad es total e instantánea (m59 lo usa como "
            "banco de pruebas).",
            "Aproximación log-lineal alrededor de la senda de crecimiento equilibrado, resuelta "
            "por coeficientes indeterminados.",
        ],
        ecuaciones=[
            Ecuacion("\\tilde C_t = a_{CK}\\tilde K_t + a_{CA}\\tilde A_t, \\quad \\tilde L_t = a_{LK}\\tilde K_t + a_{LA}\\tilde A_t",
                     "las reglas de consumo y trabajo",
                     "el hogar decide con lo que hay: el capital heredado y la tecnología de hoy; los "
                     "coeficientes salen de sus condiciones de primer orden.",
                     fuente=Fuente(378, "207", 229, "the rules for consumption and employment must take",
                                   "C̃ = aCK K̃ + aCA Ã + aCG G̃ y L̃ = aLK K̃ + aLA Ã + aLG G̃"), numero="(5.44)",
                     relacion="literal",
                     notacion="(5.43) y (5.44) juntas, con G̃ = 0"),
            Ecuacion("a_{CA} + \\left(\\frac{\\ell^*}{1-\\ell^*} + \\alpha\\right) a_{LA} = 1-\\alpha",
                     "la condición intratemporal",
                     "una mejora de la tecnología sube el salario: el hogar trabaja más, consume más o las "
                     "dos cosas, y la elasticidad del trabajo dice cuánto de cada una.",
                     fuente=Fuente(378, "209", 231, "Now consider an increase in",
                                   "el salario sube con la tecnología y el hogar responde"), numero="(5.49)",
                     relacion="literal",
                     notacion="(1 − ℓ*)/ℓ* → η"),
            Ecuacion("\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t)",
                     "el producto",
                     "el trabajo óptimo amplifica el choque: con la calibración de la obra, un punto de "
                     "tecnología sube el producto 0,90.",
                     fuente=Fuente(378, "211", 233, "into the log-linearized version of the production function to find the",
                                   "la función de producción log-lineal"), numero="(5.54)",
                     relacion="literal"),
            Ecuacion("\\tilde K_{t+1} = b_{KK}\\tilde K_t + b_{KA}\\tilde A_t",
                     "la acumulación de capital",
                     "la inversión es lo que queda del producto tras el consumo y el gasto público, y por "
                     "eso es la más volátil.",
                     fuente=Fuente(378, "210", 232, "are complicated functions of the parameters of the model and",
                                   "los b son funciones de los parámetros y de los a"), numero="(5.53)",
                     relacion="literal",
                     notacion="con G̃ = 0"),
        ],
        intuicion=("El RBC lee la recesión como se lee una mala cosecha: la tecnología rinde menos, trabajar "
                   "vale menos la pena, y la respuesta EFICIENTE es producir, invertir y trabajar menos. Si "
                   "esa lectura es correcta, estabilizar el ciclo sobra. El NK responde: la mala cosecha no "
                   "explica por qué el dinero mueve al producto (m59)."),
        equilibrio=(("Cada choque tiene una respuesta óptima única: las reglas cumplen la condición "
        "intratemporal (5.48)-(5.49) y la ecuación de Euler (5.23), comprobadas; el sistema "
        "es estable porque 0 < bKK < 1.")),
        limitaciones=[
            ("La elasticidad del trabajo que hallan los estudios micro es baja (Romer, p. 228): sin trabajo "
             "elástico la amplificación cae (escenario incluido)."),
            ("¿Qué ES un shock tecnológico negativo? Cuesta identificar innovaciones del tamaño de los saltos "
             "del residuo de Solow, que además se mueve por otras causas (Romer, p. 227)."),
            "Propaga poco: la autocorrelación del producto es casi la del impulso (m61).",
            "El dinero es un velo total: la evidencia de efectos reales del dinero dice lo contrario (m59).",
        ],
        evolucion=("m58 aísla su respuesta al impulso, m59 enfrenta la neutralidad del dinero con la rigidez "
                   "de Calvo, m60 compara multiplicadores fiscales y m61 expone el problema de propagación."),
        fuentes=[Fuente(378, "206", 228, "investment varies much more than consumption, and employment and hours are strongly procyclical",
                        "la jerarquía de volatilidades que el modelo debe reproducir"),
                 Fuente(247, "508", 509, "does a good job of fitting the key business cycle facts",
                        "el RBC frente a los hechos del ciclo")],
        graficos=[FuenteGrafica("deriva", Fuente(378, "207", 229, "the rules for consumption and employment must take",
                                       "las reglas log-lineales"),
                                "(5.43)",
                                ejes="trimestre en abscisas; desviaciones en % en ordenadas",
                                como="Las reglas (5.43), (5.44), (5.53) y (5.54) aplicadas a una serie simulada de "
                                     "choques (5.9); la obra dibuja respuestas a un choque, no una simulación.",
                                busqueda=[378, 247, 1093, 182])],
        referencias=[],
    ),
    escenarios=[
        Escenario("ciclo_tecnologico", "la economía RBC con ρ_a=0.9 y shocks mayores, σ_a=1.5",
                  {"rho_a": 0.9, "sigma_a": 1.5},
                  ("recesiones y booms sin un solo precio rígido: la inversión varía 2.6 veces lo que el "
                   "producto y el consumo 0.76 — los hechos estilizados desde la eficiencia."),
                  cadena=["shock de tecnología", "el ocio se sustituye entre períodos (aLA > 0)",
                          "el producto sube más que por la sola tecnología", "el consumo se suaviza (aCA)",
                          "la inversión absorbe el resto", "σ_i > σ_y > σ_c"],
                  fuente=Fuente(378, "213", 235, "thus investment is more vola",
                                "el choque de tecnología y la jerarquía")),
        Escenario("trabajo_rigido", "la crítica micro: η = 0.5",
                  {"eta": 0.5},
                  ("el trabajo responde menos y el producto de impacto baja de 0.99 a 0.79, más cerca de 1 − α"
                   " = 0.67, lo que aporta la sola tecnología: con una elasticidad baja, el RBC pierde parte "
                   "de su ciclo."),
                  cadena=["η bajo (evidencia micro)", "el trabajo casi no responde",
                          "el impacto (1−α)(1+aLA) se desinfla", "el ciclo simulado queda corto",
                          "¿shocks más grandes o mecanismos que faltan? (m61)"],
                  fuente=Fuente(378, "228", 250, "studies generally",
                                "elasticidad del trabajo baja en la evidencia micro")),
        Escenario("impulso_persistente", "ρ_a = 0.95: tecnología que se queda",
                  {"rho_a": 0.95},
                  ("ciclos más largos y amplios (la desviación estándar del producto sube de 2.4 a 3.2) — pero"
                   " casi toda la persistencia es del impulso: autocorrelación 0.96 del producto y 0.95 de la "
                   "tecnología."),
                  cadena=["↑ρ_a", "los shocks duran", "autocorr(y) sube con autocorr(a)",
                          "ciclo más persistente… por herencia, no por propagación"],
                  fuente=Fuente(378, "206", 228, "Because α is not large, the dynamics of output are determined largely by",
                                "la persistencia viene del choque")),
    ],
    verificaciones=[
        Verificacion("coeficientes publicados de la p. 211", _v_coeficientes),
        Verificacion("jerarquía σ_i > σ_y > σ_c", _v_jerarquia),
        Verificacion("identidad del gasto y acumulación de capital", _v_identidad),
        Verificacion("las reglas cumplen la ecuación de Euler", _v_euler),
    ],
    notas=("La provocación fundacional: el ciclo como respuesta eficiente. El NK (m56) toma su método y le "
           "añade la rigidez de Calvo."),
)
