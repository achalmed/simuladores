"""simuladores/econometria/modelos/nivel_05/r17_instrumentos_debiles.py — instrumentos débiles (sección V).

y = βx + u,  x = Zπ + v,  Corr(u, v) = ρ, β = 1, L instrumentos fijos y errores normales. Lo que manda es el parámetro de
concentración μ² = π'Z'Zπ (con Var(v) = 1): E(F de primera etapa) ≈ 1 + μ²/L. Se fija ese F esperado y se mira:
  2SLS   sesgado hacia MCO y no normal si F es bajo;   sesgo relativo ≈ 1/(E(F) − 1) con muchos instrumentos
  t de 2SLS   rechaza de más;   Anderson-Rubin   F de que los Z no explican y − β₀x: tamaño exacto, sean o no débiles
La simulación es exacta con estadísticos suficientes (parte explicada por Z, L normales; parte residual, Wishart de n − L
grados de libertad), sin generar las n filas; se comprueba contra la simulación con datos.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_BETA, _REPS = 1.0, 8000


def _estimar(xPx, xPu, uPu, xMx, xMu, uMu, n, L):
    """Todo lo que se estudia, a partir de las sumas de cuadrados dentro (P) y fuera (M) del espacio de Z."""
    d = xPu / xPx
    xx, xu, uu = xPx + xMx, xPu + xMu, uPu + uMu
    s2 = (uu - 2 * d * xu + d * d * xx) / (n - 1)
    return {"2SLS": _BETA + d, "MCO": _BETA + xu / xx, "t": d / np.sqrt(s2 / xPx),
            "F": (xPx / L) / (xMx / (n - L)), "AR": (uPu / L) / (uMu / (n - L))}


@lru_cache(maxsize=32)
def _simular(n, L, F, rho, reps=_REPS, semilla=_mc.SEMILLA + 19):
    rng = np.random.default_rng(semilla)
    ev, eu = rng.standard_normal((2, reps, L))
    eu = rho * ev + np.sqrt(1 - rho * rho) * eu
    xP = ev.copy()
    xP[:, 0] += np.sqrt(L * (F - 1))                                 # μ² = L(F − 1), todo en la primera coordenada (rotación)
    gl = n - L                                                       # Wishart 2×2 por Bartlett: v'Mv, v'Mu, u'Mu
    a, b, c = np.sqrt(rng.chisquare(gl, reps)), rng.standard_normal(reps), np.sqrt(rng.chisquare(gl - 1, reps))
    r = np.sqrt(1 - rho * rho)
    vMv, vMu, uMu = a * a, a * (rho * a + r * b), (rho * a + r * b) ** 2 + (r * c) ** 2
    s = lambda p, q: np.einsum("ij,ij->i", p, q)  # noqa: E731
    return _estimar(s(xP, xP), s(xP, eu), s(eu, eu), vMv, vMu, uMu, n, L)


def _enteros(p):
    return int(round(p["n"])), int(round(p["L"]))


def _sim(p):
    n, L = _enteros(p)
    return _simular(n, L, p["F"], p["rho"])


def _teoria(p):
    """(μ², sesgo límite de MCO, desviación asintótica de 2SLS)."""
    n, L = _enteros(p)
    mu2 = L * (p["F"] - 1)
    return mu2, p["rho"] / (1 + mu2 / n), 1 / np.sqrt(mu2)


def _resultados(p):
    n, L = _enteros(p)
    s, (mu2, sesgo, de) = _sim(p), _teoria(p)
    med = float(np.median(s["2SLS"]) - _BETA)
    return {"F de la primera etapa (media)": float(s["F"].mean()), "parámetro de concentración μ²": mu2,
            "F mayor que 10 (%)": 100 * float(np.mean(s["F"] > 10)), "sesgo límite de MCO": sesgo, "sesgo mediano de 2SLS": med,
            "sesgo relativo mediano 2SLS/MCO (%; 0 si ρ = 0)": 100 * med / sesgo if abs(p["rho"]) > 1e-9 else 0.0,
            "aproximación 1/(E(F) − 1) (%)": 100 / (p["F"] - 1),
            "tamaño del t de 2SLS (%)": 100 * float(np.mean(np.abs(s["t"]) > 1.96)),
            "tamaño de Anderson-Rubin (%)": 100 * float(np.mean(s["AR"] > _mc.f_critico(L, n - L)))}


def _curvas(p):
    n, L = _enteros(p)
    s, (mu2, sesgo, de) = _sim(p), _teoria(p)
    r = _resultados(p)
    q = np.percentile(s["2SLS"], [2, 98])
    m = float(s["MCO"].std())
    lo, hi = min(q[0], _BETA - 3 * de, _BETA + sesgo - 4 * m), max(q[1], _BETA + 3 * de, _BETA + sesgo + 4 * m)
    xs = np.linspace(max(lo, _BETA - 3.0), min(hi, _BETA + 3.0), 300)
    return {"lineas": {"2SLS": (xs, _mc.densidad(s["2SLS"], xs), config.AZUL2),
                       "MCO": (xs, _mc.densidad(s["MCO"], xs), config.ROJO),
                       "normal asintótica de 2SLS": (xs, _mc.normal(xs, _BETA, de), config.DORADO)},
            "puntos": [(_BETA, 0.0, f"$\\beta = {_BETA:.0f}$")],
            "anotacion": (f"F de primera etapa {r['F de la primera etapa (media)']:.1f};  $\\mu^2 = {mu2:.1f}$\n"
                          f"sesgo: MCO {sesgo:.2f},  2SLS (mediano) {r['sesgo mediano de 2SLS']:.2f}\n"
                          f"tamaño (nominal 5 %): $t$ {r['tamaño del t de 2SLS (%)']:.0f} %, Anderson-Rubin {r['tamaño de Anderson-Rubin (%)']:.1f} %")}


def _ecuaciones_calibradas(p):
    n, L = _enteros(p)
    mu2, sesgo, de = _teoria(p)
    return [f"E(F) \\approx 1 + \\mu^2/L = 1 + {mu2:.1f}/{L} = {1 + mu2 / L:.1f}",
            f"\\frac{{\\mathrm{{sesgo\\ 2SLS}}}}{{\\mathrm{{sesgo\\ MCO}}}} \\approx \\frac{{1}}{{E(F) - 1}} = {1 / (p['F'] - 1):.3f} \\quad (L\\;\\mathrm{{y}}\\;E(F)\\;\\mathrm{{altos}})",
            f"\\mathrm{{sesgo\\ MCO}} = \\frac{{{p['rho']:.2f}}}{{1 + {mu2:.1f}/{n}}} = {sesgo:.3f}",
            f"AR(\\beta_0) > F_{{{L},{n - L}}} = {_mc.f_critico(L, n - L):.3f}"]


_P0 = {"F": 3.0, "L": 4.0, "rho": 0.8, "n": 100.0}


def _v_datos():
    """Los estadísticos suficientes reproducen la simulación con datos: cuantiles de 2SLS y tamaños."""
    n, L, F, rho, R = 60, 3, 4.0, 0.7, 4000
    rng = np.random.default_rng(181)
    Z = np.linalg.qr(rng.standard_normal((n, L)))[0]                 # Z'Z = I: μ² = π'π
    pi = np.full(L, np.sqrt(F - 1))
    v, e = rng.standard_normal((2, R, n))
    u = rho * v + np.sqrt(1 - rho ** 2) * e
    x = Z @ pi + v
    xz, uz = x @ Z, u @ Z
    s = lambda a, b: np.einsum("ij,ij->i", a, b)  # noqa: E731
    xPx, xPu, uPu = s(xz, xz), s(xz, uz), s(uz, uz)
    d = _estimar(xPx, xPu, uPu, s(x, x) - xPx, s(x, u) - xPu, s(u, u) - uPu, n, L)
    r = _simular(n, L, F, rho, 40000, 182)
    peor = 0.0
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        corte = np.quantile(r["2SLS"], q)
        peor = max(peor, abs(np.mean(d["2SLS"] <= corte) - q) / np.sqrt(q * (1 - q) * (1 / R + 1 / 40000)))
    a, b = np.mean(np.abs(d["t"]) > 1.96), np.mean(np.abs(r["t"]) > 1.96)
    peor = max(peor, abs(a - b) / np.sqrt(b * (1 - b) * (1 / R + 1 / 40000)))
    return peor < 4, f"cinco cuantiles y el tamaño del t ({a:.3f} y {b:.3f}): diferencia máxima {peor:.1f} errores estándar"


def _v_f_esperado():
    """Media de F: (1 + μ²/L)·(n − L)/(n − L − 2), exacta para una F no central."""
    s = _simular(100, 4, 6.0, 0.8, 40000, 183)
    teo = 6.0 * 96 / 94
    ee = s["F"].std() / 200
    return abs(s["F"].mean() - teo) < 4 * ee, f"media {s['F'].mean():.3f}, exacta {teo:.3f} ± {4 * ee:.3f}"


def _v_ar():
    """Anderson-Rubin: F(L, n − L) exacto aun con F esperado de 1,2; el t de 2SLS rechaza mucho más que 5 %."""
    R, det, peor = 40000, [], 0.0
    for F in (1.2, 10.0):
        s = _simular(60, 5, F, 0.9, R, 184)
        a, t = float(np.mean(s["AR"] > _mc.f_critico(5, 55))), float(np.mean(np.abs(s["t"]) > 1.96))
        peor = max(peor, abs(a - 0.05) / _mc.ee_prop(0.05, R))
        det.append((a, t))
    return peor < 4 and det[0][1] > 0.4, f"F = 1,2: AR {det[0][0]:.4f}, t {det[0][1]:.3f}; F = 10: AR {det[1][0]:.4f}, t {det[1][1]:.3f}"


def _v_sesgo():
    """Muchos instrumentos (L = 30) y E(F) = 10: el sesgo medio relativo está entre 1/E(F) y 1/(E(F) − 1) (Stock y Watson, p. 335)."""
    s = _simular(5000, 30, 10.0, 0.8, 20000, 185)
    ee = s["2SLS"].std() / np.sqrt(20000) / 0.8
    rel = float(s["2SLS"].mean() - 1) / (0.8 / (1 + 270 / 5000))
    return 0.1 - 0.012 < rel < 1 / 9 + 4 * ee, f"sesgo relativo {rel:.4f} (± {4 * ee:.4f}); 1/(E(F) − 1) = {1 / 9:.4f}, 1/E(F) = 0,1"


def _v_limites():
    """F enorme: 2SLS es normal (Kolmogórov); instrumento irrelevante (F → 1): 2SLS se centra en el límite de MCO."""
    fuerte = _simular(400, 2, 500.0, 0.8, 8000, 186)
    ks = _mc.distancia_ks((fuerte["2SLS"] - 1) * np.sqrt(2 * 499.0))
    nulo = _simular(400, 3, 1.000001, 0.8, 40000, 187)["2SLS"]
    ee = 1.2533 * np.subtract(*np.percentile(nulo, [75, 25])) / 1.349 / np.sqrt(40000)
    return ks < 1.63 / np.sqrt(8000) + 0.015 and abs(np.median(nulo) - 1.8) < 4 * ee, \
        f"F = 500: distancia a la normal {ks:.3f}; irrelevante: mediana {np.median(nulo):.3f} = β + ρ = 1,8 (± {4 * ee:.3f})"


MODELO = Modelo(
    id="r17", nivel=5, nombre="Instrumentos débiles: sesgo hacia MCO y contraste de Anderson-Rubin",
    xlabel="Valor estimado de $\\beta$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("F", _P0["F"], 1.2, 40, 0.2, "F esperado de la primera etapa", grupo="instrumentos", unidad="—",
                  definicion="fuerza de los instrumentos: media aproximada del F de x sobre Z; 1 es irrelevancia"),
        Parametro("L", _P0["L"], 1, 20, 1, "Número de instrumentos L", grupo="instrumentos", unidad="instrumentos",
                  definicion="instrumentos excluidos para una variable endógena"),
        Parametro("rho", _P0["rho"], -0.95, 0.95, 0.05, "Endogeneidad ρ", grupo="proceso generador", unidad="—",
                  definicion="correlación entre los errores de y y de x; es el sesgo de MCO si los instrumentos no explican nada"),
        Parametro("n", _P0["n"], 40, 500, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones; con el F fijo casi no cambia a 2SLS"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el instrumento es válido pero apenas mueve a x, ¿basta con tener muchos datos, y cómo se puede hacer "
                 "inferencia honesta?",
        contexto="Bound, Jaeger y Baker (1995) mostraron que el trimestre de nacimiento, usado como instrumento de la "
                 "educación con más de trescientas mil observaciones, era tan débil en algunas regresiones que un trimestre "
                 "inventado daba casi la misma respuesta. Staiger y Stock (1997) formalizaron el problema; de ahí viene leer "
                 "como aviso un F menor que 10.",
        autores="Anderson y Rubin (1949); Nelson y Startz (1990); Staiger y Stock (1997); Stock y Yogo (2005).",
        supuestos=["Instrumentos fijos y válidos: no entran en y ni se correlacionan con u.",
                   "Errores normales y homocedásticos, varianza 1.",
                   "Una variable endógena, sin otros regresores."],
        variables=[("\\mu^2", "parámetro de concentración: la fuerza conjunta de los instrumentos"),
                   ("F", "estadístico de la primera etapa"), ("AR(\\beta_0)", "estadístico de Anderson y Rubin"),
                   ("\\rho, L, n", "exógenos")],
        ecuaciones=[
            Ecuacion("b_1 = \\beta_1 + \\frac{\\frac{1}{n}\\sum (Z_i - \\bar Z)u_i}{\\frac{1}{n}\\sum (Z_i - \\bar Z)(X_i - \\bar X)}", "2SLS con un instrumento",
                     "error de estimación: cociente de dos variables aleatorias",
                     Fuente(319, "333", 368, "cuando se cumplen los supuestos de la regresión VI"), "(12.20)", relacion="literal",
                     notacion="β̂₁ MC2E → b; X, Z, u → x, z, u"),
            Ecuacion("\\hat\\beta_{IV} - \\beta_0 = (\\Pi'W'W\\Pi + \\Pi'W'V + V'W\\Pi + V'P_WV)^{-1}(\\Pi'W'u + V'P_Wu)", "2SLS con varios instrumentos",
                     "el término V'P_W u no se anula: es el ruido de la primera etapa, correlacionado con u",
                     Fuente(455, "326", 326, "To make sense of this rather messy expression"), "(8.45)", relacion="literal",
                     notacion="W → Z; Π → π; V → v; β₀ → β; ′ es la traspuesta"),
            Ecuacion("\\frac{E(b_1) - \\beta_1}{\\beta_1^{MCO} - \\beta_1} \\approx \\frac{1}{E(F) - 1}", "sesgo relativo",
                     "aproximación con muchos instrumentos; β₁^MCO es el límite de MCO",
                     Fuente(319, "335", 370, "el sesgo de MC2E es aproximadamente"), "s. n.", relacion="algebra",
                     pasos="de E(β̂₁) − β₁ ≈ (β₁^MCO − β₁)/[E(F) − 1], como está en la hoja: se dividen los dos lados entre β₁^MCO − β₁",
                     notacion="β̂₁ MC2E → b"),
            Ecuacion("AR(\\gamma_1^0) = \\frac{(y_1 - Y_1\\gamma_1^0)'(M_1 - M)(y_1 - Y_1\\gamma_1^0)/K_1^*}{(y_1 - Y_1\\gamma_1^0)'M(y_1 - Y_1\\gamma_1^0)/(n-K)}", "Anderson-Rubin",
                     "si γ⁰ es cierto, y₁ − Y₁γ⁰ no se relaciona con los instrumentos",
                     Fuente(955, "336", 378, "Anderson and Rubin proposed a simple F test"), "s. n.", relacion="algebra",
                     pasos="del numerador impreso, (y₁ − Y₁γ)'M₁(y₁ − Y₁γ) − (y₁ − Y₁γ)'M(y₁ − Y₁γ): se saca factor común y queda M₁ − M",
                     notacion="y₁ → y; Y₁ → x; γ → β; K₁* → L; K → L; M₁ = I (sin otros regresores)"),
        ],
        derivacion=["x = Z\\pi + v, \\quad \\mu^2 = \\pi'Z'Z\\pi, \\quad x'P_Zx = (Z\\pi + P_Zv)'(Z\\pi + P_Zv)",
                    "E(x'P_Zx) = \\mu^2 + L, \\quad E(x'P_Zu) = L\\rho",
                    "L\\ \\mathrm{grande:}\\; \\mathrm{sesgo} \\approx \\frac{E(x'P_Zu)}{E(x'P_Zx)} = \\frac{\\rho}{1 + \\mu^2/L}, \\quad E(F) \\approx 1 + \\mu^2/L",
                    "\\mathrm{MCO:}\\; \\mathrm{sesgo} = \\frac{\\mathrm{Cov}(x,u)}{\\mathrm{Var}(x)} = \\frac{\\rho}{1 + \\mu^2/n}",
                    "\\mu^2/n \\approx 0: \\; \\frac{\\mathrm{sesgo\\ 2SLS}}{\\mathrm{sesgo\\ MCO}} \\approx \\frac{1}{E(F)} \\approx \\frac{1}{E(F) - 1} \\quad (E(F)\\ \\mathrm{alto})",
                    "\\pi = 0: \\; b - \\beta = \\frac{v'P_Zu}{v'P_Zv} \\; \\mathrm{se\\ centra\\ en}\\; \\rho",
                    "\\beta_0 = \\beta: \\; AR \\sim F(L, n - L) \\; \\mathrm{para\\ todo}\\; \\pi"],
        intuicion="La primera etapa, además de la señal de los instrumentos, ajusta ruido: x̂ contiene un poco de v, y por "
                  "eso arrastra la endogeneidad que debía quitar. Si la señal es débil, ese ruido manda. Anderson-Rubin "
                  "ni siquiera usa la primera etapa: pregunta si lo que queda de y, con el β propuesto, aún se relaciona "
                  "con Z.",
        equilibrio="Todo depende de μ² (o de F), no de n: con cien mil datos e instrumentos irrelevantes la distribución de "
                   "2SLS no mejora. Con F grande vuelve la normal.",
        limitaciones=["La regla F > 10 es para una endógena y homocedasticidad; con errores robustos hay otros F.",
                      "Anderson-Rubin pierde potencia con muchos instrumentos y su conjunto de confianza puede ser infinito.",
                      "Con L = 1 el sesgo medio de 2SLS no existe: aquí se informa el mediano.",
                      "1/(E(F) − 1) es una aproximación para muchos instrumentos y μ²/n pequeño: con L = 4 y E(F) = 3 da 50 % y el "
                      "sesgo relativo mediano es 32 %; con E(F) = 30 y n = 100 da 3 % y es 6 %. "
                      "Calibración ilustrativa."],
        evolucion="Es el límite de r16 y de r15 cuando δ es pequeño. Otro contraste que resiste es el de razón de "
                  "verosimilitud condicional de Moreira (2003), y LIML está previsto en r18.",
        fuentes=[Fuente(319, "317", 352, "el estimador MC2E puede estar erróneamente sesgado en la dirección del estimador MCO",
                        "qué pasa con instrumentos débiles y la regla del 10"),
                 Fuente(319, "335", 370, "Es posible demostrar que, cuando existen muchos instrumentos, el sesgo de MC2E",
                        "sesgo relativo 1/(E(F) − 1) y contraste de Anderson-Rubin"),
                 Fuente(955, "336", 378, "its distribution is free of the model parameters in finite samples",
                        "Anderson-Rubin: distribución exacta F y robusta a instrumentos débiles"),
                 Fuente(1208, "478", 502, "even with very large sample sizes the 2SLS estimator can be biased",
                        "el problema no desaparece con n"),
                 Fuente(319, "319", 354, "no importaba si se utilizaba el trimestre de nacimiento",
                        "Bound, Jaeger y Baker: el trimestre falso da lo mismo"),
                 Fuente(1208, "471", 495, "formalized the problem of weak instruments by modeling", "Staiger y Stock (1997)"),
                 Fuente(726, "105", 129, "a value of 5 or less is a sign of extreme finite-sample bias",
                        "lectura del F parcial")],
        graficos=[
            FuenteGrafica("deriva", Fuente(455, "326", 326, "To make sense of this rather messy expression"), "(8.45)",
                          "valor del estimador en el horizontal, densidad en el vertical",
                          "la densidad de 2SLS sale de simular (8.45) con errores normales; la de MCO, del mismo proceso; "
                          "la dorada es la normal centrada en β que valdría con instrumentos fuertes (12.20 de Stock y "
                          "Watson y su distribución asintótica). Sheppard (figura 3.5, en r16) dibuja VI con un solo "
                          "instrumento; ninguna obra consultada enfrenta 2SLS, MCO y la normal",
                          busqueda=[1208, 1203, 955, 1674, 455, 319, 865, 1785, 726, 513, 340]),
        ],
    ),
    escenarios=[
        Escenario("instrumentos_fuertes", "F esperado de 30", {"F": 30.0},
                  "Por encima de la regla de 10: 2SLS se centra en β, la normal lo describe bien y el t recupera un"
                  " tamaño cercano a 5 %.",
                  cadena=["↑μ²", "la señal domina al ruido de la primera etapa", "↓sesgo", "distribución normal"],
                  fuente=Fuente(319, "317", 352, "no es necesario preocuparse de los instrumentos débiles si el estadístico F")),
        Escenario("casi_irrelevantes", "F esperado de 1,2", {"F": 1.2},
                  "El sesgo mediano de 2SLS es el 82 % del de MCO y el t rechaza una hipótesis cierta la mitad de las veces: con un "
                  "instrumento irrelevante el estimador es un cociente de normales. Anderson-Rubin mantiene su 5 %.",
                  cadena=["μ² cerca de 0", "x̂ es casi ruido v", "2SLS se acerca a β + ρ", "t engañoso", "AR correcto"],
                  fuente=Fuente(319, "334", 369, "es la del cociente de dos variables aleatorias normales")),
        Escenario("muchos_instrumentos", "20 instrumentos con el mismo F", {"L": 20.0},
                  "La distribución se estrecha alrededor de un valor sesgado: el sesgo relativo mediano pasa de 32 % a 46 % y el t "
                  "rechaza el 65 % de las veces. Más instrumentos igual de débiles dan más confianza en la respuesta equivocada.",
                  cadena=["↑L", "↓dispersión de 2SLS", "↑sesgo relativo", "↑tamaño del t"],
                  fuente=Fuente(1208, "484", 508, "can cause severe biases in 2SLS")),
        Escenario("mas_datos_mismo_F", "n pasa de 100 a 500 con el mismo F", {"n": 500.0},
                  "Casi nada cambia en 2SLS: la fuerza la mide F, no n. MCO, en cambio, se estrecha alrededor de su"
                  " valor equivocado.",
                  cadena=["↑n con μ² fijo", "misma distribución de 2SLS", "MCO más preciso y sesgado", "t sigue rechazando de más"],
                  fuente=Fuente(1208, "478", 502, "even with very large sample sizes the 2SLS estimator can be biased")),
    ],
    verificaciones=[
        Verificacion("simulación exacta: contra la simulación con datos", _v_datos),
        Verificacion("media exacta de F", _v_f_esperado),
        Verificacion("Anderson-Rubin tiene tamaño exacto; el t de 2SLS no", _v_ar),
        Verificacion("sesgo relativo con muchos instrumentos", _v_sesgo),
        Verificacion("límites: F enorme e instrumento irrelevante", _v_limites),
    ],
)
