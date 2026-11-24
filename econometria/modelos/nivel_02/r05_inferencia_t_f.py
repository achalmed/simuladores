"""simuladores/econometria/modelos/nivel_02/r05_inferencia_t_f.py — cobertura, tamaño y potencia de t y F (sección II).

y = β₀ + β₁x₁ + β₂x₂ + u con X fija, corr(x₁, x₂) = ρ y β₁ = β₂ = β. Contrastes al nivel α:
  t: H₀: β₁ = 0           |b₁/ee(b₁)| > t_{n−3}
  F: H₀: β₁ = β₂ = 0      F = b'(X̃'X̃)b/(2s²) > F_{2, n−3}
La figura es la 4.10 de Davidson y MacKinnon: la potencia según β/σ para n, 4n y 16n; en β = 0 es el tamaño. Con errores normales, la del t es
la de una t no central con λ = β·√(n(1−ρ²))/σ. La cobertura del intervalo es 1 menos el tamaño. La asimetría del error
rompe la exactitud con n pequeño; la colinealidad quita potencia al t pero no al F (con β₁ = β₂).
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS, _NMAX = 5000, 100
_rng0 = np.random.default_rng(_mc.SEMILLA + 50)
_Z = _rng0.standard_normal((2, _NMAX))


def _diseno(n, rho):
    """x₁, x₂ con media 0, Σx² = n y correlación muestral exactamente ρ."""
    a = _Z[0, :n] - _Z[0, :n].mean()
    b = _Z[1, :n] - _Z[1, :n].mean()
    a = a / a.std()
    b = b - (b @ a) / n * a
    return np.column_stack([a, rho * a + math.sqrt(1 - rho * rho) * b / b.std()])


@lru_cache(maxsize=32)
def _simular(n, rho, asim, reps=None, semilla=_mc.SEMILLA + 5):
    """(b − β)/σ y s/σ por réplica: no dependen de β, así que una simulación da toda la curva de potencia."""
    reps = reps or _mc.reps(_REPS, n, 300_000)
    rng = np.random.default_rng(semilla)
    e = rng.standard_normal((reps, n))
    if asim > 0:
        e = math.sqrt(1 - asim * asim) * e + asim * (rng.standard_exponential((reps, n)) - 1)
    X = _diseno(n, rho)
    S = X.T @ X
    d = np.linalg.solve(S, X.T @ e.T).T
    ec = e - e.mean(axis=1, keepdims=True)
    sse = np.einsum("ij,ij->i", ec, ec) - np.einsum("ij,jk,ik->i", d, S, d)
    return d, np.sqrt(sse / (n - 3))


def _rechazos(p, betas, simulacion=None):
    """(rechazo del t, rechazo del F) para cada β de la lista."""
    n = int(round(p["n"]))
    d, s = simulacion or _simular(n, p["rho"], p["asim"])
    betas = np.atleast_1d(np.asarray(betas, float)) / p["sigma"]
    ct, cf = _mc.t_critico(n - 3, p["alfa"]), _mc.f_critico(2, n - 3, p["alfa"])
    ee = s * math.sqrt(1 / (n * (1 - p["rho"] ** 2)))
    b1, b2 = d[:, 0][:, None] + betas, d[:, 1][:, None] + betas
    q = n * (b1 * b1 + b2 * b2 + 2 * p["rho"] * b1 * b2)
    return np.mean(np.abs(b1) > ct * ee[:, None], axis=0), np.mean(q > 2 * cf * (s * s)[:, None], axis=0)


def _potencia_t(lam, gl, c):
    """P(|T| > c) con T de una t no central (λ, gl): integra la normal sobre S = √(χ²/gl)."""
    s = np.linspace(1e-4, 1 + 7 / math.sqrt(2 * gl), 900)
    logf = (math.log(2) + 0.5 * gl * math.log(gl / 2) - math.lgamma(gl / 2)) + (gl - 1) * np.log(s) - 0.5 * gl * s * s
    f = np.exp(logf)
    f /= f.sum()
    lam = np.atleast_1d(lam)[:, None]
    phi = lambda v: np.interp(v, _mc._REJ, _mc._PHI, left=0.0, right=1.0)  # noqa: E731
    return (1 - phi(c * s - lam) + phi(-c * s - lam)) @ f


def _potencia_f(Lam, q, gl, c):
    """P(F > c) con F no central: mezcla de Poisson(Λ/2) de betas."""
    x = q * c / (q * c + gl)
    total, k, w, acum = 0.0, 0, math.exp(-Lam / 2), 0.0
    while acum < 1 - 1e-12 and k < 2000:
        total += w * _mc.beta_inc(q / 2 + k, gl / 2, x)
        acum += w
        k += 1
        w *= Lam / 2 / k
    return 1 - total


def _lambda(p, beta):
    return np.asarray(beta) * math.sqrt(int(round(p["n"])) * (1 - p["rho"] ** 2)) / p["sigma"]


def _resultados(p):
    n = int(round(p["n"]))
    d, s = _simular(n, p["rho"], p["asim"])
    (t0, tb), (f0, fb) = _rechazos(p, [0.0, p["beta"]])
    ct = _mc.t_critico(n - 3, p["alfa"])
    ee = s * math.sqrt(1 / (n * (1 - p["rho"] ** 2)))
    z = -_mc._N01.inv_cdf(p["alfa"] / 2)
    return {"valor crítico t (bilateral)": ct, "tamaño del contraste t (%)": 100 * float(t0),
            "tamaño si se usa el valor crítico normal (%)": 100 * float(np.mean(np.abs(d[:, 0]) > z * ee)),
            "tamaño del contraste F (%)": 100 * float(f0), "cobertura del intervalo (%)": 100 * float(np.mean(np.abs(d[:, 0]) <= ct * ee)),
            "potencia del t en β (%)": 100 * float(tb), "potencia teórica del t en β (%)": 100 * float(_potencia_t(_lambda(p, p["beta"]), n - 3, ct)[0]),
            "potencia del F en β (%)": 100 * float(fb), "semiamplitud media del intervalo": float(ct * p["sigma"] * ee.mean())}


def _curvas(p):
    """La figura 4.10 de Davidson y MacKinnon: potencia contra β/σ para n, 4n y 16n; la simulada, para n."""
    n, r = int(round(p["n"])), _resultados(p)
    xs = np.linspace(-1, 1, 81)
    pt = _rechazos(p, xs * p["sigma"])[0]
    curva = lambda m: _potencia_t(xs * math.sqrt(m * (1 - p["rho"] ** 2)), m - 3, _mc.t_critico(m - 3, p["alfa"]))  # noqa: E731
    return {"lineas": {f"$n = {n}$ (simulada)": (xs, pt, config.DORADO), f"$n = {n}$": (xs, curva(n), config.AZUL2),
                       f"$n = {4 * n}$": (xs, curva(4 * n), config.VERDE), f"$n = {16 * n}$": (xs, curva(16 * n), config.MORADO)},
            "puntos": [(p["beta"] / p["sigma"], r["potencia del t en β (%)"] / 100, f"$\\beta/\\sigma = {p['beta'] / p['sigma']:.2f}$")]
            if p["beta"] / p["sigma"] <= 1 else [],
            "anotacion": (f"tamaño: $t$ {r['tamaño del contraste t (%)']:.1f} %, $F$ {r['tamaño del contraste F (%)']:.1f} % (nominal {100 * p['alfa']:.0f} %)\n"
                          f"cobertura del intervalo: {r['cobertura del intervalo (%)']:.1f} %\n"
                          f"en $\\beta/\\sigma$: potencia de $t$ {r['potencia del t en β (%)']:.0f} %, de $F$ {r['potencia del F en β (%)']:.0f} %")}


def _ecuaciones_calibradas(p):
    n = int(round(p["n"]))
    return [f"|t| = |b_1|/\\mathrm{{ee}}(b_1) > {_mc.t_critico(n - 3, p['alfa']):.3f} \\quad (n - 3 = {n - 3})",
            f"F > F_{{2,{n - 3}}} = {_mc.f_critico(2, n - 3, p['alfa']):.3f}",
            f"\\lambda = {p['beta']:.2f}\\sqrt{{{n}\\,(1 - {p['rho'] ** 2:.3f})}}/{p['sigma']:.2f} = {float(_lambda(p, p['beta'])):.2f}",
            f"b_1 \\pm {_mc.t_critico(n - 3, p['alfa']):.3f}\\,\\mathrm{{ee}}(b_1): \\; \\mathrm{{cubre\\ el}}\\; {100 * (1 - p['alfa']):.0f}\\,\\%"]


_P0 = {"n": 25.0, "beta": 0.5, "rho": 0.3, "sigma": 1.0, "asim": 0.0, "alfa": 0.05}


def _v_tablas():
    """Valores críticos y p-valor publicados: Wooldridge (pp. 110 y 119)."""
    c1, c2, c3 = _mc.t_critico(28, 0.10), _mc.t_critico(21, 0.20), _mc.t_critico(21, 0.02)
    pv = 2 * (1 - _mc.cdf_t(1.85, 40))
    ok = abs(c1 - 1.701) < 5e-4 and abs(c2 - 1.323) < 5e-4 and abs(c3 - 2.518) < 5e-4 and abs(pv - 0.0718) < 2e-4
    return ok, f"t(28) al 5 % de una cola {c1:.3f} (1,701); t(21) {c2:.3f} y {c3:.3f} (1,323 y 2,518); p(|t|>1,85; 40) = {pv:.4f} (0,0718)"


def _v_tamano():
    """Errores normales: tamaño = α para t y F; tolerancia 4 errores estándar de la proporción (40 000 réplicas)."""
    peor, det = 0.0, []
    for alfa in (0.01, 0.05, 0.10):
        p = dict(_P0, n=10.0, rho=0.8, alfa=alfa)
        t0, f0 = _rechazos(p, [0.0], _simular(10, 0.8, 0.0, 40000, 21))
        peor = max(peor, abs(t0[0] - alfa) / _mc.ee_prop(alfa, 40000), abs(f0[0] - alfa) / _mc.ee_prop(alfa, 40000))
        det.append(f"α = {alfa:.2f}: t {t0[0]:.4f}, F {f0[0]:.4f}")
    return peor < 4, "; ".join(det) + f" (máximo {peor:.1f} errores estándar)"


def _v_potencia():
    """Potencia simulada frente a la t y la F no centrales, calculadas por integración y por mezcla de Poisson."""
    p = dict(_P0, n=15.0, rho=0.6)
    sim = _simular(15, 0.6, 0.0, 40000, 22)
    bs = np.array([0.2, 0.5, 0.8])
    pt, pf = _rechazos(p, bs, sim)
    tt = _potencia_t(_lambda(p, bs), 12, _mc.t_critico(12))
    tf = np.array([_potencia_f(2 * 15 * b * b * 1.6, 2, 12, _mc.f_critico(2, 12)) for b in bs])
    z = max(np.max(np.abs(pt - tt) / np.sqrt(tt * (1 - tt) / 40000)), np.max(np.abs(pf - tf) / np.sqrt(tf * (1 - tf) / 40000)))
    return z < 4, (f"β = 0,2; 0,5; 0,8: t {np.round(pt, 3)} y teoría {np.round(tt, 3)}; F {np.round(pf, 3)} y teoría "
                   f"{np.round(tf, 3)} (máximo {z:.1f} errores estándar)")


def _v_dualidad():
    """El intervalo cubre β si y solo si el t no rechaza β: cobertura = 1 − tamaño, réplica por réplica."""
    r = _resultados(dict(_P0, asim=1.0, n=12.0))
    return abs(r["cobertura del intervalo (%)"] + r["tamaño del contraste t (%)"] - 100) < 1e-9, \
        f"cobertura {r['cobertura del intervalo (%)']:.2f} % + tamaño {r['tamaño del contraste t (%)']:.2f} % = 100 %, también con error asimétrico"


def _v_f_t2():
    """Con una sola restricción F = t², y el F conjunto por sumas de cuadrados coincide con la forma cuadrática."""
    n = 20
    X = np.column_stack([np.ones(n), _diseno(n, 0.5)])
    y = np.random.default_rng(23).standard_normal(n) + X @ [1, 0.4, 0.4]
    def ssr(Q):
        e = y - Q @ np.linalg.solve(Q.T @ Q, Q.T @ y)
        return float(e @ e)
    s2 = ssr(X) / (n - 3)
    b = np.linalg.solve(X.T @ X, X.T @ y)
    f_sumas = (ssr(X[:, :1]) - ssr(X)) / 2 / s2
    f_forma = float(b[1:] @ (X[:, 1:].T @ X[:, 1:]) @ b[1:]) / 2 / s2
    t2 = b[1] ** 2 / (s2 * np.linalg.inv(X.T @ X)[1, 1])
    f1 = (ssr(X[:, [0, 2]]) - ssr(X)) / s2
    return abs(f_sumas - f_forma) < 1e-9 and abs(t2 - f1) < 1e-9, f"F = {f_sumas:.4f} por las dos vías; t² = {t2:.4f} = F de una restricción"


MODELO = Modelo(
    id="r05", nivel=2, nombre="Inferencia: cobertura, tamaño y potencia de t y F",
    xlabel="$\\beta/\\sigma$ (con $\\beta_1 = \\beta_2 = \\beta$)", ylabel="Potencia",
    parametros=[
        Parametro("n", _P0["n"], 6, _NMAX, 1, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra; hay tres coeficientes"),
        Parametro("beta", _P0["beta"], 0, 1.5, 0.05, "Efecto verdadero β", grupo="proceso generador", unidad="u. de y",
                  definicion="valor común de β₁ y β₂ en que se mide la potencia; con 0, la hipótesis nula es cierta"),
        Parametro("rho", _P0["rho"], 0, 0.95, 0.05, "Correlación entre regresores ρ", grupo="muestra", unidad="—",
                  definicion="correlación muestral de x₁ y x₂"),
        Parametro("sigma", _P0["sigma"], 0.3, 3, 0.1, "Desviación del error σ", grupo="proceso generador", unidad="u. de y",
                  definicion="desviación estándar del error"),
        Parametro("asim", _P0["asim"], 0, 1, 0.1, "Asimetría del error", grupo="proceso generador", unidad="—",
                  definicion="0: error normal; 1: exponencial centrada"),
        Parametro("alfa", _P0["alfa"], 0.01, 0.20, 0.01, "Nivel de significación α", grupo="contraste", unidad="—",
                  definicion="probabilidad de rechazar una hipótesis cierta que el analista acepta de antemano"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué promete de verdad un intervalo del 95 %, y con cuánta frecuencia un contraste deja pasar un efecto "
                 "que sí existe?",
        contexto="Gosset («Student», 1908) halló la distribución t. Neyman y Pearson (1933) dieron el método de "
                 "contraste que se usa aquí: una región de rechazo fijada de antemano y dos errores posibles, rechazar lo "
                 "cierto (el tamaño) o no rechazar lo falso (lo contrario de la potencia).",
        autores="Student (1908); Neyman y Pearson (1933).",
        supuestos=["Modelo lineal bien especificado, X fija de rango completo.",
                   "Errores independientes y homocedásticos.",
                   "Normalidad: exige la exactitud de t y F; con error asimétrico valen solo en muestras grandes.",
                   "β₁ = β₂ = β bajo la alternativa, para comparar t y F en el mismo eje."],
        variables=[("b, s", "estimadores — endógenos al muestreo"),
                   ("\\alpha", "nivel nominal, lo fija el analista"),
                   ("\\lambda", "parámetro de no centralidad del t"),
                   ("\\beta, \\sigma, n, \\rho", "proceso generador y diseño — exógenos")],
        ecuaciones=[
            Ecuacion("\\frac{b_j - \\beta_j}{\\mathrm{ee}(b_j)} \\sim t_{n-k-1}", "distribución de t",
                     "bajo los supuestos clásicos; con β_j = 0 es el estadístico t",
                     Fuente(1208, "108", 132, "is the number of unknown parameters in the population model"), "(4.3)", relacion="literal",
                     notacion="β̂ → b; k = 2"),
            Ecuacion("F = \\frac{(SSR_r - SSR_{ur})/q}{SSR_{ur}/(n-k-1)}", "estadístico F",
                     "cuánto empeora el ajuste al imponer q restricciones",
                     Fuente(1208, "129", 153, "The F statistic (or F ratio) is defined by"), "(4.37)", relacion="literal"),
            Ecuacion("b_j \\pm c\\;\\mathrm{ee}(b_j)", "intervalo de confianza",
                     "c es el cuantil de la t; son los valores de β_j que el contraste no rechaza",
                     Fuente(1208, "123", 147, "a 95% confidence interval, given by"), "(4.16)", relacion="literal",
                     notacion="β̂ → b"),
            Ecuacion("\\lambda = \\frac{1}{\\sigma}\\,(x_2'M_1x_2)^{1/2}\\,\\beta_2", "no centralidad",
                     "la señal en unidades de ruido: decide la potencia del t",
                     Fuente(455, "170", 169, "distribution is known as the noncentral t distribution"), "(4.72)", relacion="literal",
                     notacion="el regresor que se contrasta es x₁ y x₁'M x₁ = n(1 − ρ²); el signo impreso ≡ es una definición"),
        ],
        derivacion=["b_1 \\sim N\\left(\\beta_1, \\frac{\\sigma^2}{n(1-\\rho^2)}\\right), \\quad \\frac{(n-3)s^2}{\\sigma^2} \\sim \\chi^2_{n-3} \\; \\mathrm{(independientes)}",
                    "t = \\frac{N(\\lambda, 1)}{\\sqrt{\\chi^2_{n-3}/(n-3)}}, \\quad \\lambda = \\frac{\\beta_1\\sqrt{n(1-\\rho^2)}}{\\sigma}",
                    "\\beta = 0: \\; P(|t| > t_{\\alpha/2}) = \\alpha \\quad \\mathrm{(tamaño)}",
                    "\\beta \\neq 0: \\; P(|t| > t_{\\alpha/2}) \\quad \\mathrm{(potencia),\\ crece\\ con\\ } |\\lambda|",
                    "P(\\beta_1 \\in b_1 \\pm t_{\\alpha/2}\\,\\mathrm{ee}) = 1 - \\alpha"],
        intuicion="El tamaño es la tasa de falsas alarmas y se fija; la potencia es la probabilidad de oír una alarma real "
                  "y depende de la señal, del ruido, de n y de cuánta variación propia tenga x₁. Con regresores muy "
                  "correlacionados el t no distingue cuál de los dos importa, pero el F sabe que alguno importa.",
        equilibrio="Con errores normales el tamaño es exactamente α para cualquier n; la potencia sube de α hacia 1 al "
                   "alejarse β de cero.",
        limitaciones=["El 95 % es la frecuencia de acierto del procedimiento, no la probabilidad de un intervalo ya calculado.",
                      "No rechazar no es aceptar: con poca potencia es el resultado habitual.",
                      "Si los errores son heterocedásticos (r12) o autocorrelacionados (r14), el tamaño deja de ser α.",
                      "Calibración ilustrativa: el diseño tiene varianza unitaria."],
        evolucion="Usa la normalidad de r04 cuando el error no es normal. El RESET (r08), el de Chow (r11) y el de "
                  "Anderson-Rubin (r17) son F como este; los de heterocedasticidad (r12) usan un LM.",
        fuentes=[Fuente(1208, "110", 134, "rejection of H0 will occur for 5% of all random samples when",
                        "qué es el nivel; valores críticos t publicados"),
                 Fuente(319, "56", 91, "rechace correctamente la hipótesis nula cuando la alternativa es cierta es la potencia",
                        "definición de tamaño y de potencia"),
                 Fuente(455, "170", 169, "the power of the t test depends only on this ratio",
                        "t no central: la potencia depende de β/σ y de λ"),
                 Fuente(1674, "109", 118, "Gosset published under the pseudonym", "Student (1908)"),
                 Fuente(955, "111", 153, "The essential methodology suggested by the work of", "Neyman y Pearson (1933)")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(455, "171", 170, "Figure 4.10 shows power functions for a very simple model"), "Figure 4.10",
                          "β/σ en el horizontal, de −1 a 1; potencia en el vertical",
                          "las funciones de potencia del t para tres tamaños de muestra (n, 4n y 16n; con n = 25, los de la"
                          " figura) según (4.72); la dorada es la simulada con n"),
        ],
    ),
    escenarios=[
        Escenario("mas_datos", "n pasa de 25 a 60", {"n": 60.0},
                  "El tamaño no cambia (sigue en 5 %), pero la potencia sube en todo β ≠ 0: λ crece con la raíz de "
                  "n.",
                  cadena=["↑n", "↓ee(b₁)", "↑λ", "↑potencia", "tamaño igual a α"],
                  fuente=Fuente(455, "171", 170, "the power when n = 400 exceeds the power when n = 100")),
        Escenario("colinealidad", "regresores casi iguales (ρ = 0,95)", {"rho": 0.95},
                  "El t pierde casi toda su potencia (63 % → 12 %) y el F no (92 % → 99 %): los datos dicen que el par "
                  "importa, pero no cuál.",
                  cadena=["↑ρ", "↑ee(b₁)", "↓λ del t", "↓potencia del t", "el F conjunto rechaza"],
                  fuente=Fuente(1208, "132", 156, "when the variables in the group are highly correlated")),
        Escenario("error_asimetrico", "error exponencial y n = 8", {"asim": 1.0, "n": 8.0},
                  "Sin normalidad y con pocos datos, t y F ya no son exactos: el tamaño se aparta algo de α (3,9 % el t) y la "
                  "potencia simulada (28 %), de la teórica con normalidad (20 %).",
                  cadena=["u asimétrico", "b₁ y s no son independientes", "t no sigue la t de Student", "tamaño ≠ α"],
                  fuente=Fuente(1208, "157", 181, "the t distribution can be a poor approximation to the distribution of the t")),
        Escenario("nivel_estricto", "nivel de 1 %", {"alfa": 0.01},
                  "Menos falsas alarmas a cambio de dejar pasar más efectos reales: las curvas enteras bajan.",
                  cadena=["↓α", "↑valor crítico", "↓tamaño", "↓potencia", "intervalo más ancho"],
                  fuente=Fuente(319, "56", 91, "Cuanto menor sea el nivel de significación, menor será la potencia del contraste")),
    ],
    verificaciones=[
        Verificacion("valores críticos y p-valor publicados (Wooldridge)", _v_tablas),
        Verificacion("tamaño exacto con errores normales", _v_tamano),
        Verificacion("potencia = t y F no centrales", _v_potencia),
        Verificacion("cobertura = 1 − tamaño", _v_dualidad),
        Verificacion("F = t² con una restricción; F por sumas de cuadrados", _v_f_t2),
    ],
)
