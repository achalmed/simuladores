"""simuladores/econometria/modelos/nivel_02/r04_consistencia_normalidad.py — propiedades asintóticas de MCO (sección II).

y = β₀ + β₁x + u con x asimétrica (exponencial tipificada) y error de asimetría regulable. Si Cov(x, u) = 0:
  consistencia           plim b₁ = β₁ + Cov(x, u)/Var(x) = β₁
  normalidad asintótica  √n·(b₁ − β₁) →d N(0, σ²/Var(x)), aunque u no sea normal
Con Cov(x, u) ≠ 0 la distribución también se concentra y se vuelve normal, pero alrededor de otro valor. La figura
es la 5.1 de Wooldridge: la distribución con n, 4n y 16n observaciones, y la aproximación normal para n.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_BETA, _REPS, _LEJOS = 1.0, 2200, 0.25


def _datos(n, a, rho, sigma, reps, semilla):
    """x ~ exponencial − 1 (media 0, varianza 1); u = σ[ρx + √(1−ρ²)·e], e mezcla de exponencial y normal (varianza 1)."""
    rng = np.random.default_rng(semilla)
    x = rng.standard_exponential((reps, n)) - 1
    e = a * (rng.standard_exponential((reps, n)) - 1) + np.sqrt(1 - a * a) * rng.standard_normal((reps, n))
    return x, sigma * (rho * x + np.sqrt(1 - rho * rho) * e)


def _pendiente(x, u):
    """b₁ = β₁ + Σ(x − x̄)u / Σ(x − x̄)², por réplica; y Σ(x − x̄)²."""
    xc = x - x.mean(axis=1, keepdims=True)
    sxx = np.einsum("ij,ij->i", xc, xc)
    return _BETA + np.einsum("ij,ij->i", xc, u) / sxx, sxx


@lru_cache(maxsize=32)
def _simular(n, a, rho, sigma, reps=None, semilla=_mc.SEMILLA + 4):
    reps = reps or _mc.reps(_REPS, 48 * n, 1_000_000)
    x, u = _datos(16 * n, a, rho, sigma, reps, semilla)
    return tuple(_pendiente(x[:, :k * n], u[:, :k * n])[0] for k in (1, 4, 16))


def _sim(p):
    return _simular(int(round(p["n"])), p["a"], p["rho"], p["sigma"])


def _limite(p):
    """(plim b₁, desviación asintótica con n observaciones)."""
    return _BETA + p["rho"] * p["sigma"], p["sigma"] * np.sqrt(1 - p["rho"] ** 2) / np.sqrt(int(round(p["n"])))


def _resultados(p):
    bn, b4, b16 = _sim(p)
    plim, de = _limite(p)
    return {"plim de b₁": plim, "media de b₁ con n": float(bn.mean()), "media de b₁ con 16n": float(b16.mean()),
            "desviación de b₁ con n": float(bn.std()), "desviación asintótica σ/√(n·Var x)": float(de),
            "desviación de b₁ con 16n": float(b16.std()), "asimetría de b₁ con n": _mc.asimetria(bn),
            "distancia a la normal con n (Kolmogórov)": _mc.distancia_ks((bn - plim) / de),
            f"P(|b₁ − β₁| > {_LEJOS:.2f}) con 16n (%)": float(100 * np.mean(np.abs(b16 - _BETA) > _LEJOS))}


def _curvas(p):
    bn, b4, b16 = _sim(p)
    plim, de = _limite(p)
    n = int(round(p["n"]))
    a = 4 * de
    xs = np.linspace(min(plim, _BETA) - a, max(plim, _BETA) + a, 320)
    puntos = [(_BETA, 0.0, f"$\\beta_1 = {_BETA:.0f}$")]
    if abs(plim - _BETA) > 1e-9:
        puntos.append((plim, 0.0, f"plim $b_1 = {plim:.2f}$"))
    return {"lineas": {f"$b_1$ con n = {n}": (xs, _mc.densidad(bn, xs), config.AZUL2),
                       f"$b_1$ con 4n = {4 * n}": (xs, _mc.densidad(b4, xs), config.VERDE),
                       f"$b_1$ con 16n = {16 * n}": (xs, _mc.densidad(b16, xs), config.MORADO),
                       "normal asintótica para n": (xs, _mc.normal(xs, plim, de), config.ROJO)},
            "puntos": puntos,
            "anotacion": (f"desviación: n {bn.std():.3f};  4n {b4.std():.3f};  16n {b16.std():.3f}\n"
                          f"asimetría de $b_1$: {_mc.asimetria(bn):.2f};  del error: {2 * p['rho'] ** 3 + 2 * p['a'] ** 3 * (1 - p['rho'] ** 2) ** 1.5:.2f}\n"
                          f"distancia a la normal: {_mc.distancia_ks((bn - plim) / de):.3f}")}


def _ecuaciones_calibradas(p):
    plim, de = _limite(p)
    n = int(round(p["n"]))
    return [f"\\mathrm{{plim}}\\, b_1 = {_BETA:.0f} + \\frac{{{p['rho'] * p['sigma']:.3f}}}{{1}} = {plim:.3f}",
            f"\\sqrt{{{n}}}\\,(b_1 - {plim:.2f}) \\approx N\\left(0, \\frac{{{p['sigma'] ** 2:.2f}\\,(1 - {p['rho'] ** 2:.3f})}}{{1}}\\right) = N(0, {de * de * n:.3f})",
            f"b_1 \\approx N({plim:.2f}, {de:.3f}^2)"]


_P0 = {"n": 15.0, "a": 1.0, "rho": 0.0, "sigma": 1.0}


def _v_plim():
    """Con n = 4000 la media de b₁ está en el plim; tolerancia: 4 errores estándar de la simulación."""
    peor, det = 0.0, []
    for rho in (-0.5, 0.0, 0.5):
        x, u = _datos(4000, 1.0, rho, 2.0, 300, 11)
        b = _pendiente(x, u)[0]
        plim = _BETA + rho * 2.0
        peor = max(peor, abs(b.mean() - plim) / (b.std() / np.sqrt(300)))
        det.append(f"ρ = {rho:+.1f}: {b.mean():.3f} (plim {plim:.1f})")
    return peor < 4, "; ".join(det) + f" — máximo {peor:.1f} errores estándar"


def _v_varianza_total():
    """Var(b₁) = E[σ²/Σ(x−x̄)²] exacta con n pequeño (ley de la varianza total) y razón 2 al cuadruplicar n."""
    R = 40000
    x, u = _datos(10, 1.0, 0.0, 1.0, R, 12)
    b, sxx = _pendiente(x, u)
    teo = float(np.mean(1 / sxx))
    ee = np.sqrt(np.mean(((b - b.mean()) ** 2 - 1 / sxx) ** 2) / R)
    x4, u4 = _datos(1600, 1.0, 0.0, 1.0, 1500, 13)
    razon = _pendiente(x4[:, :400], u4[:, :400])[0].std() / _pendiente(x4, u4)[0].std()
    tol = 4 * np.sqrt(2 / (2 * 1500)) * 2
    return abs(b.var() - teo) < 4 * ee and abs(razon - 2) < tol, \
        f"n = 10: Var {b.var():.4f}, E[σ²/Sxx] {teo:.4f} (±{4 * ee:.4f}); de(400)/de(1600) = {razon:.2f} (2 ± {tol:.2f})"


def _v_tcl():
    """La distancia de Kolmogórov a la normal cae con n y, con n = 400, es del orden de la de una normal simulada."""
    def ks(n, semilla):
        x, u = _datos(n, 1.0, 0.0, 1.0, 4000, semilla)
        return _mc.distancia_ks((_pendiente(x, u)[0] - _BETA) * np.sqrt(n))
    d = [ks(8, 14), ks(40, 15), ks(400, 16)]
    cota = 1.63 / np.sqrt(4000)                                    # valor crítico al 1 % de Kolmogórov con 4000 réplicas
    return d[0] > d[1] > d[2] and d[2] < 1.3 * cota, \
        f"distancia: n = 8 {d[0]:.3f} > n = 40 {d[1]:.3f} > n = 400 {d[2]:.3f} (una normal exacta da menos de {cota:.3f})"


def _v_s2():
    """s² = e'e/(n−2) es insesgado con n = 10 y consistente: su dispersión cae con n."""
    def s2(n, reps, semilla):
        x, u = _datos(n, 1.0, 0.0, 1.5, reps, semilla)
        b, sxx = _pendiente(x, u)
        uc = u - u.mean(axis=1, keepdims=True)
        return (np.einsum("ij,ij->i", uc, uc) - (b - _BETA) ** 2 * sxx) / (n - 2)
    v, w = s2(10, 30000, 17), s2(1000, 600, 18)
    ee = v.std() / np.sqrt(30000)
    return abs(v.mean() - 2.25) < 4 * ee and abs(w.mean() - 2.25) < 4 * w.std() / np.sqrt(600) and w.std() < 0.2 * v.std(), \
        f"n = 10: E[s²] = {v.mean():.3f} ± {4 * ee:.3f} (σ² = 2,25); n = 1000: {w.mean():.3f}, desviación {v.std():.2f} → {w.std():.2f}"


MODELO = Modelo(
    id="r04", nivel=2, nombre="Consistencia y normalidad asintótica de MCO",
    xlabel="Valor estimado de $\\beta_1$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("n", _P0["n"], 5, 50, 1, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra; las otras curvas usan 4 y 16 veces más"),
        Parametro("a", _P0["a"], 0, 1, 0.05, "Asimetría del error a", grupo="error", unidad="—",
                  definicion="0: error normal; 1: exponencial centrada (asimetría 2); entre ambos, una mezcla"),
        Parametro("rho", _P0["rho"], -0.8, 0.8, 0.05, "Correlación entre x y el error ρ", grupo="error", unidad="—",
                  definicion="0 es el supuesto de exogeneidad; si no, x es endógena y MCO converge a otro valor"),
        Parametro("sigma", _P0["sigma"], 0.2, 3, 0.1, "Desviación del error σ", grupo="error", unidad="u. de y",
                  definicion="desviación estándar del error"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el error no es normal, ¿con qué derecho se usa la normal para la inferencia, y qué arregla y qué no "
                 "arregla tener más datos?",
        contexto="Las distribuciones exactas de t y F (r05) exigen errores normales. La teoría asintótica los reemplaza por "
                 "la ley de los grandes números y el teorema central del límite, aplicados a promedios de x·u.",
        autores="Mann y Wald (1943), teorema de la función continua; White (1984), Asymptotic Theory for Econometricians.",
        supuestos=["Muestra aleatoria de (x, u) con segundos momentos finitos.",
                   "Var(x) > 0 y, para la consistencia, Cov(x, u) = 0 (el deslizador ρ lo rompe).",
                   "Homocedasticidad, para la forma simple de la varianza asintótica.",
                   "No se supone normalidad del error."],
        variables=[("b_1", "estimador de MCO — endógeno al muestreo"),
                   ("\\mathrm{plim}\\, b_1", "valor en que se concentra al crecer n"),
                   ("n, \\sigma, a, \\rho", "muestra y proceso del error — exógenos")],
        ecuaciones=[
            Ecuacion("b_1 = \\beta_1 + \\frac{n^{-1}\\sum (x_i - \\bar x)u_i}{n^{-1}\\sum (x_i - \\bar x)^2}", "el estimador",
                     "la verdad más un cociente de dos promedios muestrales",
                     Fuente(1208, "151", 175, "to directly apply the law of large numbers"), "(5.2)", relacion="literal",
                     notacion="β̂₁ → b₁"),
            Ecuacion("\\mathrm{plim}\\, b_1 = \\beta_1 + \\frac{\\mathrm{Cov}(x,u)}{\\mathrm{Var}(x)}", "consistencia",
                     "cada promedio converge a su momento; solo con covarianza cero queda β₁",
                     Fuente(1208, "151", 175, "the numerator and denominator converge in probability to the population quantities"), "(5.3)", relacion="literal",
                     notacion="β̂₁ → b₁"),
            Ecuacion("\\sqrt{n}\\,(b_j - \\beta_j) \\sim^a N\\left(0, \\frac{\\sigma^2}{a_j^2}\\right)", "normalidad asintótica",
                     "a_j² es el límite de la varianza de x_j que no explican los demás regresores; aquí, Var(x) = 1",
                     Fuente(1208, "156", 180, "restriction on the distribution of the error is that it has finite variance"), "s. n.", relacion="literal",
                     notacion="teorema 5.2 (i); β̂ → b"),
        ],
        derivacion=["b_1 - \\beta_1 = \\frac{n^{-1}\\sum (x_i-\\bar x)u_i}{n^{-1}\\sum (x_i-\\bar x)^2}",
                    "n^{-1}\\sum (x_i-\\bar x)^2 \\to_p \\mathrm{Var}(x)",
                    "n^{-1}\\sum (x_i-\\bar x)u_i \\to_p \\mathrm{Cov}(x,u)",
                    "n^{-1/2}\\sum (x_i-\\mu)u_i \\to_d N(0, \\sigma^2\\,\\mathrm{Var}(x)) \\quad \\mathrm{si}\\ \\mathrm{Cov}(x,u)=0",
                    "\\sqrt n\\,(b_1-\\beta_1) \\to_d N(0, \\sigma^2/\\mathrm{Var}(x))",
                    "\\rho \\neq 0: \\; u = \\rho\\sigma x + v, \\; \\mathrm{Var}(v) = \\sigma^2(1 - \\rho^2) \\;\\Rightarrow\\; \\sqrt n\\,(b_1 - \\mathrm{plim}\\, b_1) \\to_d N(0, \\sigma^2(1 - \\rho^2))"],
        intuicion="El error de estimación es un promedio de productos x·u. Promediar hace dos cosas: lo encoge, y borra "
                  "su forma hasta dejarlo normal. Pero si x y u se mueven juntas, el promedio no se encoge hacia cero: "
                  "más datos dan más precisión sobre un valor equivocado.",
        equilibrio="Cuando n crece, la distribución se concentra en el plim a la velocidad 1/√n: cuadruplicar n parte la "
                   "desviación por la mitad.",
        limitaciones=["«n grande» no es un número: depende de la asimetría de x y de u; con x muy asimétrica tarda más.",
                      "Con n pequeño la desviación exacta supera a la asintótica, porque Σ(x − x̄)² también varía.",
                      "Si Var(x) o Var(u) son infinitas, el teorema central del límite usado no vale.",
                      "Calibración ilustrativa: x exponencial con varianza 1, así que la desviación asintótica es σ/√n (con ρ ≠ 0, "
                      "σ√(1 − ρ²)/√n: la parte de u que x no explica)."],
        evolucion="Extiende r03 sin normalidad; sostiene los contrastes de r05. La endogeneidad que aquí es ρ se explica "
                  "como variable omitida (r06), error de medición (r07) o simultaneidad (r15) y se corrige con "
                  "instrumentos (r16).",
        fuentes=[Fuente(1208, "156", 180, "regardless of the population distribution of u, the OLS estima",
                        "teorema 5.2: normalidad asintótica sin normalidad del error"),
                 Fuente(1208, "151", 175, "the numerator and denominator converge in probability to the population quantities",
                        "consistencia: plim b₁ = β₁ + Cov/Var (5.3)"),
                 Fuente(955, "67", 109, "does not depend on normality of the disturbances",
                        "teorema 4.4 y el papel del teorema central del límite")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1208, "151", 175, "Sampling distributions of"), "Figure 5.1",
                          "valor de b₁ en el horizontal, densidad en el vertical",
                          "las densidades del estimador para tres tamaños de muestra (n, 4n y 16n); la roja es la normal "
                          "del teorema 5.2 para n"),
        ],
    ),
    escenarios=[
        Escenario("muestra_mayor", "n pasa de 15 a 45", {"n": 45.0},
                  "La varianza de b₁ cae en proporción a 1/n: las tres curvas se estrechan. La desviación con n (0,315 → "
                  "0,165) se acerca a la asintótica (0,258 → 0,149); la distancia a la normal baja poco (0,037 → 0,034), "
                  "porque x y el error siguen siendo muy asimétricos.",
                  cadena=["↑n", "b₁ promedia más productos x·u", "↓Var(b₁) como 1/n", "la desviación se acerca a la asintótica"],
                  fuente=Fuente(1208, "157", 181, "shrinks to zero at the rate of")),
        Escenario("endogeneidad", "x y el error se correlacionan (ρ = 0,5)", {"rho": 0.5},
                  "Las curvas se concentran alrededor de 1,5, no de 1: la estimación es inconsistente y la de 16n, "
                  "más precisa, se aleja del valor verdadero con más seguridad.",
                  cadena=["Cov(x, u) > 0", "plim b₁ = β₁ + ρσ", "↑n concentra en 1,5", "más datos no corrigen el sesgo"],
                  fuente=Fuente(1208, "153", 177, "any bias persists as the sample size grows")),
        Escenario("error_normal", "error normal con la misma muestra", {"a": 0.0},
                  "Dado x, b₁ es exactamente normal; aquí queda una distancia a la normal de límite (0,049) porque x "
                  "también es aleatoria y su dispersión cambia de muestra a muestra. Desaparece la asimetría de b₁.",
                  cadena=["a = 0", "u normal", "b₁ normal dado x", "mezcla de normales de distinta varianza"],
                  fuente=Fuente(1208, "107", 131, "error term translates into normal sampling distributions of the OLS estimators")),
        Escenario("mas_ruido", "el error se duplica (σ = 2)", {"sigma": 2.0},
                  "La misma velocidad de convergencia con el doble de desviación: hacen falta cuatro veces más "
                  "datos para la misma precisión.",
                  cadena=["↑σ", "↑varianza de b₁", "misma forma", "4n observaciones compensan"],
                  fuente=Fuente(1208, "83", 107, "means larger sampling variances for the OLS estimators")),
    ],
    verificaciones=[
        Verificacion("plim b₁ = β₁ + Cov(x,u)/Var(x)", _v_plim),
        Verificacion("varianza exacta con n pequeño y razón 2 al cuadruplicar n", _v_varianza_total),
        Verificacion("la distancia a la normal cae con n", _v_tcl),
        Verificacion("s² insesgado y consistente", _v_s2),
    ],
)
