"""simuladores/estadistica/modelos/nivel_07/e91_intervalos_cobertura.py — intervalos de confianza y su cobertura (sección VII).

Veinte intervalos de confianza de veinte muestras, y la proporción que de verdad acierta con cada método:
  media, σ desconocida:  x̄ ± t_{n−1,α/2}·s/√n  (exacto)      con z en vez de t: cobertura 2F_{t}(z) − 1, menor
  proporción:            p̂ ± z√(p̂(1−p̂)/n)  (Wald)          «más cuatro»: p' = (x+2)/(n+4)
Reúne los temas e91 (qué cubre y qué no), e92 (media) y e93 (proporción) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

_MU, _K = 50.0, 20


def _leer(p):
    return int(round(p["tipo"])), int(round(p["n"])), p["conf"] / 100, p["sigma"], p["p"]


def _wald(x, n, z):
    q = x / n
    e = z * np.sqrt(q * (1 - q) / n)
    return q - e, q + e


def _mas_cuatro(x, n, z):
    return _wald(x + 2, n + 4, z)


def _cobertura_p(metodo, n, p, z):
    """P(p ∈ intervalo), exacta: suma binomial de los x cuyo intervalo contiene p."""
    x = np.arange(n + 1.0)
    a, b = metodo(x, n, z)
    return float(D.pmf_binomial(x, n, p)[(a <= p) & (p <= b)].sum())


def _intervalos(p):
    """(a, b, verdadero) de los veinte intervalos dibujados."""
    tipo, n, conf, sigma, pr = _leer(p)
    g = np.random.default_rng(89)
    z = D.cuantil_normal(0.5 + conf / 2)
    if tipo == 1:
        x = g.normal(_MU, sigma, (_K, n))
        e = D.cuantil_t(0.5 + conf / 2, n - 1) * x.std(axis=1, ddof=1) / math.sqrt(n)
        return x.mean(axis=1) - e, x.mean(axis=1) + e, _MU
    x = (g.random((_K, n)) < pr).sum(axis=1).astype(float)
    return (*((_wald if tipo == 2 else _mas_cuatro)(x, n, z)), pr)


def _resultados(p):
    tipo, n, conf, sigma, pr = _leer(p)
    z, t = D.cuantil_normal(0.5 + conf / 2), D.cuantil_t(0.5 + conf / 2, n - 1)
    a, b, v = _intervalos(p)
    return {"cuantil t con n − 1 grados": t,
            "cuantil z": z,
            "cobertura con t (exacta)": conf,
            "cobertura con z y s": 2 * D.cdf_t(z, n - 1) - 1,
            "cobertura de Wald": _cobertura_p(_wald, n, pr, z),
            "cobertura de «más cuatro»": _cobertura_p(_mas_cuatro, n, pr, z),
            "amplitud media dibujada": float(np.mean(b - a)),
            "aciertos de los 20 dibujados": float(np.sum((a <= v) & (v <= b)))}


def _curvas(p):
    a, b, v = _intervalos(p)
    y = np.arange(1.0, _K + 1)
    si = (a <= v) & (v <= b)
    r = _resultados(p)
    tipo = _leer(p)[0]
    cob = r[("cobertura con t (exacta)", "cobertura de Wald", "cobertura de «más cuatro»")[tipo - 1]]
    return {"lineas": {"contienen el valor": (*F.horizontales(a[si], b[si], y[si]), config.AZUL2),
                       "no lo contienen": (*(F.horizontales(a[~si], b[~si], y[~si]) if (~si).any() else
                                             (np.array([v, v]), np.array([1.0, 1.0]))), config.ROJO),
                       "valor verdadero": (np.array([v, v]), np.array([0.0, _K + 1.0]), config.GRIS)},
            "anotacion": (f"{('media con t', 'proporción: Wald', 'proporción: más cuatro')[tipo - 1]}, n = {_leer(p)[1]}\n"
                          f"aciertan {si.sum()} de {_K}\n"
                          f"nivel {100 * _leer(p)[2]:.0f}%, cobertura {100 * cob:.1f}%")}


def _ecuaciones_calibradas(p):
    tipo, n, conf, sigma, pr = _leer(p)
    r = _resultados(p)
    a, b, _v = _intervalos(p)
    centro, e = (a[0] + b[0]) / 2, (b[0] - a[0]) / 2
    if tipo == 1:
        uno = (f"\\bar x \\pm t_{{{n - 1},\\,{(1 - conf) / 2:.3f}}}\\,\\frac{{s}}{{\\sqrt{{{n}}}}} = {centro:.2f} \\pm {r['cuantil t con n − 1 grados']:.3f}"
               f"\\,\\frac{{{e / r['cuantil t con n − 1 grados'] * math.sqrt(n):.2f}}}{{\\sqrt{{{n}}}}}")
    else:
        m, q = (n, "\\hat p") if tipo == 2 else (n + 4, f"p' = \\frac{{{centro * (n + 4) - 2:.0f}+2}}{{{n}+4}}: \\quad p'")
        uno = f"{q} \\pm z\\,\\mathrm{{se}} = {centro:.3f} \\pm {r['cuantil z']:.3f}\\,\\sqrt{{\\frac{{{centro:.3f}\\,({1 - centro:.3f})}}{{{m}}}}}"
    return [uno,
            f"P(\\text{{cubre, con }} z \\text{{ y }} s) = 2F_{{t}}({r['cuantil z']:.3f}) - 1 = {r['cobertura con z y s']:.4f}",
            f"P(\\text{{Wald cubre}}) = {r['cobertura de Wald']:.4f}, \\quad P(\\text{{más cuatro cubre}}) = {r['cobertura de «más cuatro»']:.4f}"]


_P0 = {"tipo": 1.0, "n": 10.0, "conf": 95.0, "sigma": 10.0, "p": 0.1}


def _v_publicados():
    """Camiones de Newbold (90%, n = 24, s = 1,695257): margen 0,593073; y 26 de 60 en Larsen y Marx: (0,308, 0,558)."""
    me = D.cuantil_t(0.95, 23) * 1.695257 / math.sqrt(24)
    a, b = _wald(26.0, 60, 1.96)
    return abs(me - 0.593073) < 2e-6 and abs(a - 0.308) < 5e-4 and abs(b - 0.558) < 1.1e-3, \
        f"Newbold: margen {me:.6f} (0,593073); Larsen y Marx: ({a:.3f}, {b:.3f}) (publican 0,308 y 0,558)"


def _v_cobertura_media():
    n, reps = 6, 40000
    x = np.random.default_rng(3).normal(_MU, 4, (reps, n))
    d = np.abs(x.mean(axis=1) - _MU) / (x.std(axis=1, ddof=1) / math.sqrt(n))
    ct, cz = float(np.mean(d <= D.cuantil_t(0.975, n - 1))), float(np.mean(d <= D.cuantil_normal(0.975)))
    tz = 2 * D.cdf_t(D.cuantil_normal(0.975), n - 1) - 1
    return abs(ct - 0.95) < 4 * math.sqrt(0.0475 / reps) and abs(cz - tz) < 4 * math.sqrt(tz * (1 - tz) / reps), \
        f"con n = 6, 40 000 muestras: t cubre {ct:.4f} (0,95) y z con s, {cz:.4f} (teoría {tz:.4f})"


def _v_cobertura_proporcion():
    n, pr, reps = 20, 0.1, 40000
    z = D.cuantil_normal(0.975)
    x = np.random.default_rng(4).binomial(n, pr, reps).astype(float)
    peor = 0.0
    for m in (_wald, _mas_cuatro):
        a, b = m(x, n, z)
        c = _cobertura_p(m, n, pr, z)
        peor = max(peor, abs(float(np.mean((a <= pr) & (pr <= b))) - c) / math.sqrt(c * (1 - c) / reps))
    w, q = _cobertura_p(_wald, n, pr, z), _cobertura_p(_mas_cuatro, n, pr, z)
    return peor < 4 and abs(q - 0.95) < abs(w - 0.95), \
        f"n = 20, p = 0,1: Wald cubre {w:.4f} y «más cuatro» {q:.4f} (simulado a {peor:.1f} errores estándar)"


def _v_raiz_n():
    a = [_resultados(dict(_P0, tipo=2.0, n=n, p=0.5))["cobertura de Wald"] for n in (20, 200)]
    z = D.cuantil_normal(0.975)
    razon = 2 * z * math.sqrt(0.25 / 50) / (2 * z * math.sqrt(0.25 / 200))
    return abs(razon - 2) < 1e-12 and abs(a[1] - 0.95) < abs(a[0] - 0.95) + 0.02, \
        f"con cuatro veces más datos la amplitud es la mitad (razón {razon:.1f}); la cobertura de Wald con p = ½ y n = 200 es {a[1]:.4f}"


def _v_dualidad():
    """El intervalo t contiene μ₀ si y solo si la prueba t bilateral no rechaza (Wasserman, p. 156)."""
    x = np.random.default_rng(5).normal(1, 2, (500, 8))
    m, se = x.mean(axis=1), x.std(axis=1, ddof=1) / math.sqrt(8)
    t = D.cuantil_t(0.975, 7)
    dentro = (m - t * se <= 0) & (0 <= m + t * se)
    pv = 2 * (1 - D.cdf_t(np.abs(m / se), 7))
    return bool(np.all(dentro == (pv >= 0.05))), f"en 500 muestras, 0 está en el intervalo del 95% exactamente cuando el valor-p ≥ 0,05 ({dentro.sum()} veces)"


MODELO = Modelo(
    id="e91", nivel=7, nombre="Intervalos de confianza y su cobertura",
    xlabel="Valor del parámetro", ylabel="Número de intervalo",
    parametros=[
        Parametro("tipo", _P0["tipo"], 1, 3, 1, "Intervalo (1 media · 2 Wald · 3 más cuatro)", grupo="método",
                  definicion="1: media con t; 2: proporción con la fórmula usual; 3: proporción con dos éxitos y dos fracasos añadidos"),
        Parametro("n", _P0["n"], 5, 200, 1, "Tamaño de muestra n", grupo="muestra", unidad="datos", definicion="observaciones de cada una de las veinte muestras"),
        Parametro("conf", _P0["conf"], 50, 99, 1, "Nivel de confianza", grupo="método", unidad="%", definicion="proporción de muestras cuyo intervalo debería contener el valor"),
        Parametro("sigma", _P0["sigma"], 2, 20, 1, "Desviación σ (media)", grupo="población", definicion="desviación de la población normal de media 50"),
        Parametro("p", _P0["p"], 0.02, 0.98, 0.02, "Proporción p", grupo="población", definicion="proporción verdadera en los intervalos para la proporción"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué significa «95% de confianza», y lo cumplen de verdad las fórmulas que se usan?",
        contexto="El intervalo se define por lo que hace en muestras repetidas: el 95% es del procedimiento, no del intervalo que "
                 "ya se calculó. Esa promesa se puede comprobar, y no todas las fórmulas la cumplen.",
        autores="Student (1908), de quien es la t (Blitzstein y Hwang, p. 479). El intervalo y su lectura son de Newbold, Carlson y Thorne; Larsen y "
                "Marx; Wasserman; y OpenStax (Calibre 11084) para «más cuatro».",
        supuestos=["Muestras aleatorias independientes.", "Población normal para el intervalo t.", "La fórmula de Wald usa la aproximación normal de p̂."],
        variables=[("x̄, s, p̂", "estadísticos — aleatorios"), ("μ, p", "parámetros — fijos"), ("t, z", "cuantiles del nivel"), ("cobertura", "probabilidad de contener el parámetro — endógena")],
        ecuaciones=[
            Ecuacion("\\bar x \\pm t_{n-1,\\alpha/2}\\,\\frac{s}{\\sqrt n}", "intervalo para la media",
                     "con σ desconocida y población normal cubre exactamente su nivel",
                     Fuente(715, "312", 336, "varianza poblacional desconocida", "intervalo t"), "(8.6)", relacion="literal"),
            Ecuacion("\\hat p \\pm z_{\\alpha/2}\\,\\sqrt{\\frac{\\hat p(1-\\hat p)}{n}}", "intervalo para la proporción",
                     "la fórmula usual (Wald), con la aproximación normal",
                     Fuente(715, "317", 341, "intervalo de confianza", "intervalo de la proporción"), "(8.8)", relacion="literal"),
            Ecuacion("p' = \\frac{x+2}{n+4}", "«más cuatro»",
                     "se fingen dos éxitos y dos fracasos más y se usa la misma fórmula con n + 4",
                     Fuente(11084, "424", 436, "We simply pretend that we have four additional observations", "más cuatro"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras: «the new sample size is n + 4, and the new count of successes is x + 2»"),
            Ecuacion("P_\\theta(\\theta \\in C_n) \\geq 1 - \\alpha", "cobertura",
                     "el intervalo es aleatorio y θ fijo: la probabilidad es del procedimiento",
                     Fuente(250, "92", 108, "the coverage of the confidence interval", "cobertura"), "s. n.", relacion="literal")],
        derivacion=["P\\left(-t_{n-1,\\alpha/2} < \\frac{\\bar x - \\mu}{s/\\sqrt n} < t_{n-1,\\alpha/2}\\right) = 1 - \\alpha",
                    "\\Rightarrow P\\left(\\bar x - t\\,\\frac{s}{\\sqrt n} < \\mu < \\bar x + t\\,\\frac{s}{\\sqrt n}\\right) = 1 - \\alpha",
                    "\\text{con } z: \\quad P\\left(|t_{n-1}| < z\\right) = 2F_{t_{n-1}}(z) - 1 < 1 - \\alpha"],
        intuicion="Antes de mirar los datos, el intervalo tiene un 95% de probabilidad de atrapar a μ; después, o lo tiene o no. De veinte "
                  "intervalos, uno fallará en promedio, y nadie sabe cuál.",
        equilibrio="El intervalo t cubre exactamente su nivel si la población es normal. Wald cubre menos cuando np es pequeño; añadir dos "
                   "éxitos y dos fracasos lo corrige casi del todo (con n = 20 y p = 0,1, de 87,6% a 95,7%).",
        limitaciones=["El intervalo no corrige sesgos de selección ni de medición.", "Con población muy asimétrica y n pequeño el t tampoco cubre su nivel.",
                      "«Más cuatro» es para un nivel de 90% o más y al menos diez datos, dice la obra.", "Los veinte intervalos salen de una semilla fija."],
        evolucion="Usa la t (e61), la aproximación normal de la binomial (e50) y el margen de error (e80). Es la otra cara de la prueba de "
                  "hipótesis (e99).",
        fuentes=[Fuente(542, "304", 315, "refers to the procedure by which the interval is constructed", "el 95% es del procedimiento"),
                 Fuente(250, "93", 109, "The fact that a confidence interval is not a probability statement", "no es una probabilidad sobre el parámetro")],
        graficos=[FuenteGrafica("reproduce", Fuente(723, "311", 335, "nuestros intervalos podrían verse como",
                                           "veinte intervalos"),
                                "FIGURA 8.9", ejes="valor del parámetro (x) y número de intervalo (y)",
                                como="veinte intervalos horizontales y la vertical del valor verdadero; se distinguen los que no lo contienen")],
    ),
    escenarios=[
        Escenario("menos_confianza", "90% de confianza", {"conf": 90.0},
                  "Los intervalos se acortan y fallan más: el precio de la precisión es equivocarse dos de cada veinte veces en vez de una.",
                  cadena=["↓confianza", "↓t", "intervalos más cortos", "más fallos"],
                  fuente=Fuente(715, "308", 332, "si se reduce el nivel de confianza", "menos confianza, intervalo más corto")),
        Escenario("mas_datos", "cuatro veces más datos (n = 40)", {"n": 40.0},
                  "La amplitud cae algo más de la mitad (también baja t) y la cobertura sigue en 95%: más datos dan precisión, no más confianza.",
                  cadena=["n de 10 a 40", "s/√n a la mitad", "t de 2,26 a 2,02", "misma cobertura"],
                  fuente=Fuente(715, "308", 332, "si se multiplica por 4 el tamaño de la muestra", "cuatro veces más datos")),
        Escenario("proporcion_wald", "una proporción pequeña con la fórmula usual", {"tipo": 2.0, "n": 20.0},
                  "Con p = 0,1 y n = 20, el intervalo de Wald dice 95% y cubre 87,6%: si sale x = 0 se reduce a un punto.",
                  cadena=["np = 2: pocos éxitos", "el error estándar estimado se queda corto", "x = 0 da amplitud 0", "cobertura 88%"],
                  fuente=Fuente(11084, "424", 436, "Studies have shown that the resulting estimation of the standard deviation can be flawed", "el error de la fórmula usual")),
        Escenario("mas_cuatro", "la misma proporción con «más cuatro»", {"tipo": 3.0, "n": 20.0},
                  "Fingir dos éxitos y dos fracasos más corre el intervalo hacia 1/2 y lo ensancha: la cobertura sube a 95,7%. Que de estos veinte "
                  "acierten 17 es azar: veinte muestras no miden una cobertura.",
                  cadena=["p' = (x+2)/(n+4)", "intervalo hacia 1/2", "nunca degenera", "cobertura cercana a 95%"],
                  fuente=Fuente(11084, "424", 436, "there is a simple adjustment that allows us to produce more accurate confidence intervals", "más cuatro")),
    ],
    verificaciones=[
        Verificacion("intervalos publicados (Newbold; Larsen y Marx)", _v_publicados),
        Verificacion("cobertura de t y de z con s", _v_cobertura_media),
        Verificacion("cobertura de Wald y de «más cuatro»", _v_cobertura_proporcion),
        Verificacion("amplitud y raíz de n", _v_raiz_n),
        Verificacion("dualidad con la prueba de hipótesis", _v_dualidad),
    ],
)
