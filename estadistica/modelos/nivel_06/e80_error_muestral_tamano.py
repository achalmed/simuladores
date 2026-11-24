"""simuladores/estadistica/modelos/nivel_06/e80_error_muestral_tamano.py — error muestral y tamaño de muestra (sección VI).

Margen de error de una proporción con muestreo aleatorio simple y nivel de confianza 1−α:
  E = z·√(p(1−p)/n)·√((N−n)/(N−1))
  n₀ = z²p(1−p)/E²   →   n = n₀/(1 + (n₀−1)/N)  (población finita)
Reúne los temas e80 (error muestral y tamaño de muestra), e84 (distribución muestral de la proporción), e89 (error
estándar) y e96 (tamaño de muestra para estimar) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _leer(p):
    return p["p"] / 100, p["E"] / 100, D.cuantil_normal(0.5 + p["conf"] / 200), p["N"] * 1000


def _margen(n, p, z, N):
    """Margen de error de una muestra de n (arreglo o escalar); 0 si se censa a todos."""
    n = np.asarray(n, float)
    return z * np.sqrt(p * (1 - p) / n) * np.sqrt(np.clip((N - n) / (N - 1), 0, None))


def _tamanos(p):
    pr, E, z, N = _leer(p)
    n0 = z * z * pr * (1 - pr) / (E * E)
    return n0, n0 / (1 + (n0 - 1) / N)


def _resultados(p):
    pr, E, z, N = _leer(p)
    n0, nf = _tamanos(p)
    n = min(N, math.ceil(nf - 1e-9))
    return {"z del nivel de confianza": z,
            "n con población infinita": math.ceil(n0 - 1e-9),
            "n final (población finita)": float(n),
            "error estándar con ese n (puntos)": 100 * float(_margen(n, pr, 1.0, N)),
            "margen con ese n (puntos)": 100 * float(_margen(n, pr, z, N)),
            "n si p = 50% (el peor caso)": math.ceil(z * z * 0.25 / (E * E) - 1e-9),
            "n para la mitad del margen": math.ceil(4 * n0 - 1e-9)}


def _curvas(p):
    pr, E, z, N = _leer(p)
    r = _resultados(p)
    nf = r["n final (población finita)"]
    x = np.linspace(max(20, nf / 12), max(60.0, 2.6 * nf), 240)
    return {"lineas": {"con población finita": (x, 100 * _margen(np.minimum(x, N), pr, z, N), config.AZUL2),
                       "con población infinita": (x, 100 * z * np.sqrt(pr * (1 - pr) / x), config.GRIS),
                       "margen buscado": (x, np.full_like(x, 100 * E), config.ROJO)},
            "puntos": [(nf, 100 * E, f"n = {nf:,.0f}".replace(",", " "))],
            "anotacion": (f"p = {100 * pr:g}%, confianza {p['conf']:g}%, N = " + f"{N:,.0f}\n".replace(",", " ")
                          + f"población infinita: n = {r['n con población infinita']:.0f}\n"
                          + f"la mitad del margen: n = {r['n para la mitad del margen']:.0f}")}


def _ecuaciones_calibradas(p):
    pr, E, z, N = _leer(p)
    n0, nf = _tamanos(p)
    n = _resultados(p)["n final (población finita)"]
    return [f"\\mathrm{{se}}(\\hat p) = \\sqrt{{\\frac{{{pr:.2f}\\,({1 - pr:.2f})}}{{{n:.0f}}}}} = {math.sqrt(pr * (1 - pr) / n):.4f}",
            f"E = {z:.3f}\\,({math.sqrt(pr * (1 - pr) / n):.4f})\\,\\sqrt{{\\frac{{{N:.0f} - {n:.0f}}}{{{N:.0f} - 1}}}} = {float(_margen(n, pr, z, N)):.4f}",
            f"n_0 = \\frac{{({z:.3f})^2 ({pr:.2f})({1 - pr:.2f})}}{{({E:.3f})^2}} = {n0:.1f}",
            f"n = \\frac{{{n0:.1f}}}{{1 + ({n0:.1f} - 1)/{N:.0f}}} = {nf:.1f}"]


_P0 = {"p": 50.0, "E": 3.0, "conf": 95.0, "N": 1000.0}


def _v_ejemplos():
    """Anderson: 1515 golfistas (p* = 0,44, E = 0,025); Larsen y Marx: margen de 597 entrevistas = 4,0%."""
    g = _resultados(dict(_P0, p=44.0, E=2.5, N=2000.0))["n con población infinita"]
    m = float(_margen(597, 0.5, 1.96, 1e12))
    clasico = _resultados(_P0)["n con población infinita"]
    return g == 1515 and abs(m - 0.040) < 5e-4 and clasico == 1068, \
        f"Anderson: n = {g:.0f} (1515); Larsen y Marx: margen {100 * m:.2f}% con n = 597 (4%); ±3% al 95% pide {clasico:.0f}"


def _v_cuadruple():
    peor = 0.0
    for E in (2.0, 5.0):
        a, b = _tamanos(dict(_P0, E=E))[0], _tamanos(dict(_P0, E=E / 2))[0]
        peor = max(peor, abs(b / a - 4))
    return peor < 1e-9, f"mitad de margen, cuatro veces la muestra (error {peor:.0e}): el precio de la raíz de n"


def _v_cobertura():
    """Con el n calculado, la probabilidad exacta (binomial) de quedar a menos de E ronda el nivel pedido."""
    n, q = 1068, []
    for pr in (0.5, 0.3):
        k = np.arange(n + 1)
        b = D.pmf_binomial(k, n, pr)
        q.append(float(b[np.abs(k / n - pr) <= 0.03].sum()))
    return abs(q[0] - 0.95) < 0.01 and q[1] > 0.95, \
        f"con n = 1068, P(|p̂ − p| ≤ 3 puntos) = {q[0]:.4f} si p = 50% y {q[1]:.4f} si p = 30% (el 50% es el peor caso)"


def _v_finita():
    """Muestreo sin reposición (hipergeométrico simulado): la varianza lleva el factor (N−n)/(N−1)."""
    N, n, pr, reps = 500, 200, 0.4, 40000
    f = np.random.default_rng(80).hypergeometric(int(N * pr), N - int(N * pr), n, reps) / n
    teo = pr * (1 - pr) / n * (N - n) / (N - 1)
    censo = float(_margen(N, pr, 1.96, N))
    return abs(f.var() / teo - 1) < 4 * math.sqrt(2 / reps) and censo == 0, \
        f"sin reposición (N = 500, n = 200): varianza simulada/teórica = {f.var() / teo:.4f}; con n = N el margen es {censo:.0f}"


MODELO = Modelo(
    id="e80", nivel=6, nombre="Error muestral y tamaño de muestra",
    xlabel="Tamaño de la muestra $n$", ylabel="Margen de error (puntos porcentuales)",
    parametros=[
        Parametro("p", _P0["p"], 5, 95, 1, "Proporción esperada p", grupo="población", unidad="%",
                  definicion="lo que se espera medir; si no se sabe, 50% es el caso que pide más muestra"),
        Parametro("N", _P0["N"], 1, 5000, 1, "Población N", grupo="población", unidad="miles",
                  definicion="tamaño de la población; solo importa si la muestra es una parte apreciable de ella"),
        Parametro("E", _P0["E"], 1, 10, 0.5, "Margen de error E", grupo="precisión", unidad="puntos",
                  definicion="distancia máxima que se tolera entre la proporción muestral y la verdadera"),
        Parametro("conf", _P0["conf"], 80, 99, 1, "Confianza", grupo="precisión", unidad="%",
                  definicion="en qué proporción de las muestras se quiere cumplir ese margen"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿A cuántas personas hay que encuestar para equivocarse en tres puntos o menos, y por qué casi no importa cuántas "
                 "personas tenga el país?",
        contexto="Antes de encuestar hay que decidir a cuántos. La fórmula del tamaño "
                 "de muestra es el margen de error despejado: dice cuánto cuesta la precisión.",
        autores="Las obras citadas: Anderson, Sweeney y Williams (tamaño de muestra), Newbold, Carlson y Thorne (población finita), Larsen "
                "y Marx (margen de error) y Wasserman (error estándar).",
        supuestos=["Muestreo aleatorio simple.", "Proporción muestral casi normal.",
                   "Sin sesgo de cobertura ni de no respuesta: el margen solo mide el azar."],
        variables=[("p̂", "proporción muestral — aleatoria"), ("n", "tamaño de la muestra — endógena"),
                   ("p, N", "proporción y población — exógenas"), ("E, z", "margen y cuantil del nivel de confianza")],
        ecuaciones=[
            Ecuacion("\\mathrm{se}(\\hat p_n) = \\sqrt{\\frac{p(1-p)}{n}}", "error estándar de la proporción",
                     "cuánto varía de muestra a muestra; máximo con p = 1/2",
                     Fuente(250, "91", 107, "The estimated standard error is", "error estándar"), "s. n.", relacion="literal"),
            Ecuacion("\\bar p \\pm z_{\\alpha/2}\\,\\sqrt{\\frac{\\bar p(1-\\bar p)}{n}}", "intervalo y margen de error",
                     "lo que se suma y se resta es el margen E",
                     Fuente(896, "329", 363, "intervalo de confianza para", "intervalo para la proporción"), "(8.6)", relacion="literal"),
            Ecuacion("n = \\frac{(z_{\\alpha/2})^2\\,p^*(1-p^*)}{E^2}", "tamaño de muestra",
                     "el margen despejado: crece con el cuadrado de la precisión",
                     Fuente(896, "330", 364, "se necesita, entonces, un valor planeado de", "tamaño de muestra"), "(8.7)", relacion="literal",
                     notacion="p* → p"),
            Ecuacion("\\sigma_{\\bar X} = \\frac{\\sigma}{\\sqrt n}\\,\\sqrt{\\frac{N-n}{N-1}}", "población finita",
                     "si n no es pequeño frente a N, el error típico se reduce; con σ² = p(1−p)",
                     Fuente(715, "257", 281, "Si el tamaño de la muestra, n, no es pequeño en comparación", "población finita"), "(7.4)", relacion="literal")],
        derivacion=["E = z\\,\\sqrt{\\frac{p(1-p)}{n}} \\;\\Rightarrow\\; n_0 = \\frac{z^2 p(1-p)}{E^2}",
                    "E^2 = z^2\\,\\frac{p(1-p)}{n}\\,\\frac{N-n}{N-1} \\;\\Rightarrow\\; n\\,(N-1) = n_0\\,(N-n) \\;\\Rightarrow\\; n = \\frac{n_0}{1 + (n_0-1)/N}",
                    "p(1-p) \\leq \\frac14 \\;\\Rightarrow\\; E \\leq \\frac{z}{2\\sqrt n}"],
        intuicion="La cucharada de sopa basta si está bien revuelta, sea la olla grande o chica: lo que fija la precisión es la "
                  "cucharada (n), no la olla (N). Y la precisión es cara: de 3 a 1,5 puntos, cuatro veces más encuestas.",
        equilibrio="n crece con z² y con 1/E², es máximo en p = 50% y casi no depende de N en cuanto N es muchas veces n₀: con tres puntos de margen son 1031 si N = 30 000 y 1066 si N = un millón.",
        limitaciones=["El margen no incluye el sesgo: una muestra enorme mal tomada puede ser peor que una pequeña y aleatoria (e79).",
                      "Con p cerca de 0 o 1 la normal aproxima mal y el margen en puntos puede ser mayor que p.",
                      "Vale para el muestreo aleatorio simple: otro diseño (por conglomerados, temas e75 y e81) tiene otra precisión."],
        evolucion="Aplica el error estándar (e02, e28). Los intervalos que se construyen con este margen y su cobertura real están en "
                  "e91; el diseño de la encuesta, en la sección de muestreo (e75 a e81).",
        fuentes=[Fuente(896, "331", 365, "en caso de duda acerca del valor planeado apropiado, sabemos que",
                        "la fórmula de n para una proporción y el peor caso p = 0,5"),
                 Fuente(542, "305", 316, "is half the maximum width of a 95%", "definición de margen de error, 1,96/(2√n)"),
                 Fuente(715, "257", 281, "Si el tamaño de la muestra, n, no es pequeño en comparación", "el factor de población finita")],
        referencias=["pendiente: el efecto de diseño deff = 1 + (m−1)ρ (Kish o Lohr): Lohr, Calibre 11202, no tiene texto extraíble; "
                     "por eso e81 no entra en este modelo"],
        graficos=[FuenteGrafica("deriva", Fuente(896, "330", 364, "se necesita, entonces, un valor planeado de",
                                           "el margen de error y su despeje"),
                                "(8.7)", ejes="tamaño de muestra n (x) y margen de error en puntos (y)",
                                como="E = z·√(p(1−p)/n) (de 8.6 y 8.7), con y sin el factor (N−n)/(N−1) de la (7.4) de Newbold, y la recta del margen buscado",
                                busqueda=[715, 896, 723, 542, 250, 11084, 11085, 9802])],
    ),
    escenarios=[
        Escenario("mitad_del_margen", "se quiere la mitad del margen (1,5 puntos)", {"E": 1.5},
                  "La muestra pasa de 1066 a 4251: cuatro veces más para la mitad del error (en una población infinita, de 1068 a 4269).",
                  cadena=["E a la mitad", "n ∝ 1/E²", "n × 4", "costo × 4"],
                  fuente=Fuente(715, "308", 332, "si se multiplica por 4 el tamaño de la muestra", "mitad de amplitud, cuatro veces la muestra")),
        Escenario("poblacion_pequena", "una población de 3000 personas", {"N": 3.0},
                  "Con 3000 personas bastan 788: la muestra es una cuarta parte de la población y cada dato nuevo quita "
                  "incertidumbre de verdad. Con un millón hacían falta 1066.",
                  cadena=["↓N", "factor (N−n)/(N−1) < 1", "menos error con el mismo n", "n baja a 788"],
                  fuente=Fuente(715, "257", 281, "Si el tamaño de la muestra, n, no es pequeño en comparación", "población finita")),
        Escenario("golfistas", "el sondeo de golfistas de Anderson y Sweeney (p* = 44%, E = 2,5)", {"p": 44.0, "E": 2.5},
                  "Con un valor planeado de 44% y 2,5 puntos de margen hacen falta 1515 (1513 si la población es de un millón).",
                  cadena=["p* = 0,44", "p*(1 − p*) = 0,2464", "E = 0,025", "n₀ = 1514,5 → 1515"],
                  fuente=Fuente(896, "331", 365, "para obtener el margen de error deseado", "1515 golfistas")),
        Escenario("mas_confianza", "99% de confianza", {"conf": 99.0},
                  "El cuantil pasa de 1,96 a 2,58 y la muestra, de 1066 a 1840: se paga con el cuadrado de z.",
                  cadena=["↑confianza", "z de 1,96 a 2,58", "n ∝ z²", "n × 1,73"],
                  fuente=Fuente(715, "308", 332, "si se reduce el nivel de confianza", "confianza y margen")),
    ],
    verificaciones=[
        Verificacion("ejemplos de Anderson (1515) y de Larsen y Marx (4%)", _v_ejemplos),
        Verificacion("mitad de margen = cuatro veces la muestra", _v_cuadruple),
        Verificacion("cobertura exacta con el n calculado", _v_cobertura),
        Verificacion("población finita: la varianza sin reposición", _v_finita),
    ],
)
