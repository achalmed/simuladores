"""simuladores/estadistica/modelos/nivel_09/e113_ji_cuadrado.py — ji cuadrado: bondad de ajuste e independencia (sección IX).

χ² = Σ (f − e)²/e compara lo observado con lo esperado bajo H₀:
  bondad de ajuste:  e_i = n·p_i,                         k − 1 grados de libertad
  independencia:     e_ij = (total fila)(total columna)/n, (r−1)(c−1) grados de libertad
Los dos casos base son los de Anderson y Sweeney: la participación de mercado (χ² = 7,34) y las cervezas (χ² = 6,12). `desv`
escala la desviación observada y `n`, el tamaño de la muestra. Reúne los temas e113 y e114 del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_P_H0 = np.array([0.30, 0.50, 0.20])
_OBS = np.array([48.0, 98.0, 54.0])                                  # Scott Marketing Research, n = 200
_CERVEZA = np.array([[20.0, 40.0, 20.0], [30.0, 30.0, 10.0]])        # Alber's, n = 150


def ji2(obs, esp):
    return float(np.sum((obs - esp) ** 2 / esp))


def esperadas(tabla):
    return np.outer(tabla.sum(axis=1), tabla.sum(axis=0)) / tabla.sum()


def _tabla(p):
    """(observadas, esperadas) con la desviación escalada por `desv` y el total llevado a n."""
    n = int(round(p["n"]))
    if int(round(p["modo"])) == 1:
        e = n * _P_H0
        return e + p["desv"] * (_OBS / 200 * n - e), e
    e = esperadas(_CERVEZA) * n / 150
    return e + p["desv"] * (_CERVEZA * n / 150 - e), e


def _potencia(gl, c, lam):
    """P(χ² no central > c): mezcla de Poisson de ji cuadrados centrales."""
    j = np.arange(int(lam / 2 + 9 * math.sqrt(lam / 2 + 1) + 20))
    w = D.pmf_poisson(j, lam / 2) if lam > 0 else np.where(j == 0, 1.0, 0.0)
    return float(1 - sum(wi * D.cdf_chi2(c, gl + 2 * ji) for wi, ji in zip(w, j) if wi > 1e-12))


def _resultados(p):
    o, e = _tabla(p)
    x2, gl, a = ji2(o, e), 2, p["alfa"] / 100
    c = D.cuantil_chi2(1 - a, gl)
    return {"estadístico χ²": x2, "grados de libertad": float(gl), "valor crítico": c,
            "valor-p": 1 - D.cdf_chi2(x2, gl),
            "menor frecuencia esperada": float(e.min()),
            "contribución de la celda mayor": float(np.max((o - e) ** 2 / e)),
            "potencia si esa es la verdad": _potencia(gl, c, x2)}


def _curvas(p):
    r = _resultados(p)
    x2, c = r["estadístico χ²"], r["valor crítico"]
    x = np.linspace(0.02, max(14.0, 1.25 * x2), 300)
    cola = np.linspace(c, x[-1], 120)
    return {"lineas": {"densidad $\\chi^2_2$": (x, D.pdf_chi2(x, 2), config.AZUL2),
                       "contorno de la cola α": (np.concatenate([[c], cola]), np.concatenate([[0.0], D.pdf_chi2(cola, 2)]), config.ROJO),
                       "estadístico observado": (np.array([x2, x2]), np.array([0.0, 0.30]), config.DORADO)},
            "anotacion": (f"{('bondad de ajuste', 'independencia')[int(round(p['modo'])) - 1]}, n = {p['n']:.0f}\n"
                          f"χ² = {x2:.2f} (crítico {c:.2f})\n"
                          f"valor-p = {r['valor-p']:.4f}")}


def _ecuaciones_calibradas(p):
    o, e = _tabla(p)
    r = _resultados(p)
    t = " + ".join(f"\\frac{{({a:.1f}-{b:.1f})^2}}{{{b:.1f}}}" for a, b in zip(o.ravel()[:3], e.ravel()[:3]))
    if int(round(p["modo"])) == 1:
        esp = f"e = {p['n']:.0f}\\,(0.3;\\ 0.5;\\ 0.2) = ({e[0]:.1f};\\ {e[1]:.1f};\\ {e[2]:.1f})"
    else:
        esp = f"e_{{12}} = \\frac{{({e[0].sum():.1f})({e[:, 1].sum():.1f})}}{{{p['n']:.0f}}} = {e[0, 1]:.2f}"
    return [esp, f"\\chi^2 = {t}{'' if o.size == 3 else ' + \\cdots'} = {r['estadístico χ²']:.3f}",
            f"P(\\chi^2_2 > {r['estadístico χ²']:.3f}) = {r['valor-p']:.4f}"]


_P0 = {"modo": 1.0, "desv": 1.0, "n": 200.0, "alfa": 5.0}


def _v_mercado():
    r = _resultados(_P0)
    return abs(r["estadístico χ²"] - 7.34) < 1e-9 and abs(r["valor-p"] - 0.0255) < 5e-5 and abs(r["valor crítico"] - 5.991) < 5e-4, \
        f"Scott Marketing: χ² = {r['estadístico χ²']:.2f} (7,34), valor-p {r['valor-p']:.4f} (0,0255), crítico {r['valor crítico']:.3f} (5,991)"


def _v_cerveza():
    x2 = ji2(_CERVEZA, esperadas(_CERVEZA))
    e = esperadas(_CERVEZA)
    return abs(x2 - 6.122) < 5e-4 and abs(1 - D.cdf_chi2(x2, 2) - 0.047) < 5e-4 and abs(e[0, 1] - 37.33) < 0.005, \
        f"Alber's: e₁₂ = {e[0, 1]:.2f} (37,33), χ² = {x2:.3f} (6,122), valor-p {1 - D.cdf_chi2(x2, 2):.4f} (0,047)"


def _v_nivel():
    g, reps = np.random.default_rng(113), 40000
    f = g.multinomial(200, _P_H0, reps)
    e = 200 * _P_H0
    x2 = ((f - e) ** 2 / e).sum(axis=1)
    q = float(np.mean(x2 > D.cuantil_chi2(0.95, 2)))
    f2 = g.multinomial(150, (esperadas(_CERVEZA) / 150).ravel(), 20000).reshape(-1, 2, 3).astype(float)
    r, c = f2.sum(axis=2, keepdims=True), f2.sum(axis=1, keepdims=True)
    esp = r * c / 150
    q2 = float(np.mean(((f2 - esp) ** 2 / esp).sum(axis=(1, 2)) > D.cuantil_chi2(0.95, 2)))
    return abs(q - 0.05) < 0.006 and abs(q2 - 0.05) < 0.008, \
        f"si H₀ es cierta se rechaza el {100 * q:.2f}% (ajuste) y el {100 * q2:.2f}% (independencia); la aproximación χ² es buena con e ≥ 5"


def _v_dos_categorias():
    x, n, p0 = 34.0, 60, 0.45
    z = (x / n - p0) / math.sqrt(p0 * (1 - p0) / n)
    x2 = ji2(np.array([x, n - x]), n * np.array([p0, 1 - p0]))
    t = np.array([[18.0, 12.0], [10.0, 20.0]])
    a, b, c, d = t.ravel()
    phi2 = (a * d - b * c) ** 2 / (30 * 30 * 28 * 32)
    return abs(x2 - z * z) < 1e-10 and abs(ji2(t, esperadas(t)) - 60 * phi2) < 1e-10, \
        f"con dos categorías χ² = z² ({x2:.4f}) y en una tabla 2×2 χ² = n(ad − bc)²/(productos de los totales)"


def _v_potencia():
    p = dict(_P0, desv=1.0)
    o, e = _tabla(p)
    g, reps = np.random.default_rng(114), 40000
    f = g.multinomial(200, o / 200, reps)
    q = float(np.mean(((f - e) ** 2 / e).sum(axis=1) > D.cuantil_chi2(0.95, 2)))
    teo = _resultados(p)["potencia si esa es la verdad"]
    return abs(q - teo) < 0.02, f"si las cuotas verdaderas fueran las observadas, se rechazaría el {100 * q:.1f}% (aproximación no central: {100 * teo:.1f}%)"


MODELO = Modelo(
    id="e113", nivel=9, nombre="Ji cuadrado: bondad de ajuste e independencia",
    xlabel="Estadístico $\\chi^2$", ylabel="Densidad",
    parametros=[
        Parametro("modo", _P0["modo"], 1, 2, 1, "Prueba (1 ajuste · 2 independencia)", grupo="prueba", definicion="1: cuotas de mercado; 2: preferencia de cerveza según el género"),
        Parametro("desv", _P0["desv"], 0, 2, 0.1, "Desviación observada (1 = la de la obra)", grupo="datos",
                  definicion="multiplica la distancia entre lo observado y lo esperado; 0 es coincidencia perfecta"),
        Parametro("n", _P0["n"], 30, 600, 10, "Tamaño de muestra n", grupo="datos", unidad="datos", definicion="total de observaciones, con las mismas proporciones"),
        Parametro("alfa", _P0["alfa"], 1, 20, 1, "Nivel de significancia α", grupo="prueba", unidad="%", definicion="probabilidad de rechazar si H₀ es cierta"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánta distancia entre lo observado y lo esperado hace falta para dudar de unas proporciones, o de que dos variables sean independientes?",
        contexto="Karl Pearson propuso en 1900 la primera prueba de bondad de ajuste: resume todas las discrepancias en un solo número de "
                 "distribución conocida. El mismo número sirve para la independencia en una tabla.",
        autores="Pearson (1900), según Larsen y Marx (p. 499) y Mendenhall, Beaver y Beaver (p. 595).",
        supuestos=["Observaciones independientes clasificadas en categorías excluyentes.", "Frecuencias esperadas de 5 o más.", "H₀ fijada antes de ver los datos."],
        variables=[("f, e", "frecuencias observadas y esperadas"), ("p_i", "proporciones de H₀ (en independencia, los totales entre n)"), ("χ²", "estadístico — aleatorio"), ("k, r, c", "categorías, filas y columnas")],
        ecuaciones=[
            Ecuacion("\\chi^2 = \\sum_{i=1}^k \\frac{(f_i - e_i)^2}{e_i}", "bondad de ajuste",
                     "la discrepancia de cada categoría en proporción a lo esperado; k − 1 grados de libertad",
                     Fuente(896, "475", 509, "Grandes diferencias entre estas frecuencias harán dudar sobre el supuesto", "estadístico"), "(12.1)", relacion="literal"),
            Ecuacion("e_{ij} = \\frac{(\\text{total de la fila } i)(\\text{total de la columna } j)}{\\text{tamaño de la muestra}}", "frecuencias esperadas",
                     "si las variables son independientes, la proporción conjunta es el producto",
                     Fuente(896, "481", 515, "La generalización de esta expresión lleva a la fórmula siguiente", "frecuencias esperadas"), "(12.2)", relacion="literal"),
            Ecuacion("\\chi^2 = \\sum_i \\sum_j \\frac{(f_{ij} - e_{ij})^2}{e_{ij}}", "independencia",
                     "con r filas y c columnas, (r−1)(c−1) grados de libertad (en la obra, n filas y m columnas)",
                     Fuente(896, "481", 515, "frecuencia observada en la categoría de la fila", "estadístico"), "(12.3)", relacion="literal"),
            Ecuacion("P(\\chi^2_{k-1} > t)", "valor-p", "el área de la cola a la derecha del estadístico observado",
                     Fuente(250, "160", 176, "This implies that the p-value is the tail area", "valor-p"), "s. n.", relacion="literal")],
        derivacion=["e_i = n\\,p_i \\quad \\text{(bondad de ajuste)}",
                    "e_{ij} = n\\,p_i\\,p_j = n\\,\\frac{f_{i\\cdot}}{n}\\,\\frac{f_{\\cdot j}}{n} = \\frac{f_{i\\cdot}\\,f_{\\cdot j}}{n} \\quad \\text{(independencia)}",
                    "\\chi^2 = \\sum \\frac{(f-e)^2}{e} \\to \\chi^2_{k-1} \\quad \\text{o} \\quad \\chi^2_{(r-1)(c-1)}"],
        intuicion="Cada celda aporta su sorpresa: cuánto se aleja, al cuadrado y en proporción a lo que se esperaba. Con muchos datos, cualquier "
                  "diferencia pequeña acaba siendo significativa, porque χ² crece con n a igual proporción.",
        equilibrio="χ² es 0 si todo coincide y es proporcional al cuadrado de la desviación y a n. Bajo H₀ se distribuye aproximadamente como χ².",
        limitaciones=["Con frecuencias esperadas menores que 5 la aproximación puede fallar (en independencia, con n por debajo de 54).", "Dice que hay diferencia, no dónde ni de qué tamaño.",
                      "Con desv distinto de 1 las frecuencias no son enteras: es un perfil ilustrativo."],
        evolucion="Usa la χ² (e61) y la lógica de e99. Con dos categorías es la prueba z de una proporción.",
        fuentes=[Fuente(896, "475", 509, "Grandes diferencias entre estas frecuencias harán dudar sobre el supuesto", "la idea del estadístico"),
                 Fuente(896, "483", 517, "la variable de las columnas es independiente de la variable de las filas", "la prueba de independencia")],
        graficos=[FuenteGrafica("reproduce", Fuente(250, "160", 176, "This implies that the p-value is the tail area",
                                           "la densidad χ² y la cola"),
                                "FIGURE 10.5", ejes="estadístico (x) y densidad χ² (y)",
                                como="la densidad χ² con 2 grados, la cola del nivel α y la vertical del estadístico observado")],
    ),
    escenarios=[
        Escenario("independencia", "preferencia de cerveza y género", {"modo": 2.0, "n": 150.0},
                  "χ² = 6,12 supera 5,99: con 5% se rechaza la independencia, por poco (valor-p 0,047).",
                  cadena=["esperadas = fila × columna / n", "χ² = 6,12", "2 grados de libertad", "valor-p 0,047"],
                  fuente=Fuente(896, "483", 517, "Resultados de Minitab para la prueba de independencia de", "cervezas: 6,122 y 0,047")),
        Escenario("coincide", "lo observado coincide con lo esperado", {"desv": 0.0},
                  "Con f = e en todas las celdas χ² = 0 y el valor-p es 1: no hay nada contra H₀, lo que no la demuestra.",
                  cadena=["f = e", "χ² = 0", "valor-p = 1", "no se rechaza"],
                  fuente=Fuente(896, "475", 509, "Grandes diferencias entre estas frecuencias harán dudar sobre el supuesto", "se rechaza solo si el estadístico es grande")),
        Escenario("nivel_1", "nivel de 1%", {"alfa": 1.0},
                  "El crítico sube de 5,99 a 9,21 y los mismos datos (χ² = 7,34, valor-p 0,0255) ya no bastan para rechazar.",
                  cadena=["↓α", "↑valor crítico", "7,34 < 9,21", "no se rechaza"],
                  fuente=Fuente(250, "157", 173, "For each α we can ask: does our test reject", "el nivel y el valor-p")),
    ],
    verificaciones=[
        Verificacion("participación de mercado (7,34; 0,0255)", _v_mercado),
        Verificacion("cerveza y género (6,122; 0,047)", _v_cerveza),
        Verificacion("nivel de la prueba por simulación", _v_nivel),
        Verificacion("dos categorías: χ² = z²; tabla 2×2", _v_dos_categorias),
        Verificacion("potencia contra simulación", _v_potencia),
    ],
)
