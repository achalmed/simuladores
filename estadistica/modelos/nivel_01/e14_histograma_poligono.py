"""simuladores/estadistica/modelos/nivel_01/e14_histograma_poligono.py — histograma, polígono y ojiva (sección I).

Los mismos 100 datos (las estaturas del ejemplo 2.7 de OpenStax) agrupados de distintas maneras:
  f_i = n_i/N      F_i = N_i/N      d_i = n_i/c_i      marca x_i = (L_{i−1} + L_i)/2
  reglas para el número de clases: √N y Sturges, K = E[3/2 + log N/log 2]
Reúne los temas e12 (distribución de frecuencias), e13 (tabla: absoluta, relativa, acumulada), e14 y e16 (datos agrupados y
sin agrupar) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

# Ejemplo 2.7 de OpenStax: estaturas, en pulgadas, de 100 futbolistas semiprofesionales (valor, repeticiones).
_REP = [(60, 1), (60.5, 1), (61, 2), (61.5, 1), (63.5, 3), (64, 7), (64.5, 8), (66, 10), (66.5, 11), (67, 12), (67.5, 7),
        (68, 2), (69, 10), (69.5, 5), (70, 6), (70.5, 3), (71, 3), (72, 3), (72.5, 2), (73, 1), (73.5, 1), (74, 1)]
_DATOS = np.repeat([v for v, _ in _REP], [r for _, r in _REP]).astype(float)
_N = len(_DATOS)
_FIN = 74.05                                          # el mayor dato (74) más 0,05, como en la obra


def _clases(p):
    """(límites, frecuencias absolutas): clases de ancho h desde `inicio` hasta cubrir el dato mayor."""
    k = int(math.ceil((_FIN - p["inicio"]) / p["h"] - 1e-9))
    lim = p["inicio"] + p["h"] * np.arange(k + 1)
    return lim, np.histogram(_DATOS, bins=lim)[0]


def _sturges(n):
    return int(math.floor(1.5 + math.log(n) / math.log(2)))


def _poligono(lim, f):
    """Marcas de clase y frecuencias, cerrado con una clase vacía a cada lado."""
    h = lim[1] - lim[0]
    marcas = np.concatenate([[lim[0] - h / 2], (lim[:-1] + lim[1:]) / 2, [lim[-1] + h / 2]])
    return marcas, np.concatenate([[0.0], f, [0.0]])


def _resultados(p):
    lim, n = _clases(p)
    f, m = n / _N, (lim[:-1] + lim[1:]) / 2
    return {"número de clases": float(len(n)),
            "frecuencia relativa mayor": float(f.max()),
            "densidad de frecuencia mayor n/c": float(n.max() / p["h"]),
            "clases vacías": float(np.sum(n == 0)),
            "frecuencia acumulada hasta la clase modal": float(np.cumsum(f)[int(np.argmax(n))]),
            "media con las marcas de clase": float(np.sum(m * n) / _N),
            "media de los 100 datos": float(_DATOS.mean())}


def _curvas(p):
    lim, n = _clases(p)
    f = n / _N
    r = _resultados(p)
    nota = (f"{len(n)} clases de {p['h']:g} pulgadas\n"
            f"Sturges: {_sturges(_N)};  $\\sqrt{{100}}$ = 10\n"
            f"media agrupada {r['media con las marcas de clase']:.2f}; de los datos {r['media de los 100 datos']:.2f}")
    if p["acum"] >= 0.5:
        F = np.cumsum(f)
        x = np.repeat(lim, 2)
        y = np.concatenate([[0.0], np.repeat(F, 2), [0.0]])
        ox = np.concatenate([[lim[0] - p["h"]], lim, [lim[-1] + p["h"]]])
        oy = np.concatenate([[0.0, 0.0], F, [1.0]])
        return {"lineas": {"frecuencia relativa acumulada": (x, y, config.GRIS),
                           "polígono acumulado": (ox, oy, config.ROJO)}, "anotacion": nota}
    # los lados de cada barra llegan hasta el eje, como en la figura de la obra
    bx = np.column_stack([lim[:-1], lim[:-1], lim[1:], lim[1:], lim[1:] * np.nan]).ravel()
    by = np.column_stack([0 * f, f, f, 0 * f, f * np.nan]).ravel()
    px, py = _poligono(lim, f)
    return {"lineas": {"histograma": (bx, by, config.AZUL2), "polígono de frecuencias": (px, py, config.ROJO)},
            "anotacion": nota}


def _ecuaciones_calibradas(p):
    lim, n = _clases(p)
    i = int(np.argmax(n))
    r = _resultados(p)
    return [f"f_i = \\frac{{n_i}}{{N}} = \\frac{{{n[i]}}}{{{_N}}} = {n[i] / _N:.2f} \\quad ({lim[i]:.2f} \\text{{ a }} {lim[i + 1]:.2f})",
            f"d_i = \\frac{{n_i}}{{c_i}} = \\frac{{{n[i]}}}{{{p['h']:g}}} = {n[i] / p['h']:.2f}",
            f"F_i = \\frac{{N_i}}{{N}} = \\frac{{{int(n[:i + 1].sum())}}}{{{_N}}} = {n[:i + 1].sum() / _N:.2f}",
            f"\\frac{{\\sum f\\,m}}{{\\sum f}} = {r['media con las marcas de clase']:.3f} \\quad \\text{{(datos: }} {r['media de los 100 datos']:.3f})"]


_P0 = {"h": 2.0, "inicio": 59.95, "acum": 0.0}


def _v_tabla():
    """La tabla 1.13 de OpenStax, fila a fila."""
    lim, n = _clases(_P0)
    ok = list(n) == [5, 3, 15, 40, 17, 12, 7, 1] and abs(lim[-1] - 75.95) < 1e-9
    F = np.cumsum(n) / _N
    return ok and np.allclose(F, [.05, .08, .23, .63, .80, .92, .99, 1.0]), \
        f"frecuencias {', '.join(map(str, n))} y acumuladas hasta 1; el 23% mide menos de 65,95 pulgadas (ejemplo 1.14)"


def _v_desigual():
    """La tabla de intervalos desiguales de Pérez López: la altura es la densidad n/c y el área, la frecuencia."""
    L, n = np.array([1, 3, 5, 10, 20, 50.0]), np.array([10, 20, 10, 30, 30.0])
    d = n / np.diff(L)
    datos = np.concatenate([np.linspace(a, b, int(k), endpoint=False) for a, b, k in zip(L[:-1], L[1:], n)])
    c = np.histogram(datos, bins=L)[0]
    return np.allclose(d, [5, 10, 2, 3, 1]) and np.array_equal(c, n) and list(np.cumsum(c)) == [10, 30, 40, 70, 100], \
        "amplitudes 2, 2, 5, 10, 30: densidades 5, 10, 2, 3, 1 y acumuladas 10, 30, 40, 70, 100"


def _v_area():
    """El área bajo el polígono es la del histograma, para cualquier ancho e inicio (integrando por trapecios)."""
    peor = 0.0
    for h in (0.5, 1.25, 2.0, 3.0, 4.75):
        for ini in (58.45, 59.2, 59.95):
            lim, n = _clases({"h": h, "inicio": ini})
            x, y = _poligono(lim, n / _N)
            peor = max(peor, abs(float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))) - h * n.sum() / _N))
    return peor < 1e-12, f"diferencia máxima de áreas en 15 agrupaciones: {peor:.1e}"


def _v_sturges():
    ok = _sturges(100) == 8 and len(_clases(_P0)[1]) == 8
    return ok and _sturges(64) == 7 and _sturges(1000) == 11, \
        f"con N = 100 Sturges da {_sturges(100)}, las ocho barras de OpenStax; con 1000, {_sturges(1000)}"


def _v_ojiva():
    """La ojiva en cada límite es la proporción de datos que no lo pasa, contada sobre los 100 datos."""
    lim, n = _clases(dict(_P0, h=1.5))
    F = np.cumsum(n) / _N
    directo = np.array([np.mean(_DATOS <= L) for L in lim[1:]])
    return np.allclose(F, directo), f"ojiva con h = 1,5: {np.abs(F - directo).max():.1e} frente al conteo directo"


def _v_perdida():
    """La media agrupada se separa de la verdadera a lo más medio ancho de clase."""
    peor = max(abs(_resultados(dict(_P0, h=h))["media con las marcas de clase"] - _DATOS.mean()) / (h / 2)
               for h in np.arange(0.5, 5.01, 0.25))
    return peor <= 1 and peor > 0, f"|media agrupada − media| ≤ h/2 en todos los anchos (razón máxima {peor:.2f})"


MODELO = Modelo(
    id="e14", nivel=1, nombre="Histograma, polígono de frecuencias y ojiva",
    xlabel="Estatura (pulgadas)", ylabel="Frecuencia relativa",
    parametros=[
        Parametro("h", _P0["h"], 0.5, 5.0, 0.25, "Ancho de clase", grupo="agrupación", unidad="pulgadas",
                  definicion="amplitud c de cada intervalo; con el inicio decide el número de clases"),
        Parametro("inicio", _P0["inicio"], 58.45, 59.95, 0.25, "Inicio de la primera clase", grupo="agrupación", unidad="pulgadas",
                  definicion="límite inferior de la primera clase, un poco menor que el dato más pequeño (60)"),
        Parametro("acum", _P0["acum"], 0, 1, 1, "Frecuencias acumuladas (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0 se dibuja el histograma con su polígono; con 1, la frecuencia acumulada y su polígono (ojiva)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con los mismos cien datos, ¿cuánto del dibujo de una distribución depende de cómo se agrupan?",
        contexto="Los datos sueltos no dejan ver su forma: se reparten en clases, se cuenta cuántos caen en cada una y se levanta un rectángulo por clase. "
                 "El número de clases y su ancho los elige quien analiza, y esa elección cambia lo que se ve.",
        autores="La regla de Sturges para el número de clases; la de la raíz cuadrada es la otra de uso común.",
        supuestos=["Clases de la misma amplitud, que no se superponen y cubren todos los datos.",
                   "Los límites llevan un decimal más que los datos, de modo que ningún dato cae en un límite.",
                   "La marca de clase (el punto medio) representa a todos los datos de la clase."],
        variables=[("n_i, f_i", "frecuencia absoluta y relativa de la clase i — endógenas"), ("N_i, F_i", "acumuladas — endógenas"),
                   ("L_{i−1}, L_i, c_i, x_i", "límites, amplitud y marca de la clase"), ("h, inicio", "ancho de clase y primer límite — los elige quien agrupa")],
        ecuaciones=[
            Ecuacion("f_i = \\frac{n_i}{N}", "frecuencia relativa", "la proporción de los datos que cae en la clase",
                     Fuente(608, "36", 45, "el número de veces que aparece el", "frecuencia relativa"), "s. n.", relacion="literal"),
            Ecuacion("F_i = \\frac{N_i}{N}, \\qquad F_i = f_1 + \\cdots + f_i", "frecuencia relativa acumulada",
                     "la proporción que no pasa del límite superior de la clase i: es lo que sube la ojiva",
                     Fuente(608, "36", 45, "Es la frecuencia absoluta acumulada", "frecuencia acumulada"), "s. n.", relacion="algebra",
                     pasos="N_i es la suma de las frecuencias absolutas anteriores o iguales a la i; al dividir entre N, cada sumando es una f"),
            Ecuacion("d_i = \\frac{n_i}{c_i}", "densidad de frecuencia",
                     "la altura que hace al área proporcional a la frecuencia cuando las clases son desiguales",
                     Fuente(608, "43", 52, "la densidad de frecuencia", "densidad de frecuencia"), "s. n.", relacion="literal"),
            Ecuacion("x_i = \\frac{L_{i-1} + L_i}{2}", "marca de clase", "el punto medio, que representa a todos los datos del intervalo",
                     Fuente(608, "37", 46, "el punto medio del mismo, que", "marca de clase"), "s. n.", relacion="literal"),
            Ecuacion("K = E\\left[\\frac{3}{2} + \\frac{\\log N}{\\log 2}\\right]", "regla de Sturges",
                     "una sugerencia del número de clases: crece con el logaritmo de los datos",
                     Fuente(608, "38", 47, "fórmula de Sturges", "número de clases"), "s. n.", relacion="literal",
                     notacion="E[·] es la parte entera"),
            Ecuacion("\\bar x \\approx \\frac{\\sum f\\,m}{\\sum f}", "media de los datos agrupados",
                     "con solo la tabla se usa el punto medio de cada clase: se pierde algo de información",
                     Fuente(11084, "102", 114, "you cannot compute an exact mean for the data set", "media agrupada"), "s. n.", relacion="literal",
                     notacion="m es la marca de clase x_i y f, aquí, la frecuencia absoluta n_i")],
        derivacion=["\\text{área del rectángulo } i: \\quad c_i\\,d_i = c_i\\,\\frac{n_i}{c_i} = n_i",
                    "c_i = h \\;\\; \\text{para todo } i \\quad \\Rightarrow \\quad \\text{la altura es proporcional a } n_i",
                    "\\text{área del polígono} = \\sum_{i=0}^{k} h\\,\\frac{f_i + f_{i+1}}{2}, \\qquad f_0 = f_{k+1} = 0",
                    "\\sum_{i=0}^{k} h\\,\\frac{f_i + f_{i+1}}{2} = h\\,\\sum_{i=1}^{k} f_i = h \\quad \\text{(el área del histograma)}"],
        intuicion="Con pocas clases el histograma es un bloque que esconde la forma; con muchas, un peine de picos y huecos. El polígono une los puntos medios y encierra "
                  "la misma área; la ojiva no depende de la altura de las barras sino de cuántos datos quedan atrás.",
        equilibrio="No hay una agrupación correcta: las reglas (Sturges, raíz de N) dan un punto de partida y se prueba alrededor.",
        limitaciones=["El mismo conjunto de datos admite histogramas distintos e igualmente válidos.", "Mover el inicio de la primera clase también cambia el dibujo.",
                      "Con clases desiguales la altura ha de ser la densidad, no la frecuencia."],
        evolucion="Los resúmenes numéricos de los mismos datos son los de e17 (media), e18 (mediana) y e27 (varianza); la ojiva es la versión agrupada de la función de "
                  "distribución empírica (e121).",
        fuentes=[Fuente(608, "43", 52, "gráfico que se forma al unir los puntos medios de cada", "el polígono une las marcas de clase"),
                 Fuente(608, "44", 53, "el área que queda por", "el polígono encierra la misma área"),
                 Fuente(11084, "76", 88, "take the square root of the number of data values", "la regla de la raíz cuadrada"),
                 Fuente(896, "40", 74, "el número y ancho de clases apropiados se determinan por prueba y error", "no hay una agrupación única")],
        graficos=[FuenteGrafica("reproduce", Fuente(11084, "77", 89, "Figure 2.5", "el histograma de las estaturas"),
                                "Figure 2.5", "estatura en el horizontal y frecuencia relativa en el vertical",
                                "el histograma de los mismos 100 datos con ocho clases de 2 pulgadas desde 59,95"),
                  FuenteGrafica("reproduce", Fuente(608, "44", 53, "muestra el polígono de frecuencias simple relativo", "el polígono sobre el histograma"),
                                "Figura 2-11", "la variable en el horizontal y la altura de la barra en el vertical",
                                "el polígono que une las marcas de clase, cerrado con una clase vacía a cada lado, sobre el histograma"),
                  FuenteGrafica("reproduce", Fuente(608, "45", 54, "Figura 2-12", "el polígono acumulado"),
                                "Figura 2-12", "la variable en el horizontal y la frecuencia acumulada en el vertical",
                                "con frecuencias acumuladas: los rectángulos acumulados y el polígono por los límites superiores")],
    ),
    escenarios=[
        Escenario("pocas_clases", "clases de 5 pulgadas", {"h": 5.0},
                  "Tres barras: se ve dónde está el grueso (57 de cada 100) y se pierde la forma; la media agrupada apenas cambia, 67,30 frente a 67,26, porque los errores de las clases se compensan.",
                  cadena=["↑ ancho de clase", "↓ número de clases", "cada barra mezcla valores distintos", "las pautas de los datos quedan ocultas"],
                  fuente=Fuente(715, "25", 49, "mos excesivamente pocas clases, las pautas y algunas características de los datos", "pocas clases")),
        Escenario("muchas_clases", "clases de media pulgada", {"h": 0.5},
                  "Aparecen clases vacías y picos: el dibujo sigue a cada dato en vez de mostrar la forma.",
                  cadena=["↓ ancho de clase", "↑ número de clases", "clases vacías o con uno o dos datos", "el histograma se vuelve un peine"],
                  fuente=Fuente(715, "25", 49, "descubriremos que algunos intervalos", "demasiadas clases")),
        Escenario("ojiva", "la distribución acumulada", {"acum": 1.0},
                  "La altura en cada límite es la proporción de datos que no lo pasa: 0,23 en 65,95 y 0,63 en 67,95 pulgadas.",
                  cadena=["frecuencia relativa de cada clase", "se suman las anteriores", "el polígono une los límites superiores", "termina en 1"],
                  fuente=Fuente(11084, "28", 40, "Cumulative relative frequency is the accumulation of the previous relative frequencies", "frecuencia acumulada")),
    ],
    verificaciones=[
        Verificacion("la tabla 1.13 de OpenStax", _v_tabla),
        Verificacion("las densidades de Pérez López con clases desiguales", _v_desigual),
        Verificacion("el polígono encierra la misma área que el histograma", _v_area),
        Verificacion("regla de Sturges", _v_sturges),
        Verificacion("la ojiva es la proporción que no pasa del límite", _v_ojiva),
        Verificacion("lo que se pierde al agrupar no pasa de medio ancho", _v_perdida),
    ],
)
