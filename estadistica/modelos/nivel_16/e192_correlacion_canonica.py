"""simuladores/estadistica/modelos/nivel_16/e192_correlacion_canonica.py — correlación canónica (sección XVI).

Dos bloques de variables centradas Y (N × K) y X (N × p) (Hastie, Tibshirani y Friedman, sección 3.7 y ejercicio 3.20):
  max Corr²(Yu, Xv)      equivalente a   max uᵀ(YᵀX)v  con  uᵀ(YᵀY)u = 1,  vᵀ(XᵀX)v = 1
  (YᵀY)^{−1/2} (YᵀX) (XᵀX)^{−1/2} = U* D* V*ᵀ      u = (YᵀY)^{−1/2} u*,  v = (XᵀX)^{−1/2} v*,  correlaciones en la diagonal de D*
Los datos son los 50 estados de e183, tipificados y partidos en dos bloques de dos variables.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_16 import _usarrests as U
import config

_BLOQUES = {1: ([0, 3], [1, 2]), 2: ([0, 1], [2, 3]), 3: ([0, 2], [1, 3])}
_Z = (U.X - U.X.mean(0)) / U.X.std(0, ddof=1)


def raiz_inversa(S):
    w, V = np.linalg.eigh(S)
    return V @ np.diag(w ** -0.5) @ V.T


def canonica(Y, X):
    """(correlaciones, vectores u por columnas, vectores v por columnas) por (3.87)."""
    a, b = raiz_inversa(Y.T @ Y), raiz_inversa(X.T @ X)
    P, d, Qt = np.linalg.svd(a @ (Y.T @ X) @ b, full_matrices=False)
    return d, a @ P, b @ Qt.T


@lru_cache(maxsize=4)
def _bloque(k):
    iy, ix = _BLOQUES[k]
    Y, X = _Z[:, iy], _Z[:, ix]
    return (Y, X, *canonica(Y, X))


def _dir(grados):
    t = math.radians(grados)
    return np.array([math.cos(t), math.sin(t)])


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))


def r2(y, X):
    """R² de regresar y sobre X (todo centrado)."""
    b = np.linalg.solve(X.T @ X, X.T @ y)
    return float((X @ b) @ (X @ b) / (y @ y))


def _angulo(w):
    return math.degrees(math.atan(w[1] / w[0])) if abs(w[0]) > 1e-12 else 90.0


def _leer(p):
    return _bloque(int(round(p["bloque"]))), _dir(p["u"]), _dir(p["v"])


def _resultados(p):
    (Y, X, d, A, B), u, v = _leer(p)
    c = corr(Y @ u, X @ v)
    return {"correlación de las dos combinaciones": c, "su cuadrado": c * c, "primera correlación canónica": float(d[0]), "segunda correlación canónica": float(d[1]),
            "mejor cuadrado con esta u": r2(Y @ u, X), "ángulo óptimo de u": _angulo(A[:, 0]), "ángulo óptimo de v": _angulo(B[:, 0])}


def _curvas(p):
    (Y, X, d, A, B), u, v = _leer(p)
    r = _resultados(p)
    pie = (f"correlación: {r['correlación de las dos combinaciones']:.3f}\n"
           f"canónicas: {d[0]:.3f} y {d[1]:.3f}\n"
           f"máximo en u = {r['ángulo óptimo de u']:.0f}°, v = {r['ángulo óptimo de v']:.0f}°")
    if p["vista"] >= 0.5:
        g = np.linspace(-90, 90, 181)
        fija = np.array([corr(Y @ u, X @ _dir(t)) ** 2 for t in g])
        mejor = np.array([r2(X @ _dir(t), Y) for t in g])
        return {"lineas": {"con la $u$ elegida": (g, fija, config.AZUL2), "con la mejor $u$ para cada $v$": (g, mejor, config.ROJO)},
                "puntos": [(p["v"], r["su cuadrado"], "elegido"), (r["ángulo óptimo de v"], float(d[0] ** 2), "máximo")], "anotacion": pie}
    a, b = X @ v, Y @ u
    a, b = a / a.std(ddof=1), b / b.std(ddof=1)
    g = np.array([-3.0, 3.0])
    c = r["correlación de las dos combinaciones"]
    return {"lineas": {"pendiente = correlación": (g, c * g, config.ROJO)},
            "puntos": [(float(s), float(t), "") for s, t in zip(a, b)], "anotacion": pie}


def _ecuaciones_calibradas(p):
    (Y, X, d, A, B), u, v = _leer(p)
    r = _resultados(p)
    iy, ix = _BLOQUES[int(round(p["bloque"]))]
    n = lambda i: "\\text{" + U.VARIABLES[i] + "}"
    return [f"Yu = {u[0]:.3f}\\,{n(iy[0])} {u[1]:+.3f}\\,{n(iy[1])}", f"Xv = {v[0]:.3f}\\,{n(ix[0])} {v[1]:+.3f}\\,{n(ix[1])}",
            f"Corr(Yu,\\, Xv) = {r['correlación de las dos combinaciones']:.4f}", f"D^* = diag({d[0]:.4f},\\; {d[1]:.4f})"]


_P0 = {"bloque": 1.0, "u": 0.0, "v": 0.0, "vista": 0.0}


def _v_malla():
    """Sin SVD: entre todos los pares de direcciones (cada medio grado) ninguno supera la primera correlación canónica, y se alcanza."""
    peor, alcance = -1.0, 0.0
    t = np.radians(np.arange(-90, 90, 0.5))
    W = np.vstack([np.cos(t), np.sin(t)])
    for k in _BLOQUES:
        Y, X, d, _A, _B = _bloque(k)
        a, b = Y @ W, X @ W
        C = (a.T @ b) / np.sqrt(np.outer((a * a).sum(0), (b * b).sum(0)))
        peor = max(peor, float(np.abs(C).max()) - d[0])
        alcance = max(alcance, d[0] - float(np.abs(C).max()))
    return peor <= 1e-12 and alcance < 1e-4, f"129 600 pares de direcciones en cada bloque: el mayor |Corr| queda {alcance:.0e} por debajo de la canónica"


def _v_incorreladas():
    """Las combinaciones de distinta pareja no se correlacionan y las de la misma tienen la correlación de D*."""
    peor = 0.0
    for k in _BLOQUES:
        Y, X, d, A, B = _bloque(k)
        a, b = Y @ A, X @ B
        peor = max(peor, float(np.abs(a.T @ a - np.eye(2)).max()), float(np.abs(b.T @ b - np.eye(2)).max()), float(np.abs(a.T @ b - np.diag(d)).max()))
    return peor < 1e-12, f"(Yu)ᵀ(Yu) = I, (Xv)ᵀ(Xv) = I y (Yu)ᵀ(Xv) = D* en los tres bloques (error máximo {peor:.0e})"


def _v_r2():
    """Con una sola respuesta, la correlación canónica al cuadrado es el R² de la regresión; y alternar dos regresiones llega al máximo."""
    peor = 0.0
    for j in range(4):
        X = np.delete(_Z, j, axis=1)
        d, _a, _b = canonica(_Z[:, [j]], X)
        peor = max(peor, abs(d[0] ** 2 - r2(_Z[:, j], X)))
    Y, X, d, _A, _B = _bloque(1)
    u = np.array([1.0, 0.0])
    for _ in range(400):
        v = np.linalg.solve(X.T @ X, X.T @ (Y @ u))
        u = np.linalg.solve(Y.T @ Y, Y.T @ (X @ v))
        u /= np.linalg.norm(u)
    return peor < 1e-12 and abs(abs(corr(Y @ u, X @ v)) - d[0]) < 1e-12, f"cuatro regresiones: ρ² = R² (error {peor:.0e}); alternando regresiones se llega a {abs(corr(Y @ u, X @ v)):.4f}"


def _v_invariante():
    """Las correlaciones canónicas no cambian al cambiar las unidades ni al mezclar las variables dentro de su bloque."""
    g = np.random.default_rng(192)
    peor = 0.0
    for k in _BLOQUES:
        Y, X, d, _A, _B = _bloque(k)
        for _ in range(20):
            e, _a, _b = canonica(Y @ g.standard_normal((2, 2)), X @ g.standard_normal((2, 2)))
            peor = max(peor, float(np.abs(e - d).max()))
    return peor < 1e-9, f"60 cambios lineales de variables: las correlaciones son las mismas (error máximo {peor:.0e})"


def _v_regresion():
    """Cada R² de predecir una variable del bloque Y con X queda por debajo del cuadrado de la primera y, en media sobre la pareja canónica, es D*²."""
    ok, texto = True, []
    for k in _BLOQUES:
        Y, X, d, A, _B = _bloque(k)
        q = [r2(Y[:, j], X) for j in (0, 1)]
        ok = ok and max(q) <= d[0] ** 2 + 1e-12 and min(q) >= d[1] ** 2 - 1e-12
        ok = ok and all(abs(r2(Y @ A[:, m], X) - d[m] ** 2) < 1e-12 for m in (0, 1))
        texto.append(f"{q[0]:.3f} y {q[1]:.3f} entre {d[1] ** 2:.3f} y {d[0] ** 2:.3f}")
    return ok, "R² de cada variable: " + "; ".join(texto)


MODELO = Modelo(
    id="e192", nivel=16, nombre="Correlación canónica",
    xlabel="Combinación $Xv$ (o ángulo de $v$, en grados)", ylabel="Combinación $Yu$ (o $Corr^2$)",
    parametros=[
        Parametro("bloque", _P0["bloque"], 1, 3, 1, "Reparto de las variables", grupo="datos", unidad="",
                  definicion="1: asesinato y violación frente a asalto y población urbana; 2: asesinato y asalto frente a urbana y violación; 3: asesinato y urbana frente a asalto y violación"),
        Parametro("u", _P0["u"], -90, 90, 1, "Dirección u en el bloque Y", grupo="direcciones", unidad="grados", definicion="ángulo de los pesos de las dos variables de Y: con 0 solo cuenta la primera"),
        Parametro("v", _P0["v"], -90, 90, 1, "Dirección v en el bloque X", grupo="direcciones", unidad="grados", definicion="ángulo de los pesos de las dos variables de X: con 0 solo cuenta la primera"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 nube, 1 Corr² y ángulo)", grupo="gráfico", unidad="", definicion="con 0, las dos combinaciones de cada estado; con 1, Corr² según el ángulo de v"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos grupos de variables medidas en los mismos individuos: ¿qué combinación de un grupo va más de la mano con qué combinación del otro?",
        contexto="La correlación simple mira una variable de cada lado y la regresión múltiple, una frente a varias. La correlación canónica deja varias a los dos lados y busca la "
                 "pareja de combinaciones más correlacionada, después la siguiente, y así.",
        autores="Exposición de Hastie, Tibshirani y Friedman (2008), sección 3.7 y ejercicio 3.20; los datos son los de James, Witten, Hastie y Tibshirani (2023), sección 12.2.",
        supuestos=["Las variables están centradas (aquí, tipificadas).", "Dentro de cada bloque ninguna variable es combinación de las otras.", "Se mide relación lineal."],
        variables=[("Y, X", "bloques de variables — datos"), ("u, v", "pesos de cada combinación — exógenos, o los óptimos"), ("D*", "correlaciones canónicas — endógenas")],
        ecuaciones=[
            Ecuacion("\\max_{u,\\,v}\\; Corr^2(Yu,\\, Xv)", "lo que se maximiza", "la correlación entre una combinación de las respuestas y otra de las predictoras",
                     Fuente(9796, "84", 103, "are successively maximized", "objetivo"), "(3.67)", relacion="literal"),
            Ecuacion("\\max\\; u^{T}\\,(Y^{T}X)\\,v \\quad \\text{con} \\quad u^{T}\\,(Y^{T}Y)\\,u = 1, \\quad v^{T}\\,(X^{T}X)\\,v = 1", "el mismo problema con las varianzas fijadas",
                     "como la correlación no depende de la escala, se fija en uno la de las dos combinaciones",
                     Fuente(9796, "96", 115, "Show that the", "problema equivalente"), "(3.86)", relacion="literal"),
            Ecuacion("(Y^{T}Y)^{-1/2}\\,(Y^{T}X)\\,(X^{T}X)^{-1/2} = U^*\\,D^*\\,V^{*T}", "solución por valores singulares", "la diagonal de D* son las correlaciones canónicas",
                     Fuente(9796, "96", 115, "are the leading left", "solución"), "(3.87)", relacion="literal"),
            Ecuacion("u_m = (Y^{T}Y)^{-1/2}\\,u^*_m, \\qquad v_m = (X^{T}X)^{-1/2}\\,v^*_m, \\qquad m = 1, \\dots, \\min(K, p)", "pesos de cada pareja", "hay tantas parejas como variables tiene el bloque menor",
                     Fuente(9796, "96", 115, "Show that the entire sequence", "pesos"), "s. n.", relacion="literal"),
            Ecuacion("\\max_{v}\\; Corr^2(Yu,\\, Xv) = R^2 \\; \\text{ de regresar } Yu \\text{ sobre } X", "con u dada", "la mejor v es la de la regresión: cada pareja canónica son dos regresiones que se contestan",
                     Fuente(9796, "84", 103, "best predicted by the", "predicción"), "(3.67)", relacion="algebra",
                     pasos="Corr² de (3.67) es (uᵀYᵀXv)² / [(uᵀYᵀYu)(vᵀXᵀXv)]; con u fija, por la desigualdad de Cauchy-Schwarz es máxima en v = (XᵀX)⁻¹Xᵀ(Yu), los "
                           "coeficientes de mínimos cuadrados de Yu sobre X, y vale uᵀYᵀX(XᵀX)⁻¹XᵀYu / (uᵀYᵀYu): la suma de cuadrados explicada entre la total, que es el R²")],
        derivacion=["u = (Y^{T}Y)^{-1/2}\\,u^*, \\qquad v = (X^{T}X)^{-1/2}\\,v^* \\quad \\Rightarrow \\quad |u^*| = |v^*| = 1",
                    "u^{T}\\,(Y^{T}X)\\,v = u^{*T}\\,\\left[(Y^{T}Y)^{-1/2}\\,(Y^{T}X)\\,(X^{T}X)^{-1/2}\\right]\\,v^*",
                    "= u^{*T}\\,U^*\\,D^*\\,V^{*T}\\,v^* \\leq d_1",
                    "\\text{con igualdad en } u^* = u^*_1, \\; v^* = v^*_1 \\quad \\Rightarrow \\quad Corr(Yu_1,\\, Xv_1) = d_1"],
        intuicion="Girar u o v cambia la mezcla de variables que se compara. La pareja canónica es la mezcla en la que las dos nubes se alinean más; en el reparto de la base, casi "
                  "toda la parte de X la pone el asalto.",
        equilibrio="Con una sola variable en un bloque, la correlación canónica al cuadrado es el R² de la regresión múltiple. Cambiar de unidades no la cambia.",
        limitaciones=["Elegir las direcciones con los mismos datos infla la correlación: con muchas variables y pocos datos se encuentra relación donde no la hay.",
                      "Los pesos se interpretan mal si las variables de un bloque están muy correlacionadas.", "Solo ve relación lineal.",
                      "La obra da la teoría sin un ejemplo con cifras: aquí se aplica a los datos de e183, y repartirlos en dos bloques es una elección ilustrativa."],
        evolucion="Las componentes principales (e183) miran un solo bloque. Con un bloque que marca la clase de cada individuo se llega al análisis discriminante (e189).",
        fuentes=[Fuente(9796, "84", 103, "Combining responses is at the heart of canonical correlation analysis", "la idea"),
                 Fuente(9796, "84", 103, "directions can", "cuántas parejas"),
                 Fuente(9795, "499", 510, "We illustrate the use of PCA on the USArrests data set", "los datos")],
        graficos=[FuenteGrafica("deriva", Fuente(9796, "84", 103, "are successively maximized", "la nube de las combinaciones"),
                                "(3.67)", "combinación Xv en el horizontal y combinación Yu en el vertical",
                                "un punto por estado con sus dos combinaciones, a desviación uno, y la recta cuya pendiente es su correlación", busqueda=[9796, 9795, 282, 3490]),
                  FuenteGrafica("deriva", Fuente(9796, "84", 103, "are successively maximized", "Corr² según la dirección"),
                                "(3.67)", "ángulo de v en el horizontal y Corr² en el vertical",
                                "Corr²(Yu, Xv) con la u elegida y con la mejor u para cada v; el máximo de la segunda es la correlación canónica al cuadrado", busqueda=[9796, 9795, 282, 3490])],
    ),
    escenarios=[
        Escenario("primera_pareja", "la primera pareja canónica", {"u": 25.0, "v": -1.0},
                  "Asesinato con algo de violación frente a casi solo asalto: la correlación sube de 0,802 a 0,843, la mayor que se puede lograr con estos bloques.",
                  cadena=["se giran u y v", "las dos nubes se alinean", "↑ correlación hasta la canónica", "ninguna otra pareja la supera"],
                  fuente=Fuente(9796, "84", 103, "The leading canonical response variates are those linear com", "la primera pareja")),
        Escenario("segunda_pareja", "la segunda pareja canónica", {"u": -51.0, "v": -77.0},
                  "Es incorrelada con la primera y solo llega a 0,42: lo que queda del bloque Y se predice mal con el bloque X.",
                  cadena=["incorrelada con la primera", "se maximiza lo que queda", "correlación menor", "candidata a descartarse"],
                  fuente=Fuente(9796, "84", 103, "trailing canonical variates can be poorly predicted", "la segunda pareja")),
        Escenario("segun_el_angulo", "Corr² según la dirección de v", {"vista": 1.0, "u": 25.0, "v": 40.0},
                  "Con la u de la primera pareja, las dos curvas se tocan en el máximo: allí u es la mejor respuesta a v y v la mejor respuesta a u.",
                  cadena=["se fija u", "Corr² cambia con v", "la mejor u para cada v da la envolvente", "se tocan en el máximo"],
                  fuente=Fuente(9796, "84", 103, "are successively maximized", "maximización")),
    ],
    verificaciones=[
        Verificacion("ninguna pareja de direcciones la supera", _v_malla),
        Verificacion("parejas incorreladas entre sí", _v_incorreladas),
        Verificacion("con una respuesta es el R²", _v_r2),
        Verificacion("no depende de las unidades", _v_invariante),
        Verificacion("acota el R² de cada variable", _v_regresion),
    ],
)
