"""simuladores/estadistica/modelos/nivel_16/e183_componentes_principales.py — componentes principales (sección XVI).

Los 50 estados de USArrests, con cuatro variables (James, Witten, Hastie y Tibshirani, sección 12.2):
  z_im = φ_1m x_i1 + … + φ_pm x_ip, con Σ φ_jm² = 1 y la mayor varianza posible       S b = λ b
  proporción de varianza explicada de la componente m = λ_m / Σ λ       x_ij ≈ Σ_{m ≤ M} z_im φ_jm
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_16 import _usarrests as U
import config


@lru_cache(maxsize=2)
def _acp(tipificar):
    """(Z centrados o tipificados, cargas por columnas, varianzas de las componentes, puntuaciones)."""
    Z = U.X - U.X.mean(0)
    if tipificar:
        Z = Z / U.X.std(0, ddof=1)
    lam, V = np.linalg.eigh(Z.T @ Z / (len(Z) - 1))
    lam, V = lam[::-1], V[:, ::-1]
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(4)])       # la carga mayor de cada componente, positiva
    return Z, V, lam, Z @ V


def _leer(p):
    return _acp(p["tipificar"] >= 0.5), int(round(p["vertical"])) - 1, int(round(p["M"])), int(round(p["estado"])) - 1


def _resultados(p):
    (Z, V, lam, P), v, M, i = _leer(p)
    pve = lam / lam.sum()
    resto = Z - P[:, :M] @ V[:, :M].T
    return {"varianza explicada por la primera": float(pve[0]), "varianza explicada por la del eje vertical": float(pve[v]),
            "varianza explicada por las M primeras": float(pve[:M].sum()),
            "error de aproximar con M componentes": float((resto ** 2).sum() / (Z ** 2).sum()),
            "carga de asalto en la primera": float(V[1, 0]), "carga de población urbana en la primera": float(V[2, 0]),
            "puntuación del estado en la primera": float(P[i, 0]), "puntuación del estado en la vertical": float(P[i, v])}


def _curvas(p):
    (Z, V, lam, P), v, M, i = _leer(p)
    r = _resultados(p)
    if p["vista"] >= 0.5:
        m = np.arange(1, 5).astype(float)
        pve = lam / lam.sum()
        return {"lineas": {"de cada componente": (m, pve, config.AZUL2), "acumulada": (m, np.cumsum(pve), config.ROJO)},
                "puntos": [(float(a), float(b), "") for a, b in zip(m, pve)] + [(float(M), float(pve[:M].sum()), f"{100 * pve[:M].sum():.1f}%")],
                "anotacion": f"con M = {M}: se explica el {100 * r['varianza explicada por las M primeras']:.1f}%\nse pierde el {100 * r['error de aproximar con M componentes']:.1f}%"}
    k = 3.0 if p["tipificar"] >= 0.5 else 150.0                    # largo con que se dibuja una carga de 1
    col = (config.ROJO, config.VERDE, config.DORADO, config.AZUL)
    lineas = {f"carga de {n}": (np.array([0, k * V[j, 0]]), np.array([0, k * V[j, v]]), c) for j, (n, c) in enumerate(zip(U.VARIABLES, col))}
    return {"lineas": lineas, "puntos": [(float(a), float(b), "") for a, b in zip(P[:, 0], P[:, v])] + [(float(P[i, 0]), float(P[i, v]), U.ESTADOS[i])],
            "anotacion": f"horizontal: {100 * r['varianza explicada por la primera']:.1f}% de la varianza\nvertical: {100 * r['varianza explicada por la del eje vertical']:.1f}%"}


def _ecuaciones_calibradas(p):
    (Z, V, lam, P), v, M, i = _leer(p)
    r = _resultados(p)
    f = " ".join(f"{V[j, 0]:+.3f}\\,x_{j + 1}" for j in range(4))
    g = " ".join(f"{V[j, v]:+.3f}\\,x_{j + 1}" for j in range(4))
    return [f"z_1 = {f}", f"z_{v + 1} = {g}",
            f"\\lambda = ({lam[0]:.4g},\\; {lam[1]:.4g},\\; {lam[2]:.4g},\\; {lam[3]:.4g})",
            f"\\frac{{\\lambda_1 + \\dots + \\lambda_{{{M}}}}}{{\\lambda_1 + \\dots + \\lambda_4}} = {r['varianza explicada por las M primeras']:.4f}"]


_P0 = {"tipificar": 1.0, "vertical": 2.0, "M": 2.0, "estado": 5.0, "vista": 0.0}


def _v_datos():
    """La transcripción: medias, desviaciones y varianzas que imprime la obra (pp. 505, 531)."""
    ok = np.allclose(U.X.mean(0).round(2), [7.79, 170.76, 65.54, 21.23]) and np.allclose(U.X.var(0, ddof=1).round(2), [18.97, 6945.17, 209.52, 87.73], atol=0.011)
    return bool(ok and len(U.ESTADOS) == 50), f"medias {', '.join(f'{v:.2f}' for v in U.X.mean(0))} y varianzas {', '.join(f'{v:.2f}' for v in U.X.var(0, ddof=1))}"


def _v_cargas():
    """Las cargas de la tabla 12.1 (siete cifras), las desviaciones y la proporción de varianza publicadas."""
    _Z, V, lam, _P = _acp(True)
    t = np.array([[0.5358995, -0.4181809], [0.5831836, -0.1879856], [0.2781909, 0.8728062], [0.5434321, 0.1673186]])
    e = float(np.abs(V[:, :2] - t).max())
    s = np.abs(np.sqrt(lam) - [1.5749, 0.9949, 0.59713, 0.41645]).max()
    v = np.abs(lam / lam.sum() - [0.6201, 0.2474, 0.0891, 0.0434]).max()
    return e < 1e-7 and s < 6e-5 and v < 6e-5, f"cargas iguales a la tabla 12.1 (error máximo {e:.0e}); desviaciones {', '.join(f'{x:.4f}' for x in np.sqrt(lam))}"


def _v_maxima_varianza():
    """Sin valores propios: entre 200 000 direcciones al azar ninguna da más varianza, y subir por el gradiente llega a la primera."""
    Z, V, lam, _P = _acp(True)
    S = Z.T @ Z / 49
    g = np.random.default_rng(183)
    b = g.standard_normal((200000, 4))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    q = np.einsum("ij,jk,ik->i", b, S, b)
    w = np.ones(4) / 2
    for _ in range(500):
        w = S @ w
        w /= np.linalg.norm(w)
    return float(q.max()) <= lam[0] + 1e-12 and q.max() > 0.98 * lam[0] and np.allclose(w, V[:, 0], atol=1e-9), \
        f"la mayor varianza al azar es {q.max():.4f}; la de la primera componente, {lam[0]:.4f}; la iteración llega a sus cargas"


def _v_descomposicion():
    """(12.11): varianza total = varianza de M componentes + error de la aproximación, con M de 1 a 4, tipificadas y no."""
    peor = 0.0
    for tip in (True, False):
        Z, V, lam, P = _acp(tip)
        for M in range(1, 5):
            t, a = (Z ** 2).sum(), (P[:, :M] ** 2).sum()
            e = ((Z - P[:, :M] @ V[:, :M].T) ** 2).sum()
            peor = max(peor, abs(t - a - e) / t)
        peor = max(peor, float(np.abs(np.corrcoef(P.T) - np.eye(4)).max()))
    return peor < 1e-11, f"la descomposición cuadra y las puntuaciones no se correlacionan (error relativo máximo {peor:.0e})"


def _v_mejor_aproximacion():
    """Ninguna otra pareja de direcciones ortonormales aproxima mejor los datos que las dos primeras componentes."""
    Z, V, _l, _P = _acp(True)
    mejor = ((Z - Z @ V[:, :2] @ V[:, :2].T) ** 2).sum()
    g, menor = np.random.default_rng(12), np.inf
    for _ in range(3000):
        Q, _r = np.linalg.qr(g.standard_normal((4, 2)))
        menor = min(menor, ((Z - Z @ Q @ Q.T) ** 2).sum())
    return menor > mejor, f"suma de cuadrados perdida: {mejor:.2f} con las componentes; la menor de 3000 planos al azar, {menor:.2f}"


def _v_sin_tipificar():
    """Sin tipificar, la primera carga casi entera en asalto y la segunda en población urbana (p. 505)."""
    _Z, V, lam, _P = _acp(False)
    return V[1, 0] > 0.99 and V[2, 1] > 0.97 and lam[0] / lam.sum() > 0.96, f"carga de asalto {V[1, 0]:.3f}, de población urbana en la segunda {V[2, 1]:.3f}; la primera explica el {100 * lam[0] / lam.sum():.1f}%"


MODELO = Modelo(
    id="e183", nivel=16, nombre="Componentes principales",
    xlabel="Primera componente (o número de componente)", ylabel="Componente elegida (o proporción)",
    parametros=[
        Parametro("tipificar", _P0["tipificar"], 0, 1, 1, "Tipificar (0 = no, 1 = sí)", grupo="datos", unidad="", definicion="con 1, cada variable se divide por su desviación estándar antes de empezar"),
        Parametro("vertical", _P0["vertical"], 2, 4, 1, "Componente del eje vertical", grupo="gráfico", unidad="", definicion="componente que se enfrenta a la primera"),
        Parametro("M", _P0["M"], 1, 4, 1, "Componentes que se guardan M", grupo="aproximación", unidad="componentes", definicion="con cuántas componentes se aproximan los datos"),
        Parametro("estado", _P0["estado"], 1, 50, 1, "Estado señalado", grupo="gráfico", unidad="", definicion="posición alfabética del estado que se señala (5 = California)"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 biplot, 1 varianza)", grupo="gráfico", unidad="", definicion="con 0, las puntuaciones y las cargas; con 1, la proporción de varianza explicada"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cincuenta estados con cuatro variables cada uno: ¿se pueden dibujar en un plano sin perder casi nada, y qué significa cada eje?",
        contexto="Con muchas variables correlacionadas no caben todos los diagramas de dispersión. Las componentes principales buscan las pocas combinaciones lineales que guardan la "
                 "mayor parte de la variación.",
        autores="Exposición de James, Witten, Hastie y Tibshirani (2023), sección 12.2; la maximización es la de Deisenroth, Faisal y Ong (2020), sección 10.2.",
        supuestos=["Las variables están centradas.", "Interesa la variación lineal: la información se mide por la varianza.", "Las cargas de cada componente tienen suma de cuadrados uno."],
        variables=[("x_ij", "variable j del estado i, centrada o tipificada — dato"), ("φ_jm", "carga de la variable j en la componente m — endógena"),
                   ("z_im", "puntuación del estado i en la componente m — endógena"), ("λ_m", "varianza de la componente m — endógena"), ("M", "componentes que se guardan — exógena")],
        ecuaciones=[
            Ecuacion("z_{i1} = \\phi_{11}\\,x_{i1} + \\phi_{21}\\,x_{i2} + \\dots + \\phi_{p1}\\,x_{ip}", "puntuación", "una combinación lineal de las variables del estado i",
                     Fuente(9795, "498", 509, "We then look for the linear combination of the", "puntuación"), "(12.2)", relacion="literal"),
            Ecuacion("\\max_{\\phi}\\; \\frac{1}{n}\\,\\sum_{i=1}^{n}\\left(\\sum_{j=1}^{p}\\phi_{j1}\\,x_{ij}\\right)^2 \\quad \\text{con} \\quad \\sum_{j=1}^{p}\\phi_{j1}^2 = 1",
                     "primera componente", "la dirección en que los datos varían más",
                     Fuente(9795, "498", 509, "words, the first principal component loading vector solves the op", "máxima varianza"), "(12.3)", relacion="literal"),
            Ecuacion("S\\,b_1 = \\lambda_1\\,b_1, \\qquad V_1 = b_1^{T}\\,S\\,b_1 = \\lambda_1", "valor propio", "la mejor dirección es el vector propio de la covarianza con el mayor valor propio, que es su varianza",
                     Fuente(9797, "322", 328, "we choose the basis vector associated with the largest eigenvalue", "vector propio"), "(10.13)", relacion="literal", notacion="la varianza V₁ es la (10.15), en la misma página"),
            Ecuacion("PVE_m = \\frac{\\sum_{i} z_{im}^2}{\\sum_{j}\\sum_{i} x_{ij}^2}", "proporción de varianza explicada", "la parte de la variación total que guarda la componente m",
                     Fuente(9795, "504", 515, "the PVE of the mth principal component is given by", "proporción explicada"), "(12.10)", relacion="literal"),
            Ecuacion("x_{ij} \\approx \\sum_{m=1}^{M} z_{im}\\,\\phi_{jm}", "aproximación con M componentes", "la mejor posible de dimensión M en suma de cuadrados",
                     Fuente(9795, "502", 513, "best M -dimensional approximation (in terms of Euclidean distance) to", "aproximación"), "(12.5)", relacion="literal"),
            Ecuacion("\\sum_{j}\\frac{1}{n}\\sum_{i} x_{ij}^2 = \\sum_{m=1}^{M}\\frac{1}{n}\\sum_{i} z_{im}^2 + \\frac{1}{n}\\sum_{j}\\sum_{i}\\left(x_{ij} - \\sum_{m=1}^{M} z_{im}\\,\\phi_{jm}\\right)^2",
                     "lo que se guarda y lo que se pierde", "varianza total = varianza de las M componentes + error de la aproximación",
                     Fuente(9795, "504", 515, "The three terms in this decomposition are discussed in", "descomposición"), "(12.11)", relacion="literal")],
        derivacion=["L(b_1, \\lambda_1) = b_1^{T}\\,S\\,b_1 + \\lambda_1\\,(1 - b_1^{T}\\,b_1)",
                    "\\frac{\\partial L}{\\partial b_1} = 2\\,b_1^{T}\\,S - 2\\,\\lambda_1\\,b_1^{T} = 0 \\quad \\Rightarrow \\quad S\\,b_1 = \\lambda_1\\,b_1",
                    "V_1 = b_1^{T}\\,S\\,b_1 = \\lambda_1\\,b_1^{T}\\,b_1 = \\lambda_1",
                    "\\frac{V_m}{V_1 + \\dots + V_p} = \\frac{\\lambda_m}{\\lambda_1 + \\dots + \\lambda_p}"],
        intuicion="La primera componente es la dirección en que la nube es más larga: aquí casi pesa por igual los tres delitos y mide la criminalidad. La segunda, perpendicular, es casi "
                  "toda población urbana. Con esas dos se guarda el 87% de la variación.",
        equilibrio="Las componentes son únicas salvo el signo. Con M igual al número de variables la aproximación es exacta.",
        limitaciones=["Dependen de las unidades: sin tipificar, manda la variable de mayor varianza.", "No hay una regla objetiva de cuántas componentes guardar.",
                      "Solo ven relaciones lineales.", "Los datos son los de la base de R; la obra los usa y no los imprime: se comprueban con las cifras que sí da."],
        evolucion="Las direcciones son los ejes de las elipses de la normal (e182). Buscar grupos en lugar de ejes es k-medias (e186); relacionar dos bloques de variables, la "
                  "correlación canónica (e192).",
        fuentes=[Fuente(9795, "499", 510, "We illustrate the use of PCA on the USArrests data set", "los datos"),
                 Fuente(9795, "501", 512, "The principal component loading vectors", "tabla de cargas"),
                 Fuente(9795, "507", 518, "the signs of those loading vectors may differ", "el signo"),
                 Fuente(9795, "507", 518, "there is no well-accepted objective way to decide how many principal", "cuántas componentes")],
        graficos=[FuenteGrafica("reproduce", Fuente(9795, "506", 517, "Two principal component biplots for the", "biplot"),
                                "FIGURE 12.4", "primera componente en el horizontal y la segunda en el vertical",
                                "un punto por estado y un segmento por el vector de cargas de cada variable, con los datos tipificados o sin tipificar; una carga de 1 se dibuja con "
                                "largo 3 (150 sin tipificar) y se señala un estado"),
                  FuenteGrafica("reproduce", Fuente(9795, "505", 516, "Left: a scree plot depicting the proportion of variance explained", "varianza explicada"),
                                "FIGURE 12.3", "número de componente en el horizontal y proporción de la varianza en el vertical",
                                "los dos paneles en los mismos ejes: la proporción de cada componente y la acumulada; se señala la de las M primeras")],
    ),
    escenarios=[
        Escenario("sin_tipificar", "las variables sin tipificar", {"tipificar": 0.0},
                  "El asalto tiene una varianza de 6945 frente a 19 del asesinato: la primera componente es casi solo asalto y la segunda casi solo población urbana.",
                  cadena=["unidades distintas", "asalto tiene la mayor varianza", "carga de asalto ≈ 1 en la primera", "la componente repite una variable"],
                  fuente=Fuente(9795, "505", 516, "the first principal component loading vector will have a very large loading", "sin tipificar")),
        Escenario("sedimentacion", "la varianza de cada componente", {"vista": 1.0},
                  "La primera explica el 62,0% y la segunda el 24,7%: tras la segunda la curva hace codo y lo que queda es el 13%.",
                  cadena=["valores propios 2,48, 0,99, 0,36 y 0,17", "proporción de cada uno", "codo tras la segunda", "dos componentes bastan"],
                  fuente=Fuente(9795, "504", 515, "principal components explain almost", "dos componentes")),
        Escenario("otro_estado", "Mississippi, en el extremo opuesto", {"estado": 24.0},
                  "Queda muy abajo, con −2,37 en la segunda componente frente a 1,53 de California: es uno de los estados con menos población urbana, el 44% frente al 91%.",
                  cadena=["población urbana del 44%", "puntuación de −2,37 en la segunda", "California, con el 91%, queda arriba", "el segundo eje ordena por urbanización"],
                  fuente=Fuente(9795, "501", 512, "while the opposite is true for states", "el segundo eje")),
    ],
    verificaciones=[
        Verificacion("los datos son los de la obra (medias y varianzas)", _v_datos),
        Verificacion("las cargas de la tabla 12.1 y las desviaciones", _v_cargas),
        Verificacion("ninguna dirección da más varianza", _v_maxima_varianza),
        Verificacion("varianza total = guardada + perdida", _v_descomposicion),
        Verificacion("la mejor aproximación por un plano", _v_mejor_aproximacion),
        Verificacion("sin tipificar manda el asalto", _v_sin_tipificar),
    ],
)
