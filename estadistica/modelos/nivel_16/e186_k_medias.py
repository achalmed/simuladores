"""simuladores/estadistica/modelos/nivel_16/e186_k_medias.py — k-medias y agrupamiento jerárquico (sección XVI).

Los datos de la práctica 12.5.3 de James, Witten, Hastie y Tibshirani: 50 puntos N(0, I), los 25 primeros desplazados (3, −4).
  k-medias: min Σ_k (1/|C_k|) Σ_{i,i' en C_k} Σ_j (x_ij − x_i'j)²     (algoritmo 12.2: centroides ↔ asignación)
  jerárquico: se funden los dos grupos menos disímiles (enlace completo, medio o simple); la altura de la fusión es su disimilitud
Reúne los temas e186 (k-medias) y e187 (agrupamiento jerárquico) del temario.
"""

from functools import lru_cache
from itertools import product

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _marcas as M
import config


def datos(dx, dy, semilla):
    x = np.random.default_rng(1000 + semilla).standard_normal((50, 2))
    x[:25] += (dx, dy)
    return x


def objetivo(x, c, K):
    """(12.17) por sus centroides, con la identidad (12.18)."""
    return float(2 * sum(((x[c == k] - x[c == k].mean(0)) ** 2).sum() for k in range(K) if (c == k).any()))


def k_medias(x, K, semilla, pasos):
    """Algoritmo 12.2: asignación al azar y `pasos` vueltas de centroides y reasignación. ([objetivo tras cada vuelta], clases, centroides)."""
    azar = np.random.default_rng(semilla)
    c = azar.integers(0, K, len(x))
    while len(np.unique(c)) < K:                                   # si un grupo sale vacío, se sortea otra vez
        c = azar.integers(0, K, len(x))
    hist, cen = [objetivo(x, c, K)], None
    for t in range(pasos + 1):
        cen = np.array([x[c == k].mean(0) if (c == k).any() else cen[k] for k in range(K)])
        if t == pasos:
            break
        nueva = ((x[:, None, :] - cen[None]) ** 2).sum(2).argmin(1)
        if (nueva == c).all():                                     # ya no cambia nada
            break
        c = nueva
        hist.append(objetivo(x, c, K))
    return hist, c, cen


def jerarquico(D, enlace):
    """Algoritmo 12.3 sobre una matriz de disimilitudes. Devuelve [(i, j, altura)] con los grupos numerados n, n+1, … al fundirse."""
    n = len(D)
    grupos = {i: [i] for i in range(n)}
    d = {(i, j): float(D[i, j]) for i in range(n) for j in range(i + 1, n)}
    salida = []
    for nuevo in range(n, 2 * n - 1):
        (a, b), h = min(d.items(), key=lambda q: q[1])
        salida.append((a, b, h))
        na, nb = len(grupos[a]), len(grupos[b])
        grupos[nuevo] = grupos.pop(a) + grupos.pop(b)
        for k in list(grupos):
            if k != nuevo:
                u, v = d.pop((min(a, k), max(a, k))), d.pop((min(b, k), max(b, k)))
                d[(k, nuevo)] = max(u, v) if enlace == "completo" else min(u, v) if enlace == "simple" else (na * u + nb * v) / (na + nb)
        d.pop((a, b))
    return salida


def cortar(fusiones, n, K):
    """Clase de cada observación al cortar el dendrograma en K grupos."""
    g = {i: [i] for i in range(n)}
    for nuevo, (a, b, _h) in enumerate(fusiones[:n - K], n):
        g[nuevo] = g.pop(a) + g.pop(b)
    c = np.zeros(n, int)
    for k, v in enumerate(g.values()):
        c[v] = k
    return c


_ENLACES = {1: "completo", 2: "medio", 3: "simple"}


@lru_cache(maxsize=64)
def _dendrograma(dx, dy, semilla, enlace):
    x = datos(dx, dy, semilla)
    return tuple(jerarquico(np.sqrt(((x[:, None] - x[None]) ** 2).sum(2)), enlace))


def _leer(p):
    d = (round(p["dx"], 6), round(p["dy"], 6), int(round(p["datos"])))
    return d, int(round(p["K"])), int(round(p["pasos"])), int(round(p["inicio"])), int(round(p["vista"]))


@lru_cache(maxsize=256)
def _ajuste(d, K, pasos, inicio):
    x = datos(*d)
    hist, c, cen = k_medias(x, K, inicio, pasos)
    largo = k_medias(x, K, inicio, 60)[0]
    mejor = min(k_medias(x, K, s, 60)[0][-1] for s in range(1, 21))
    return x, hist, c, cen, largo, mejor


def _aciertos(c):
    """Parejas bien tratadas: proporción de pares de puntos juntos o separados igual en c y en los dos grupos verdaderos."""
    v = np.arange(50) < 25
    i, j = np.triu_indices(50, 1)
    return float(np.mean((c[i] == c[j]) == (v[i] == v[j])))


def _resultados(p):
    d, K, pasos, inicio, vista = _leer(p)
    x, hist, c, cen, largo, mejor = _ajuste(d, K, pasos, inicio)
    if vista:
        c = cortar(_dendrograma(*d, _ENLACES[vista]), 50, K)
    tot = 2 * ((x - x.mean(0)) ** 2).sum()
    return {"objetivo de los grupos dibujados": objetivo(x, c, K), "objetivo al azar (paso 0)": hist[0], "objetivo al parar, desde este inicio": largo[-1],
            "mejor objetivo de 20 inicios": mejor, "parte entre grupos": float(1 - objetivo(x, c, K) / tot),
            "tamaño del grupo mayor": float(np.bincount(c, minlength=K).max()), "pares tratados como en los dos grupos verdaderos": _aciertos(c)}


def _curvas(p):
    d, K, pasos, inicio, vista = _leer(p)
    x, hist, c, cen, largo, mejor = _ajuste(d, K, pasos, inicio)
    r = _resultados(p)
    if vista:
        F = _dendrograma(*d, _ENLACES[vista])
        orden = {i: [i] for i in range(50)}
        for nuevo, (a, b, _h) in enumerate(F, 50):
            orden[nuevo] = orden[a] + orden[b]
        pos = {h: (float(q), 0.0) for q, h in enumerate(orden[98], 1)}
        px, py = [], []
        for nuevo, (a, b, h) in enumerate(F, 50):
            (xa, ya), (xb, yb) = pos[a], pos[b]
            px += [xa, xa, xb, xb, np.nan]
            py += [ya, h, h, yb, np.nan]
            pos[nuevo] = ((xa + xb) / 2, h)
        px += [pos[98][0], pos[98][0]]                              # el tallo de la raíz
        py += [pos[98][1], 1.2 * pos[98][1]]
        corte = (F[50 - K][2] + F[50 - K - 1][2]) / 2
        return {"lineas": {f"dendrograma, enlace {_ENLACES[vista]}": (np.array(px), np.array(py), config.AZUL2),
                           f"corte en {K} grupos": (np.array([0.0, 51.0]), np.array([corte, corte]), config.ROJO)},
                "anotacion": f"corte a la altura {corte:.2f}\ngrupo mayor: {r['tamaño del grupo mayor']:.0f} de 50 puntos"}
    an, al = float(np.ptp(x[:, 0])), float(np.ptp(x[:, 1]))
    col, forma = (config.AZUL2, config.ROJO, config.VERDE, config.DORADO), "+xdo"
    lineas = {}
    for k in range(K):
        q = x[c == k]
        lineas[f"grupo {k + 1}"] = (*M.unir(M.marcas(q[:, 0], q[:, 1], forma[k], an, al), M.marcas(cen[k, 0], cen[k, 1], "o", an, al, 3.0)), col[k])
    return {"lineas": lineas,
            "anotacion": (f"vuelta {pasos}:  objetivo {r['objetivo de los grupos dibujados']:.1f}\n"
                          f"al parar {largo[-1]:.1f};  mejor de 20 inicios {mejor:.1f}")}


def _ecuaciones_calibradas(p):
    d, K, pasos, inicio, vista = _leer(p)
    x, hist, c, cen, largo, mejor = _ajuste(d, K, pasos, inicio)
    n = np.bincount(c, minlength=K)
    return [f"K = {K}: \\quad |C_1| = {n[0]}, \\quad |C_2| = {n[1]}, \\qquad \\bar x_1 = ({cen[0, 0]:.2f},\\; {cen[0, 1]:.2f}), \\quad \\bar x_2 = ({cen[1, 0]:.2f},\\; {cen[1, 1]:.2f})",
            f"\\sum_k \\frac{{1}}{{|C_k|}}\\,\\sum_{{i,i' \\in C_k}}\\,\\sum_j (x_{{ij}} - x_{{i'j}})^2 = {objetivo(x, c, K):.2f}",
            f"\\text{{objetivo: }} {hist[0]:.1f} \\;\\to\\; {largo[-1]:.1f} \\quad (\\text{{mejor de 20 inicios: }} {mejor:.1f})"]


_P0 = {"K": 2.0, "pasos": 10.0, "inicio": 1.0, "dx": 3.0, "dy": -4.0, "datos": 1.0, "vista": 0.0}


def _v_identidad():
    """(12.18): la suma por parejas, calculada con todas las parejas, es el doble de la suma a los centroides; y el objetivo no sube nunca."""
    peor, sube = 0.0, 0
    for s in range(1, 41):
        x, K = datos(3, -4, s), 2 + s % 3
        hist, c, _cen = k_medias(x, K, s, 12)
        pares = sum(((x[c == k][:, None] - x[c == k][None]) ** 2).sum() / (c == k).sum() for k in range(K) if (c == k).any())
        peor = max(peor, abs(pares - hist[-1]))
        sube += int(np.any(np.diff(hist) > 1e-9))
    return peor < 1e-9 and sube == 0, f"40 ajustes: la suma por parejas y la de centroides coinciden (error {peor:.0e}) y el objetivo no sube en ninguno"


def _v_seis():
    """Ejercicio 12.3: con seis puntos y K = 2, la mejor de las 62 particiones es la que da el algoritmo: {1, 2, 3} y {4, 5, 6}."""
    x = np.array([[1, 4], [1, 3], [0, 4], [5, 1], [6, 2], [4, 0]], float)
    todas = [np.array(c) for c in product((0, 1), repeat=6) if 0 < sum(c) < 6]
    mejor = min(todas, key=lambda c: objetivo(x, c, 2))
    alg = min((k_medias(x, 2, s, 20) for s in range(20)), key=lambda q: q[0][-1])
    ok = mejor[0] == mejor[1] == mejor[2] != mejor[3] == mejor[4] == mejor[5]
    return bool(ok and abs(alg[0][-1] - objetivo(x, mejor, 2)) < 1e-12), f"{len(todas)} particiones enumeradas: la mejor separa {{1,2,3}} de {{4,5,6}}, con objetivo {objetivo(x, mejor, 2):.3f}"


def _v_practica():
    """Lo que publica la práctica: K = 2 separa los grupos y con K = 3 la parte entre grupos fue el 79,3%."""
    b, ac = [], []
    for s in range(1, 61):
        x = datos(3, -4, s)
        t = ((x - x.mean(0)) ** 2).sum()
        m3 = min(k_medias(x, 3, q, 30)[0][-1] for q in range(1, 9)) / 2
        b.append(1 - m3 / t)
        ac.append(_aciertos(min((k_medias(x, 2, q, 30) for q in range(1, 4)), key=lambda q: q[0][-1])[1]))
    frac = np.quantile(b, [0.01, 0.99])
    return frac[0] < 0.793 < frac[1] and np.mean(ac) > 0.97, \
        f"60 muestras con K = 3: parte entre grupos de {frac[0]:.3f} a {frac[1]:.3f} (publicada 0,793); con K = 2, {100 * np.mean(ac):.1f}% de pares bien"


def _v_locales():
    """Distintos inicios acaban en óptimos locales distintos (figura 12.9): ninguno mejora el mejor de 40."""
    x = datos(3, -4, 1)
    fin = np.array([k_medias(x, 3, s, 60)[0][-1] for s in range(1, 41)])
    distintos = len(set(np.round(fin, 6)))
    return distintos >= 2 and fin.min() < fin.max() - 1e-6, f"40 inicios con K = 3: {distintos} óptimos locales, de {fin.min():.1f} a {fin.max():.1f}"


def _v_cuatro():
    """Ejercicio 12.2: con enlace completo se funde a 0,3, 0,45 y 0,8; con simple, a 0,3, 0,4 y 0,45; y los cortes en dos grupos."""
    D = np.array([[0, .3, .4, .7], [.3, 0, .5, .8], [.4, .5, 0, .45], [.7, .8, .45, 0]])
    hc, hs = jerarquico(D, "completo"), jerarquico(D, "simple")
    cc, cs = cortar(hc, 4, 2), cortar(hs, 4, 2)
    ok = np.allclose([h for *_a, h in hc], [.3, .45, .8]) and np.allclose([h for *_a, h in hs], [.3, .4, .45])
    ok = ok and cc[0] == cc[1] != cc[2] == cc[3] and cs[0] == cs[1] == cs[2] != cs[3]
    return bool(ok), "completo: alturas 0,30, 0,45 y 0,80, corte {1,2} y {3,4}; simple: 0,30, 0,40 y 0,45, corte {1,2,3} y {4}"


def _v_anidados():
    """Los cortes del dendrograma son anidados y las alturas no bajan; el enlace simple da grupos menos equilibrados que el completo."""
    ok, mayor = True, {"completo": [], "simple": []}
    for s in range(1, 11):
        for e in ("completo", "medio", "simple"):
            F = _dendrograma(3.0, -4.0, s, e)
            ok = ok and all(F[i][2] <= F[i + 1][2] + 1e-12 for i in range(48))
            for K in (2, 3):
                fino, grueso = cortar(F, 50, K + 1), cortar(F, 50, K)
                ok = ok and all(len(set(grueso[fino == k])) == 1 for k in range(K + 1))
            if e in mayor:
                mayor[e].append(np.bincount(cortar(F, 50, 4)).max())
    return bool(ok and np.mean(mayor["simple"]) > np.mean(mayor["completo"])), \
        f"alturas crecientes y cortes anidados en 30 dendrogramas; con 4 grupos el mayor tiene {np.mean(mayor['completo']):.0f} puntos (completo) y {np.mean(mayor['simple']):.0f} (simple)"


MODELO = Modelo(
    id="e186", nivel=16, nombre="Agrupamiento: k-medias y dendrograma",
    xlabel="$X_1$ (u observación)", ylabel="$X_2$ (o altura de la fusión)",
    parametros=[
        Parametro("K", _P0["K"], 2, 4, 1, "Número de grupos K", grupo="algoritmo", unidad="grupos", definicion="en cuántos grupos se parten los datos"),
        Parametro("pasos", _P0["pasos"], 0, 10, 1, "Vueltas del algoritmo", grupo="algoritmo", unidad="vueltas", definicion="veces que se recalculan los centroides y se reasigna; con 0, la asignación al azar"),
        Parametro("inicio", _P0["inicio"], 1, 40, 1, "Inicio al azar (semilla)", grupo="algoritmo", unidad="", definicion="qué asignación al azar abre el algoritmo"),
        Parametro("dx", _P0["dx"], 0, 4, 0.5, "Desplazamiento en X₁", grupo="datos", unidad="", definicion="cuánto se mueven en horizontal los 25 primeros puntos"),
        Parametro("dy", _P0["dy"], -5, 0, 0.5, "Desplazamiento en X₂", grupo="datos", unidad="", definicion="cuánto se mueven en vertical los 25 primeros puntos"),
        Parametro("datos", _P0["datos"], 1, 40, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué muestra de 50 puntos se usa"),
        Parametro("vista", _P0["vista"], 0, 3, 1, "Gráfico (0 k-medias; 1, 2, 3 dendrograma)", grupo="gráfico", unidad="",
                  definicion="0, los grupos de k-medias; 1, 2 y 3, el dendrograma con enlace completo, medio y simple"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Sin saber de qué grupo viene cada punto, ¿se pueden descubrir los grupos, y qué pasa si se pide un número de grupos que no es el verdadero?",
        contexto="El agrupamiento busca subgrupos parecidos por dentro y distintos entre sí, sin una respuesta que aprender. K-medias fija de antemano cuántos; el jerárquico los ofrece "
                 "todos en un árbol.",
        autores="Exposición de James, Witten, Hastie y Tibshirani (2023), sección 12.4; los datos son los de su práctica 12.5.3. Los enlaces, en la notación de Hastie, Tibshirani y Friedman (2008), sección 14.3.",
        supuestos=["La disimilitud es la distancia euclídea.", "Cada observación va a un grupo y solo a uno.", "En k-medias el número de grupos está dado."],
        variables=[("C_k", "conjunto de observaciones del grupo k — endógeno"), ("x̄_k", "centroide del grupo k — endógeno"), ("K", "número de grupos — exógeno"),
                   ("altura", "disimilitud a la que se funden dos grupos — endógena")],
        ecuaciones=[
            Ecuacion("\\min_{C_1,\\dots,C_K}\\; \\sum_{k=1}^{K} \\frac{1}{|C_k|}\\,\\sum_{i,i' \\in C_k}\\,\\sum_{j=1}^{p}(x_{ij} - x_{i'j})^2", "objetivo de k-medias",
                     "que los puntos de un mismo grupo estén lo más cerca posible entre sí",
                     Fuente(9795, "516", 527, "gives the optimization problem that defines", "objetivo"), "(12.17)", relacion="literal"),
            Ecuacion("\\frac{1}{|C_k|}\\,\\sum_{i,i' \\in C_k}\\,\\sum_{j=1}^{p}(x_{ij} - x_{i'j})^2 = 2\\,\\sum_{i \\in C_k}\\,\\sum_{j=1}^{p}(x_{ij} - \\bar x_{kj})^2", "identidad del centroide",
                     "medir por parejas equivale a medir hasta el centroide: por eso el algoritmo nunca empeora",
                     Fuente(9795, "517", 528, "To understand why, the following identity is illuminating", "identidad"), "(12.18)", relacion="literal"),
            Ecuacion("\\bar x_{kj} = \\frac{1}{|C_k|}\\,\\sum_{i \\in C_k} x_{ij}, \\qquad i \\in C_k \\; \\text{ si } \\; \\bar x_k \\; \\text{ es el centroide más cercano a } x_i", "los dos pasos",
                     "se calculan los centroides y cada punto va al más cercano, hasta que nada cambia",
                     Fuente(9795, "517", 528, "Assign each observation to the cluster whose centroid is closest", "pasos"), "Algorithm 12.2", relacion="literal"),
            Ecuacion("d(A, B) = \\max_{i \\in A,\\; i' \\in B} d(i, i'), \\qquad d(A, B) = \\min_{i \\in A,\\; i' \\in B} d(i, i')", "enlace completo y enlace simple",
                     "la disimilitud entre dos grupos es la de su pareja más lejana o la de la más cercana",
                     Fuente(9796, "523", 542, "dissimilarity to be that of the furthest (most dissimilar) pair", "enlaces"), "(14.42)", relacion="literal",
                     notacion="G → A; H → B; d_ii' → d(i, i'); el completo es la (14.42) y el simple, la (14.41) de la misma página"),
            Ecuacion("d(A, B) = \\frac{1}{|A|\\,|B|}\\,\\sum_{i \\in A}\\,\\sum_{i' \\in B} d(i, i')", "enlace medio", "el promedio de las disimilitudes de todas las parejas",
                     Fuente(9796, "523", 542, "clustering uses the average dissimilarity between the groups", "enlace medio"), "(14.43)", relacion="literal",
                     notacion="G → A; H → B; N_G → |A|; N_H → |B|; d_ii' → d(i, i')")],
        derivacion=["\\sum_{i,i' \\in C_k}(x_{ij} - x_{i'j})^2 = \\sum_{i,i' \\in C_k}\\left[(x_{ij} - \\bar x_{kj}) - (x_{i'j} - \\bar x_{kj})\\right]^2",
                    "= 2\\,|C_k|\\,\\sum_{i \\in C_k}(x_{ij} - \\bar x_{kj})^2 - 2\\,\\left[\\sum_{i \\in C_k}(x_{ij} - \\bar x_{kj})\\right]^2",
                    "\\sum_{i \\in C_k}(x_{ij} - \\bar x_{kj}) = 0",
                    "\\frac{1}{|C_k|}\\,\\sum_{i,i' \\in C_k}(x_{ij} - x_{i'j})^2 = 2\\,\\sum_{i \\in C_k}(x_{ij} - \\bar x_{kj})^2"],
        intuicion="La media es el punto que minimiza la suma de cuadrados de su grupo, y mandar cada punto al centroide más cercano solo puede bajarla: los dos pasos alternados bajan el "
                  "objetivo hasta que se paran. El árbol, en cambio, une siempre lo más parecido y no vuelve atrás.",
        equilibrio="El algoritmo se para en un óptimo local, que depende del inicio: se repite desde varios y se guarda el mejor.",
        limitaciones=["El número de grupos lo pone quien analiza; pedir tres donde hay dos los parte.", "El resultado depende del inicio y de la escala de las variables.",
                      "El jerárquico impone grupos anidados aunque los datos no lo sean.", "La muestra se simula: la de la práctica no está impresa."],
        evolucion="Si se conoce el grupo de cada punto, el problema es clasificar (e189). Para ver los grupos con muchas variables se usan las componentes principales (e183).",
        fuentes=[Fuente(9795, "537", 548, "the first 25 observations have a mean shift relative to the next 25", "los datos"),
                 Fuente(9795, "517", 528, "it is important to run the algorithm multiple times from different random", "varios inicios"),
                 Fuente(9795, "522", 533, "it controls the number of", "el corte"),
                 Fuente(9795, "547", 558, "Randomly assign a cluster label to each observation", "ejercicio de seis puntos")],
        graficos=[FuenteGrafica("deriva", Fuente(9795, "517", 528, "compute the cluster centroid", "los grupos y sus centroides"),
                                "Algorithm 12.2", "X₁ en el horizontal y X₂ en el vertical",
                                "una marca por punto según su grupo y un círculo grande en cada centroide tras el número de vueltas elegido; la figura 12.8 dibuja lo mismo con datos que la "
                                "obra no publica, y aquí van los de su práctica 12.5.3", busqueda=[9795, 9796, 9798]),
                  FuenteGrafica("deriva", Fuente(9795, "524", 535, "indicates the height in the dendro", "el dendrograma"),
                                "Algorithm 12.3", "observaciones en el horizontal y altura de la fusión en el vertical",
                                "el árbol del algoritmo con el enlace elegido y la recta del corte; la figura 12.14 lo dibuja para otros datos", busqueda=[9795, 9796, 9798])],
    ),
    escenarios=[
        Escenario("al_azar", "el principio: asignación al azar", {"pasos": 0.0},
                  "Antes de la primera vuelta los grupos están mezclados y sus centroides caen cerca uno del otro, entre los dos grupos verdaderos, porque la asignación es al azar.",
                  cadena=["asignación al azar", "cada grupo es una muestra de todos", "centroides muy próximos", "objetivo alto"],
                  fuente=Fuente(9795, "518", 529, "Initially the centroids are almost completely overlapping because", "paso 1")),
        Escenario("tres_grupos", "pedir tres grupos donde hay dos", {"K": 3.0},
                  "El algoritmo no avisa: forma el tercero con tres puntos de un grupo verdadero y cuatro del otro. El objetivo baja, pero el mejor objetivo baja siempre al subir K.",
                  cadena=["K = 3 con dos grupos", "los dos grupos se parten", "↓ objetivo", "no prueba que haya tres grupos"],
                  fuente=Fuente(9795, "538", 549, "When K = 3, K-means clustering splits up the two clusters", "K = 3")),
        Escenario("enlace_simple", "dendrograma con enlace simple", {"vista": 3.0, "K": 4.0},
                  "Al mirar solo la pareja más cercana, el árbol encadena puntos de uno en uno: al cortar en cuatro quedan grupos sueltos muy pequeños.",
                  cadena=["disimilitud = la pareja más cercana", "se añaden puntos de uno en uno", "grupos alargados", "cortes desequilibrados"],
                  fuente=Fuente(9795, "524", 535, "Single linkage can result in extended, trailing", "enlace simple")),
        Escenario("enlace_completo", "dendrograma con enlace completo", {"vista": 1.0},
                  "Los dos grupos verdaderos se funden al final y muy arriba: el corte los recupera.",
                  cadena=["disimilitud = la pareja más lejana", "grupos compactos", "la última fusión es la más alta", "el corte separa los dos grupos"],
                  fuente=Fuente(9795, "524", 535, "Average and complete linkage", "enlace completo")),
    ],
    verificaciones=[
        Verificacion("la identidad (12.18) y el objetivo que no sube", _v_identidad),
        Verificacion("seis puntos: todas las particiones", _v_seis),
        Verificacion("la práctica 12.5.3", _v_practica),
        Verificacion("óptimos locales", _v_locales),
        Verificacion("cuatro observaciones: las alturas a mano", _v_cuatro),
        Verificacion("cortes anidados y enlaces", _v_anidados),
    ],
)
