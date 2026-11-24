"""simuladores/estadistica/modelos/nivel_06/e75_muestreo_estratificado.py — simple, estratificado y por conglomerados (sección VI).

Una población de K = 800 hogares con dos estratos, A (300) y B (500), y tres maneras de tomar n hogares (Valdivieso, caps. 3 y 4):
  simple          V = (1 − n/K)·σ²/n
  estratificado   V = Σ (N_h/K)²(1 − n_h/N_h)·σ_h²/n_h,   n_h = a_h·n;   proporcional a_h = N_h/K, Neyman a_h ∝ N_h σ_h
  conglomerados   V = V_simple·deff,   deff = (NM − 1)/[M(N − 1)]·(1 + ρ(M − 1))
Reúne los temas e73 (aleatorio simple), e74 (sistemático), e75, e76 (conglomerados), e77 (polietápico: primera etapa), e78 (factores
de expansión) y e81 (efecto de diseño) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_NA, _NB = 300, 500                                                # la proporción 3 : 5 del ejemplo 3.1
_K = _NA + _NB


def _sigma2(dif, sa, sb, na=_NA, nb=_NB):
    """Varianza de la población (divisor K − 1) a partir de las de los estratos y la distancia entre sus medias."""
    k = na + nb
    return ((na - 1) * sa ** 2 + (nb - 1) * sb ** 2 + na * nb / k * dif ** 2) / (k - 1)


def _v_simple(n, s2, k=_K):
    return (1 - n / k) * s2 / n


def _v_estratos(nh, Nh, Sh):
    nh, Nh, Sh = (np.asarray(v, float) for v in (nh, Nh, Sh))
    return np.sum((Nh / Nh.sum()) ** 2 * (1 - nh / Nh) * Sh ** 2 / nh, axis=-1)


def _deff_conglomerados(M, rho, k=_K):
    N = k / M
    return (N * M - 1) / (M * (N - 1)) * (1 + rho * (M - 1))


def _neyman(sa, sb):
    return _NA * sa / (_NA * sa + _NB * sb)


def _resultados(p):
    n, a = float(round(p["n"])), p["a"] / 100
    s2 = _sigma2(p["dif"], p["sa"], p["sb"])
    vs = _v_simple(n, s2)
    ve = float(_v_estratos([a * n, (1 - a) * n], [_NA, _NB], [p["sa"], p["sb"]]))
    ap, an = _NA / _K, _neyman(p["sa"], p["sb"])
    vn = float(_v_estratos([an * n, (1 - an) * n], [_NA, _NB], [p["sa"], p["sb"]]))
    vp = float(_v_estratos([ap * n, (1 - ap) * n], [_NA, _NB], [p["sa"], p["sb"]]))
    dc = _deff_conglomerados(p["M"], p["rho"])
    return {"error estándar, simple": math.sqrt(vs), "error estándar, estratificado": math.sqrt(ve),
            "error estándar, conglomerados": math.sqrt(vs * dc), "efecto de diseño, estratificado": ve / vs,
            "efecto de diseño, conglomerados": dc, "efecto de diseño con reparto proporcional": vp / vs, "fracción óptima en A (Neyman)": an,
            "factor de expansión en A": _NA / (a * n), "factor de expansión en B": _NB / ((1 - a) * n)}


def _curvas(p):
    n = float(round(p["n"]))
    r = _resultados(p)
    a = np.linspace(5, 95, 181) / 100
    v = _v_estratos(np.column_stack([a * n, (1 - a) * n]), [_NA, _NB], [p["sa"], p["sb"]])
    vs, vc = r["error estándar, simple"] ** 2, r["error estándar, conglomerados"] ** 2
    x = np.array([5.0, 95.0])
    m, an = p["a"], 100 * r["fracción óptima en A (Neyman)"]
    lineas = {"estratificado, según el reparto": (100 * a, v, config.AZUL2), "aleatorio simple": (x, np.array([vs, vs]), config.GRIS),
              "conglomerados": (x, np.array([vc, vc]), config.ROJO)}
    puntos = [(m, r["error estándar, estratificado"] ** 2, "elegido")]
    if 5 <= an <= 95:
        puntos.append((an, float(_v_estratos([an / 100 * n, (1 - an / 100) * n], [_NA, _NB], [p["sa"], p["sb"]])), "Neyman"))
    return {"lineas": lineas, "puntos": puntos,
            "anotacion": (f"efecto de diseño: estratificado {r['efecto de diseño, estratificado']:.3f}\n"
                          f"conglomerados de {p['M']:.0f}: {r['efecto de diseño, conglomerados']:.2f}\n"
                          f"cada hogar de A representa a {r['factor de expansión en A']:.1f}; de B, a {r['factor de expansión en B']:.1f}")}


def _ecuaciones_calibradas(p):
    r, n, a = _resultados(p), round(p["n"]), p["a"] / 100
    s2 = _sigma2(p["dif"], p["sa"], p["sb"])
    return [f"V_{{MAS}} = \\left(1 - \\frac{{{n}}}{{800}}\\right)\\frac{{{s2:.2f}}}{{{n}}} = {r['error estándar, simple'] ** 2:.4f}",
            f"V(\\bar Y) = \\left(\\frac{{300}}{{800}}\\right)^2\\left(1 - \\frac{{{a * n:.1f}}}{{300}}\\right)\\frac{{{p['sa']:g}^2}}{{{a * n:.1f}}} + "
            f"\\left(\\frac{{500}}{{800}}\\right)^2\\left(1 - \\frac{{{(1 - a) * n:.1f}}}{{500}}\\right)\\frac{{{p['sb']:g}^2}}{{{(1 - a) * n:.1f}}} = {r['error estándar, estratificado'] ** 2:.4f}",
            f"deff = \\frac{{{r['error estándar, estratificado'] ** 2:.4f}}}{{{r['error estándar, simple'] ** 2:.4f}}} = {r['efecto de diseño, estratificado']:.3f}",
            f"deff_{{cong}} = {_deff_conglomerados(p['M'], 0.0):.4f}\\,(1 + {p['rho']:g} \\times {p['M'] - 1:.0f}) = {r['efecto de diseño, conglomerados']:.3f}"]


_P0 = {"dif": 8.0, "sa": 3.6, "sb": 3.4, "n": 80.0, "a": 50.0, "M": 10.0, "rho": 0.1}


def _v_ejemplo():
    """Ejemplo 3.1 de Valdivieso: ocho domicilios, dos por estrato; el efecto de diseño es 0,482."""
    r = np.array([13, 17, 6, 5, 10, 12, 19, 6.0])
    alto = np.array([0, 1, 0, 0, 0, 1, 1, 0], bool)
    sa, sb = r[alto].std(ddof=1), r[~alto].std(ddof=1)
    s2 = _sigma2(r[alto].mean() - r[~alto].mean(), sa, sb, 3, 5)
    deff = float(_v_estratos([2, 2], [3, 5], [sa, sb])) / _v_simple(4, s2, 8)
    return abs(s2 - r.var(ddof=1)) < 1e-12 and abs(deff - 0.482) < 5e-4, f"varianza total {s2:.3f} desde los estratos; deff = {deff:.3f} (0,482)"


def _v_enumeracion():
    """En esos ocho domicilios, las medias de todas las muestras posibles: insesgadas y con la varianza de la fórmula."""
    import itertools
    r = [13, 17, 6, 5, 10, 12, 19, 6]
    A, B = [17, 12, 19], [13, 6, 5, 10, 6]
    mae = [3 / 8 * sum(x) / 2 + 5 / 8 * sum(y) / 2 for x in itertools.combinations(A, 2) for y in itertools.combinations(B, 2)]
    mas = [sum(x) / 4 for x in itertools.combinations(r, 4)]
    ve = float(_v_estratos([2, 2], [3, 5], [np.std(A, ddof=1), np.std(B, ddof=1)]))
    vs = _v_simple(4, np.var(r, ddof=1), 8)
    ok = abs(np.mean(mae) - 11) < 1e-12 and abs(np.mean(mas) - 11) < 1e-12 and abs(np.var(mae) - ve) < 1e-12 and abs(np.var(mas) - vs) < 1e-12
    return ok, f"{len(mae)} muestras estratificadas y {len(mas)} simples: media 11 en las dos; varianzas {np.var(mae):.3f} y {np.var(mas):.3f}, las de la fórmula"


def _v_neyman():
    """El reparto de Neyman frente a la búsqueda en una malla; y con desviaciones iguales es el proporcional."""
    a = np.linspace(0.02, 0.98, 96001)
    peor = 0.0
    for sa, sb in ((3.6, 3.4), (9.0, 2.0), (1.0, 6.0)):
        v = _v_estratos(np.column_stack([a * 80, (1 - a) * 80]), [_NA, _NB], [sa, sb])
        peor = max(peor, abs(float(a[int(np.argmin(v))]) - _neyman(sa, sb)))
    return peor < 2e-5 and abs(_neyman(4, 4) - 0.375) < 1e-12, f"argmín de la malla frente a N_hσ_h/ΣN_jσ_j: {peor:.0e}; con σ iguales, 0,375 = N_A/K"


def _v_mendenhall():
    """Ejemplo 3.2 (Mendenhall): reparto óptimo con costos 9, 9 y 16."""
    N, c, S = np.array([155, 62, 93.0]), np.array([9, 9, 16.0]), np.array([5, 15, 10.0])
    k = N * S / np.sqrt(c)
    a = k / k.sum()
    n = float(np.sum(N ** 2 * S ** 2 / a) / 311) / ((311 * (1 / 1.96) ** 2) + float(np.sum(N * S ** 2)) / 311)
    return np.allclose(a, [0.32258, 0.38710, 0.29032], atol=5e-6) and abs(n - 135.7) < 1.0, f"a_h = {a[0]:.5f}, {a[1]:.5f}, {a[2]:.5f}; n = {n:.1f} (135,7: la obra usa 311 hogares, aunque los tres pueblos suman 310)"


def _v_conglomerados():
    """Una población de 80 conglomerados de 10: deff por la fórmula, por SCC/SCT y por simulación; ρ es la correlación de los pares."""
    g = np.random.default_rng(75)
    y = g.normal(0, 1, (80, 1)) + g.normal(0, 2, (80, 10))
    mu, sct = y.mean(), float(((y - y.mean()) ** 2).sum())
    sce = float(((y - y.mean(1, keepdims=True)) ** 2).sum())
    rho = 1 - 10 / 9 * sce / sct
    z = y - mu
    pares = float((z.sum(1) ** 2 - (z ** 2).sum(1)).sum()) / (80 * 90) / (sct / 800)
    vc = (1 - 8 / 80) / (8 * 10 * 79) * (sct - sce)
    vs = _v_simple(80, sct / 799)
    reps = 20000
    i = np.argpartition(g.random((reps, 80)), 8, axis=1)[:, :8]
    sim = float(y.mean(1)[i].mean(1).var())
    return abs(rho - pares) < 1e-10 and abs(vc / vs - _deff_conglomerados(10, rho)) < 1e-10 and abs(sim / vc - 1) < 4 * math.sqrt(2 / reps), \
        f"ρ = {rho:.3f} (igual que la correlación de los 7200 pares); deff = {vc / vs:.3f}; varianza simulada {sim:.4f} y de la fórmula {vc:.4f}"


def _v_expansion():
    """Factores de expansión: 1200 hombres y 800 mujeres con 200 de cada uno pesan 6 y 4; la media ponderada es la estratificada."""
    g = np.random.default_rng(6)
    h, m = g.normal(10, 2, 200), g.normal(14, 3, 200)
    pond = (6 * h.sum() + 4 * m.sum()) / (6 * 200 + 4 * 200)
    return 1200 / 200 == 6 and 800 / 200 == 4 and abs(pond - (0.6 * h.mean() + 0.4 * m.mean())) < 1e-12, f"media con pesos {pond:.4f} = 0,6·ȳ_h + 0,4·ȳ_m"


def _v_sistematico():
    """El sistemático es un conglomerado de los k posibles: en una población ordenada gana al simple; con un ciclo igual al paso, pierde."""
    k, n = 20, 40
    orden, ciclo = np.arange(800.0), np.tile(np.arange(20.0), 40)
    fila = []
    for y in (orden, ciclo):
        fila.append(float(y.reshape(n, k).mean(0).var()) / _v_simple(n, y.var(ddof=1)))
    return fila[0] < 0.2 and fila[1] > 10, f"efecto de diseño del sistemático: {fila[0]:.3f} con la lista ordenada y {fila[1]:.1f} si el ciclo coincide con el paso"


MODELO = Modelo(
    id="e75", nivel=6, nombre="Muestreo simple, estratificado y por conglomerados",
    xlabel="Parte de la muestra que va al estrato A (%)", ylabel="Varianza del estimador de la media",
    parametros=[
        Parametro("dif", _P0["dif"], 0, 20, 0.5, "Distancia entre las medias de los estratos", grupo="población", unidad="unidades de renta", definicion="media de A menos media de B"),
        Parametro("sa", _P0["sa"], 0.5, 10, 0.1, "Desviación en A σ_A", grupo="población", unidad="unidades de renta", definicion="desviación dentro del estrato A (300 hogares)"),
        Parametro("sb", _P0["sb"], 0.5, 10, 0.1, "Desviación en B σ_B", grupo="población", unidad="unidades de renta", definicion="desviación dentro del estrato B (500 hogares)"),
        Parametro("n", _P0["n"], 20, 300, 10, "Tamaño de muestra n", grupo="diseño", unidad="hogares", definicion="hogares que se entrevistan en cualquiera de los tres diseños"),
        Parametro("a", _P0["a"], 5, 95, 2.5, "Parte de la muestra en A", grupo="diseño", unidad="%", definicion="qué parte de los n hogares se toma del estrato A; proporcional: 37,5%"),
        Parametro("M", _P0["M"], 2, 40, 2, "Hogares por conglomerado M", grupo="conglomerados", unidad="hogares", definicion="tamaño de cada conglomerado, que se entrevista entero"),
        Parametro("rho", _P0["rho"], 0, 0.5, 0.01, "Correlación intraclase ρ", grupo="conglomerados", unidad="", definicion="cuánto se parecen los hogares de un mismo conglomerado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con el mismo número de entrevistas, ¿qué diseño da la media más precisa, y por qué las encuestas de hogares usan el que la da menos?",
        contexto="Una encuesta puede sortear hogares sueltos, repartir la muestra entre estratos conocidos o elegir manzanas enteras. El efecto de diseño compara la varianza de "
                 "cada uno con la del muestreo aleatorio simple del mismo tamaño.",
        autores="El reparto óptimo es de Neyman (1934), según Fuller; la exposición, de Valdivieso.",
        supuestos=["Población finita de 800 hogares: 300 del estrato A y 500 del B.", "Dentro de cada estrato, muestreo aleatorio simple sin reposición.",
                   "Conglomerados del mismo tamaño, entrevistados completos (una etapa).", "Los tamaños por estrato se tratan como números reales."],
        variables=[("V(Ȳ)", "varianza del estimador de la media — endógena"), ("N_h, σ_h", "tamaño y desviación de cada estrato — exógenas"), ("n, a", "tamaño y reparto de la muestra — exógenas"),
                   ("M, ρ", "tamaño y homogeneidad de los conglomerados — exógenas"), ("deff", "efecto de diseño — endógena")],
        ecuaciones=[
            Ecuacion("V(\\bar Y) = \\sum_{h=1}^{H}\\left(\\frac{N_h}{N}\\right)^2\\left(1 - \\frac{n_h}{N_h}\\right)\\frac{\\sigma_h^2}{n_h}", "varianza del estratificado", "solo cuenta la dispersión dentro de los estratos",
                     Fuente(9884, "64", 72, "es también un estimador insesgado de", "varianza del estratificado"), "s. n.", relacion="literal"),
            Ecuacion("V_{MAS}(\\bar Y) = \\left(1 - \\frac{n}{N}\\right)\\frac{\\sigma^2}{n}", "varianza del muestreo simple", "la referencia con que se comparan los otros dos diseños",
                     Fuente(9884, "104", 112, "mientras que la varianza de este estimador bajo un MASs es", "varianza del simple"), "s. n.", relacion="literal",
                     notacion="la obra la escribe para n conglomerados de M hogares, nM entrevistas: aquí n son las entrevistas, N los hogares, y n/N es la misma fracción"),
            Ecuacion("\\omega_{hi} = \\frac{N_h}{n_h} = \\frac{1}{P(\\delta_{hi}=1)}", "factor de expansión", "a cuántos hogares de su estrato representa cada entrevistado",
                     Fuente(9884, "66", 74, "Este se puede interpretar como el número de unidades en la población del estrato", "factor de expansión"), "s. n.", relacion="literal"),
            Ecuacion("deff(\\hat\\theta) = \\frac{V_c(\\hat\\theta)}{V_{MASs}(\\hat\\theta)}", "efecto de diseño", "por debajo de 1, el diseño gana al simple",
                     Fuente(9884, "66", 74, "Un diseño, por tanto, será más eficiente mientras su", "efecto de diseño"), "s. n.", relacion="literal"),
            Ecuacion("a_h = \\frac{N_h\\,S_h}{\\sum_{j=1}^{H} N_j\\,S_j}", "asignación de Neyman", "más muestra donde el estrato es mayor o más disperso; con desviaciones iguales es la proporcional, N_h/N",
                     Fuente(9884, "71", 79, "es decir, cuando los tamaños de muestra en cada estrato se toman de manera directa", "Neyman"), "s. n.", relacion="literal",
                     notacion="S_h es la desviación del estrato h; aquí se supone conocida, σ_h"),
            Ecuacion("\\sigma^2 = \\frac{(N_A-1)\\,\\sigma_A^2 + (N_B-1)\\,\\sigma_B^2 + \\frac{N_A N_B}{N}\\,(\\mu_A-\\mu_B)^2}{N-1}", "varianza de la población", "la de dentro de los estratos más la que hay entre sus medias",
                     Fuente(9884, "103", 111, "Sumando y restando en el término cuadrático la media", "descomposición"), "s. n.", relacion="algebra",
                     pasos="de SCT = SCC + SCE con los estratos como grupos: SCE = Σ(N_h − 1)σ_h² y SCC = ΣN_h(μ_h − μ)², que con dos estratos es (N_A N_B/N)(μ_A − μ_B)²; se divide entre N − 1"),
            Ecuacion("deff = \\frac{NM-1}{M(N-1)}\\,(1 + \\rho(M-1))", "efecto de diseño de los conglomerados", "entrevistar a vecinos parecidos informa menos que entrevistar a desconocidos",
                     Fuente(9884, "104", 112, "resulta que el efecto de diseño viene dado por", "conglomerados"), "s. n.", relacion="literal", notacion="aquí N es el número de conglomerados y M su tamaño: NM = 800")],
        derivacion=["\\bar Y = \\sum_h \\frac{N_h}{N}\\,\\bar Y_h \\quad \\Rightarrow \\quad E(\\bar Y) = \\sum_h \\frac{N_h}{N}\\,\\mu_h = \\mu",
                    "V(\\bar Y) = \\sum_h \\left(\\frac{N_h}{N}\\right)^2 V(\\bar Y_h), \\qquad V(\\bar Y_h) = \\left(1 - \\frac{n_h}{N_h}\\right)\\frac{\\sigma_h^2}{n_h}",
                    "\\min_{n_h} \\sum_h \\left(\\frac{N_h}{N}\\right)^2\\frac{\\sigma_h^2}{n_h} \\;\\; \\text{con } \\sum_h n_h = n \\quad \\Rightarrow \\quad n_h \\propto N_h\\,\\sigma_h",
                    "SCC = SCT\\,\\frac{1 + \\rho(M-1)}{M} \\quad \\Rightarrow \\quad \\frac{V_c}{V_{MAS}} = \\frac{NM-1}{M(N-1)}\\,(1+\\rho(M-1))"],
        intuicion="Estratificar quita del error lo que distingue a los estratos: si sus medias están lejos, la ganancia es grande. Los conglomerados hacen lo contrario: agrupan "
                  "vecinos que se parecen, y cada entrevista nueva repite en parte la anterior. Se usan porque abaratan el trabajo de campo.",
        equilibrio="La curva del estratificado tiene su mínimo en el reparto de Neyman; un reparto muy desigual puede ser peor que no estratificar.",
        limitaciones=["El reparto de Neyman exige conocer de antemano las desviaciones de los estratos.", "El sistemático, que es un conglomerado de una lista, puede ganar o perder según el orden de la lista.",
                      "Las etapas posteriores y los conglomerados desiguales no se modelan.", "La población es la del ejemplo 3.1 ampliada a 800 hogares; M y ρ son una calibración ilustrativa."],
        evolucion="El error del muestreo simple y el tamaño de muestra son e80; cuando algunos elegidos no contestan, el problema es otro (e79).",
        fuentes=[Fuente(9884, "67", 75, "por lo general a ser menores que 1 e indican la", "por qué gana el estratificado"),
                 Fuente(9884, "105", 113, "La principal ventaja de un muestreo sistemático es su sencillez de ejecución", "sistemático"),
                 Fuente(896, "297", 331, "el muestreo aleatorio estratificado los elementos de la población primero se dividen en", "estratos"),
                 Fuente(800, "21", 40, "after Neyman (1934)", "Neyman")],
        graficos=[FuenteGrafica("deriva", Fuente(9884, "64", 72, "es también un estimador insesgado de", "la varianza según el reparto"),
                                "(3.1)", "reparto de la muestra en el horizontal y varianza del estimador en el vertical",
                                "la curva es la varianza del estratificado con n_A = a·n (la poblacional que estima la ecuación 3.1); las rectas, la del muestreo simple y la de los conglomerados, que no dependen del reparto",
                                busqueda=[9884, 800, 896, 716, 797])],
    ),
    escenarios=[
        Escenario("proporcional", "reparto proporcional (37,5% en A)", {"a": 37.5},
                  "Cada hogar pesa lo mismo, 10, y el efecto de diseño baja a 0,44: con reparto proporcional, estratificar quita del error la distancia entre las medias de los estratos.",
                  cadena=["a_h = N_h/N", "pesos iguales", "el error ya no incluye la distancia entre medias", "deff < 1"],
                  fuente=Fuente(9884, "71", 79, "los tamaños de muestra en cada estrato se toman proporcionalmente", "proporcional")),
        Escenario("desviaciones_distintas", "un estrato mucho más disperso (σ_A = 9, σ_B = 2)", {"sa": 9.0, "sb": 2.0},
                  "El óptimo de Neyman se va a 73% en A: conviene entrevistar más donde hay más variedad, aunque el estrato sea menor.",
                  cadena=["↑σ_A, ↓σ_B", "A aporta casi todo el error", "Neyman pasa a 73% en A", "cada hogar de B pesa más"],
                  fuente=Fuente(9884, "71", 79, "es decir, cuando los tamaños de muestra en cada estrato se toman de manera directa", "Neyman")),
        Escenario("estratos_iguales", "estratos con la misma media", {"dif": 0.0},
                  "Si las medias no difieren, estratificar no quita nada del error; con un reparto que no es el óptimo incluso se pierde algo.",
                  cadena=["medias iguales", "toda la variación está dentro", "nada que eliminar", "deff cercano a 1"],
                  fuente=Fuente(9884, "67", 75, "ción logra bien separar a los estratos en grupos relativamente homogéneos", "cuándo gana")),
        Escenario("vecinos_parecidos", "conglomerados más homogéneos (ρ = 0,3)", {"rho": 0.3},
                  "Con diez hogares por manzana y ρ = 0,3 el efecto de diseño es 3,7: 80 entrevistas informan como unas 21 independientes.",
                  cadena=["↑ρ", "los vecinos repiten información", "1 + ρ(M − 1) pasa de 1,9 a 3,7", "↑ varianza"],
                  fuente=Fuente(9884, "104", 112, "los elementos al interior de los conglomerados tienden a ser", "vecinos parecidos")),
    ],
    verificaciones=[
        Verificacion("ejemplo 3.1 de Valdivieso: deff 0,482", _v_ejemplo),
        Verificacion("todas las muestras posibles de ocho domicilios", _v_enumeracion),
        Verificacion("el reparto de Neyman es el mínimo", _v_neyman),
        Verificacion("ejemplo 3.2: reparto con costos", _v_mendenhall),
        Verificacion("conglomerados: fórmula, sumas de cuadrados y simulación", _v_conglomerados),
        Verificacion("factores de expansión", _v_expansion),
        Verificacion("el sistemático, según el orden de la lista", _v_sistematico),
    ],
)
