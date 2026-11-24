"""simuladores/estadistica/modelos/nivel_06/e79_no_respuesta.py — sesgo de selección y no respuesta (sección VI).

De los elegidos solo contestan algunos (Valdivieso, sección 5.1.1; Fuller, sección 5.1):
  sesgo de la media de quienes responden = (N_m/N)(μ_r − μ_m)
  ponderando por celdas   ȳ = Σ_g W_g ȳ_{r,g}, que equivale a pesos ω = ω⁰/φ_g;   su sesgo = Σ_g W_g (1 − φ_g)(μ_{r,g} − μ_{m,g})
Hay dos celdas (una variable auxiliar que se conoce para todos). `dif` separa las celdas (MAR); `d` separa, dentro de cada celda,
a quienes responden de quienes no (no respuesta no ignorable), y eso ninguna ponderación lo ve.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_MU0 = 50.0                                                        # media de la celda 0 (toda, respondan o no)


def _poblacion(p):
    """dict con pesos W, tasas φ, medias de las celdas y de quienes responden y no en cada una."""
    W = np.array([1 - p["w1"] / 100, p["w1"] / 100])
    f = np.array([p["phi0"], p["phi1"]]) / 100
    m = np.array([_MU0, _MU0 + p["dif"]])
    return {"W": W, "f": f, "m": m, "mr": m + (1 - f) * p["d"], "mm": m - f * p["d"], "mu": float(W @ m)}


def _estimadores(p):
    """(media, error estándar) de: todos contestan, solo quienes responden, ponderando por celdas."""
    q, n, s2 = _poblacion(p), float(round(p["n"])), p["sigma"] ** 2
    W, f, m, mr = q["W"], q["f"], q["m"], q["mr"]
    s2t = s2 + f * (1 - f) * p["d"] ** 2                           # dentro de la celda: entre quienes responden y quienes no
    v_todos = float(W @ (s2t + (m - q["mu"]) ** 2)) / n
    wr = W * f / float(W @ f)                                      # composición de quienes responden
    media_r = float(wr @ mr)
    v_r = float(wr @ (s2 + (mr - media_r) ** 2)) / (n * float(W @ f))
    media_p = float(W @ mr)
    v_p = float(np.sum(W ** 2 * s2 / (n * W * f))) + float(W @ (mr - media_p) ** 2) / n
    return (q["mu"], math.sqrt(v_todos)), (media_r, math.sqrt(v_r)), (media_p, math.sqrt(v_p))


def _resultados(p):
    q = _poblacion(p)
    todos, resp, pond = _estimadores(p)
    z = 1.959963984540054
    cubre = lambda e: D.cdf_normal(z - (e[0] - q["mu"]) / e[1]) - D.cdf_normal(-z - (e[0] - q["mu"]) / e[1])
    return {"media de la población": q["mu"], "tasa de respuesta": float(q["W"] @ q["f"]), "media de quienes responden": resp[0],
            "sesgo de quienes responden": resp[0] - q["mu"], "sesgo ponderando por celdas": pond[0] - q["mu"],
            "error estándar de quienes responden": resp[1], "error estándar ponderando": pond[1],
            "cobertura real del intervalo de 95% (responden)": cubre(resp), "cobertura real del intervalo de 95% (ponderado)": cubre(pond)}


def _curvas(p):
    q, r = _poblacion(p), _resultados(p)
    e = _estimadores(p)
    lo = min(m - 4 * s for m, s in e)
    hi = max(m + 4 * s for m, s in e)
    x = np.linspace(lo, hi, 500)
    alto = max(float(D.normal(0.0, 0.0, s)) for _m, s in e)
    return {"lineas": {"si contestaran todos": (x, D.normal(x, *e[0]), config.GRIS), "solo quienes responden": (x, D.normal(x, *e[1]), config.ROJO),
                       "ponderando por celdas": (x, D.normal(x, *e[2]), config.AZUL2),
                       "media de la población": (np.array([q["mu"], q["mu"]]), np.array([0.0, 1.06 * alto]), config.DORADO)},
            "anotacion": (f"responde el {100 * r['tasa de respuesta']:.0f}%;  sesgo {r['sesgo de quienes responden']:+.2f}\n"
                          f"ponderando por celdas: sesgo {r['sesgo ponderando por celdas']:+.2f}\n"
                          f"el intervalo de 95% cubre {100 * r['cobertura real del intervalo de 95% (responden)']:.0f}% y {100 * r['cobertura real del intervalo de 95% (ponderado)']:.0f}%")}


def _ecuaciones_calibradas(p):
    q, r = _poblacion(p), _resultados(p)
    W, f = q["W"], q["f"]
    nr = float(W @ f)
    mr, mm = float(W * f @ q["mr"]) / nr, float(W * (1 - f) @ q["mm"]) / max(1 - nr, 1e-12)
    return [f"\\frac{{N_m}}{{N}}\\,(\\mu_r - \\mu_m) = {1 - nr:.3f}\\,({mr:.2f} - {mm:.2f}) = {r['sesgo de quienes responden']:.3f}",
            f"\\omega = \\frac{{\\omega^0}}{{\\phi_g}}: \\quad \\frac{{1}}{{{f[0]:g}}} = {1 / f[0]:.2f}, \\quad \\frac{{1}}{{{f[1]:g}}} = {1 / f[1]:.2f}",
            f"\\sum_g W_g\\,\\bar y_{{r,g}}: \\quad {W[0]:.2f} \\times {q['mr'][0]:.2f} + {W[1]:.2f} \\times {q['mr'][1]:.2f} = {float(W @ q['mr']):.3f} \\quad (\\mu = {q['mu']:.2f})"]


_P0 = {"w1": 40.0, "phi0": 80.0, "phi1": 30.0, "dif": 10.0, "d": 0.0, "n": 400.0, "sigma": 12.0}


def _v_identidad():
    """El sesgo por la fórmula (N_m/N)(μ_r − μ_m) frente a la media de quienes responden menos la de todos."""
    g, peor = np.random.default_rng(79), 0.0
    for _ in range(200):
        p = {"w1": g.uniform(10, 90), "phi0": g.uniform(10, 95), "phi1": g.uniform(10, 95), "dif": g.uniform(-20, 20), "d": g.uniform(-15, 15), "n": 400, "sigma": 12}
        q = _poblacion(p)
        W, f = q["W"], q["f"]
        nr = float(W @ f)
        mr, mm = float(W * f @ q["mr"]) / nr, float(W * (1 - f) @ q["mm"]) / (1 - nr)
        peor = max(peor, abs(nr * mr + (1 - nr) * mm - q["mu"]), abs((1 - nr) * (mr - mm) - _resultados(p)["sesgo de quienes responden"]))
    return peor < 1e-10, f"200 poblaciones: la media total es la mezcla y el sesgo es el de la fórmula (error {peor:.0e})"


def _v_simulacion():
    """Muestras de una población finita con respuesta al azar por celda: medias y errores estándar de los tres estimadores."""
    g, reps, n = np.random.default_rng(156), 6000, 400
    p = dict(_P0, d=4.0)
    q = _poblacion(p)
    x = (g.random((reps, n)) < q["W"][1]).astype(int)
    resp = g.random((reps, n)) < q["f"][x]
    y = np.where(resp, q["mr"][x], q["mm"][x]) + p["sigma"] * g.standard_normal((reps, n))
    t1 = y.mean(1)
    t2 = (y * resp).sum(1) / resp.sum(1)
    # ponderando: cada celda recibe la parte de la MUESTRA que le toca (los pesos 1/φ estimados)
    t3 = np.zeros(reps)
    for c in (0, 1):
        en = x == c
        t3 += en.mean(1) * (y * (en & resp)).sum(1) / np.maximum((en & resp).sum(1), 1)
    e = _estimadores(p)
    peor = max(abs(t.mean() - m) / (s / math.sqrt(reps)) for t, (m, s) in zip((t1, t2, t3), e))
    razon = [float(t.std() / s) for t, (_m, s) in zip((t1, t2, t3), e)]
    return peor < 4 and max(abs(r - 1) for r in razon) < 0.04, \
        f"medias {t1.mean():.2f}, {t2.mean():.2f} y {t3.mean():.2f} (teoría {e[0][0]:.2f}, {e[1][0]:.2f} y {e[2][0]:.2f}); errores estándar con razón {', '.join(f'{r:.2f}' for r in razon)}"


def _v_pesos():
    """El total con pesos 1/(πφ) es insesgado: media sobre muchas muestras y respuestas de una población fija."""
    g, N, reps = np.random.default_rng(157), 300, 20000
    x = (np.arange(N) < 120).astype(int)
    y = 50 + 10 * x + g.normal(0, 12, N)
    f, pi = np.array([0.8, 0.3])[x], 0.4
    sel = (g.random((reps, N)) < pi) & (g.random((reps, N)) < f)
    t = (sel * (y / (pi * f))).sum(1)
    ingenuo = (sel * (y / pi)).sum(1) / 0.6                        # corrige solo por la tasa media de respuesta
    ee = t.std() / math.sqrt(reps)
    return abs(t.mean() - y.sum()) < 4 * ee and abs(ingenuo.mean() - y.sum()) > 10 * ingenuo.std() / math.sqrt(reps), \
        f"total {y.sum():.0f}: con pesos por celda {t.mean():.0f} (error estándar {ee:.0f}); con un solo factor, {ingenuo.mean():.0f}"


def _v_casos():
    """MCAR: sin sesgo. MAR: la ponderación lo quita. No ignorable: queda Σ W_g(1−φ_g)·d."""
    mcar = _resultados(dict(_P0, phi0=50.0, phi1=50.0))
    mar = _resultados(_P0)
    ninr = _resultados(dict(_P0, d=5.0))
    q = 0.6 * 0.2 * 5 + 0.4 * 0.7 * 5
    ok = abs(mcar["sesgo de quienes responden"]) < 1e-12 and abs(mar["sesgo ponderando por celdas"]) < 1e-12 and abs(mar["sesgo de quienes responden"]) > 1
    return ok and abs(ninr["sesgo ponderando por celdas"] - q) < 1e-12, \
        f"sesgos: MCAR 0; MAR {mar['sesgo de quienes responden']:.2f} que se queda en 0; no ignorable {ninr['sesgo de quienes responden']:.2f} que se queda en {ninr['sesgo ponderando por celdas']:.2f}"


def _v_mas_muestra():
    """Más muestra no arregla el sesgo: la cobertura del intervalo se hunde al crecer n."""
    c = [_resultados(dict(_P0, n=n))["cobertura real del intervalo de 95% (responden)"] for n in (50, 200, 1000, 5000)]
    return all(a > b for a, b in zip(c, c[1:])) and c[-1] < 0.01, "cobertura con n = 50, 200, 1000 y 5000: " + ", ".join(f"{100 * v:.1f}%" for v in c)


MODELO = Modelo(
    id="e79", nivel=6, nombre="No respuesta y sesgo de selección",
    xlabel="Estimación de la media", ylabel="Densidad",
    parametros=[
        Parametro("w1", _P0["w1"], 10, 90, 5, "Peso de la celda 1", grupo="población", unidad="%", definicion="parte de la población que está en la celda 1 (la otra, en la celda 0)"),
        Parametro("dif", _P0["dif"], -20, 20, 1, "Distancia entre las medias de las celdas", grupo="población", unidad="puntos", definicion="media de la celda 1 menos la de la celda 0, que es 50"),
        Parametro("sigma", _P0["sigma"], 4, 25, 1, "Desviación dentro de la celda", grupo="población", unidad="puntos", definicion="desviación de la variable entre quienes responden (y entre quienes no) de una celda"),
        Parametro("phi0", _P0["phi0"], 10, 100, 5, "Tasa de respuesta en la celda 0", grupo="respuesta", unidad="%", definicion="probabilidad de que conteste un elegido de la celda 0"),
        Parametro("phi1", _P0["phi1"], 10, 100, 5, "Tasa de respuesta en la celda 1", grupo="respuesta", unidad="%", definicion="probabilidad de que conteste un elegido de la celda 1"),
        Parametro("d", _P0["d"], -15, 15, 1, "Diferencia entre quienes responden y quienes no", grupo="respuesta", unidad="puntos", definicion="dentro de una misma celda, media de los que responden menos media de los que no"),
        Parametro("n", _P0["n"], 50, 5000, 50, "Elegidos n", grupo="respuesta", unidad="personas", definicion="personas seleccionadas al azar, contesten o no"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si solo contesta una parte de los elegidos, ¿cuándo engaña la media de los que contestan, y qué puede arreglarse después?",
        contexto="Aun con una muestra sacada al azar, unos no están en el marco, otros no se encuentran y otros se niegan. Si los que faltan se parecen a los demás, solo se pierde "
                 "precisión; si no, la media de los que quedan apunta a otro sitio. La misma cuenta vale para quien nunca pudo ser elegido.",
        autores="La clasificación de la no respuesta es de Little y Rubin, según Valdivieso (p. 148).",
        supuestos=["Los elegidos son una muestra al azar de una población grande.", "La celda de cada elegido se conoce, conteste o no.", "Dentro de una celda todos tienen la misma probabilidad de contestar.",
                   "La distribución de cada estimador se aproxima por una normal."],
        variables=[("μ, μ_r, μ_m", "media de todos, de los que responden y de los que no"), ("φ_g, W_g", "tasa de respuesta y peso de la celda g — exógenas"), ("ω", "peso ajustado — endógena"),
                   ("n, dif, d", "muestra y población — exógenas")],
        ecuaciones=[
            Ecuacion("\\mu_r - \\mu = \\frac{N_m}{N}\\,(\\mu_r - \\mu_m)", "sesgo por no respuesta", "crece con la parte que no contesta y con lo distinta que es",
                     Fuente(9884, "148", 156, "que responden y a los que no en la encuesta sobre la variable", "sesgo"), "s. n.", relacion="literal"),
            Ecuacion("\\omega_k = \\frac{1}{\\pi_k\\,\\phi_k} = \\frac{\\omega_k^0}{\\phi_k}", "peso ajustado", "quien contesta representa también a los que no, en proporción",
                     Fuente(9884, "149", 157, "este estimador será insesgado si consideramos pesos iguales a", "peso ajustado"), "s. n.", relacion="literal"),
            Ecuacion("\\bar y = \\sum_{g=1}^{G} \\hat W_g\\,\\bar y_{r,g}", "media ponderada por celdas",
                     "la media de los que contestan en cada celda, con la parte de los elegidos que cayó en la celda (en promedio, su peso W_g en la población)",
                     Fuente(800, "283", 302, "every element in a cell has the same probability of responding", "estimador por celdas"), "(5.1.1)", relacion="literal",
                     notacion="x̄_{1π,g}, la fracción estimada de la población en la celda, es aquí Ŵ_g; ȳ_{2π,g}, la media de quienes responden en ella, ȳ_{r,g}"),
            Ecuacion("V(\\bar y) \\approx \\frac{1}{n}\\,\\sum_g W_g\\,(\\mu_{r,g} - \\mu_p)^2 + \\sum_g \\frac{W_g\\,\\sigma^2}{n\\,\\phi_g}, \\qquad \\mu_p = \\sum_g W_g\\,\\mu_{r,g}",
                     "varianza de la media ponderada", "lo que varía el reparto de los elegidos entre celdas y lo que varían las respuestas dentro de cada una",
                     Fuente(800, "217", 236, "the variance of the estimated total computed", "varianza en dos fases"), "(3.3.6)", relacion="algebra",
                     pasos="(3.3.6) suma la varianza del primer sorteo y la media de la varianza del segundo. Primero: con n elegidos al azar, la varianza de la suma de Ŵ_g·μ_{r,g} es la "
                           "varianza entre celdas dividida entre n. Segundo: la celda g reúne unas n·W_g·φ_g respuestas de varianza σ², y W_g²·σ²/(n·W_g·φ_g) = W_g·σ²/(n·φ_g). Con la misma "
                           "tasa en todas las celdas es (3.3.8)"),
            Ecuacion("V(\\bar Y) = \\frac{\\sigma_y^2}{n}, \\qquad V(\\bar Y_r) \\approx \\frac{\\sigma_r^2}{n\\,\\bar\\phi}, \\qquad \\bar\\phi = \\sum_g W_g\\,\\phi_g",
                     "varianza si contestan todos y si solo cuentan quienes responden", "la media de una muestra simple; con no respuesta quedan unos n·φ̄ datos",
                     Fuente(9884, "104", 112, "mientras que la varianza de este estimador bajo un MASs es", "varianza del muestreo simple"), "s. n.", relacion="algebra",
                     pasos="de la varianza del muestreo simple, (1 − n/N)·σ²/n, con una población grande (n/N casi 0); quienes responden son una muestra simple de los que responderían, con unos n·φ̄ datos. "
                           "σ_y² y σ_r² son la varianza dentro de los grupos más la que hay entre sus medias, como en SCT = SCC + SCE"),
            Ecuacion("E[\\bar y] - \\mu = \\sum_g W_g\\,(1-\\phi_g)\\,(\\mu_{r,g} - \\mu_{m,g})", "sesgo que queda tras ponderar", "lo que dentro de cada celda distingue a quienes responden de quienes no",
                     Fuente(9884, "148", 156, "medias de y para los que responden y no difieran más", "sesgo dentro de la celda"), "s. n.", relacion="algebra",
                     pasos="la fórmula del sesgo se aplica dentro de cada celda, donde N_m/N = 1 − φ_g, y se suman las celdas con su peso W_g")],
        derivacion=["\\mu = \\frac{N_r}{N}\\,\\mu_r + \\frac{N_m}{N}\\,\\mu_m \\quad \\Rightarrow \\quad \\mu_r - \\mu = \\frac{N_m}{N}\\,(\\mu_r - \\mu_m)",
                    "E\\left[\\sum_k \\omega_k\\,y_k\\,\\delta_k\\,R_k\\right] = \\sum_k \\omega_k\\,y_k\\,\\pi_k\\,\\phi_k = \\sum_k y_k \\quad \\text{si } \\omega_k = \\frac{1}{\\pi_k\\,\\phi_k}",
                    "\\mu_{r,g} - \\mu_g = (1-\\phi_g)\\,(\\mu_{r,g} - \\mu_{m,g})",
                    "\\sum_g W_g\\,\\mu_{r,g} - \\mu = \\sum_g W_g\\,(1-\\phi_g)\\,(\\mu_{r,g} - \\mu_{m,g})"],
        intuicion="Ponderar por celdas devuelve a cada grupo el peso que le toca: si los jóvenes contestan poco, cada joven que contesta vale por más. Funciona si, dentro del grupo, "
                  "los que contestan se parecen a los que no. Si contestan justo los que tienen algo que decir, ningún peso lo arregla.",
        equilibrio="Con tasas iguales (MCAR) no hay sesgo; con tasas distintas y celdas distintas lo hay y la ponderación lo quita (MAR); con d ≠ 0 queda un resto.",
        limitaciones=["Las tasas de respuesta se suponen conocidas; en la práctica se estiman.", "Que la no respuesta sea ignorable no se puede comprobar con los datos que hay.",
                      "Los pesos muy desiguales agrandan el error estándar.", "Las cifras de la población son una calibración ilustrativa: media 50 en la celda 0 y dos celdas."],
        evolucion="El error de muestreo, que sí baja con n, es e80; los pesos por diseño son e75. Cuando el que decide contestar lo hace por razones ligadas al resultado, la "
                  "corrección de Heckman modela esa decisión (econometria/r22).",
        fuentes=[Fuente(9884, "149", 157, "esta dependencia no puede ser removida con un modelamiento sobre las", "no ignorable"),
                 Fuente(726, "46", 70, "then discarding incomplete observations will reduce precision but not", "MCAR"),
                 Fuente(11085, "27", 27, "then it is unclear whether the results are representative of the entire", "no respuesta")],
        graficos=[FuenteGrafica("deriva", Fuente(9884, "148", 156, "medias de y para los que responden y no difieran más", "el corrimiento de la media"),
                                "s. n.", "valor del estimador en el horizontal y densidad en el vertical",
                                "tres normales: cada una centrada en la media de su estimador (la poblacional, la de quienes responden por la fórmula del sesgo y la ponderada por celdas) con su error estándar (la raíz de las varianzas de la ficha)",
                                busqueda=[9884, 800, 11085, 726, 896])],
    ),
    escenarios=[
        Escenario("al_azar", "contesta el mismo 60% en las dos celdas", {"phi0": 60.0, "phi1": 60.0},
                  "La no respuesta es completamente al azar: se pierden datos y con ellos precisión, pero la media de quienes responden no se mueve.",
                  cadena=["φ igual en todos", "μ_r = μ_m", "sesgo 0", "solo sube el error estándar"],
                  fuente=Fuente(726, "46", 70, "if the data are missing completely at", "MCAR")),
        Escenario("mas_muestra", "cinco mil elegidos en vez de cuatrocientos", {"n": 5000.0},
                  "El error estándar baja, el sesgo no: la curva se estrecha alrededor de un número equivocado y el intervalo de 95% deja de cubrir la media verdadera.",
                  cadena=["↑n", "↓ error estándar", "el sesgo no depende de n", "más seguridad en un valor errado"],
                  fuente=Fuente(9884, "148", 156, "mientras la proporción de no respuesta sea más grande", "de qué depende el sesgo")),
        Escenario("no_ignorable", "dentro de cada celda contestan los de valor más alto (d = 8)", {"d": 8.0},
                  "Ponderar corrige lo que distingue a las celdas, pero no lo que pasa dentro de ellas: la media ponderada queda 3,2 puntos por encima. La "
                  "media sin ponderar se desvía menos, 0,4, solo porque sus dos errores van en sentidos contrarios.",
                  cadena=["contestar depende de la variable", "μ_{r,g} ≠ μ_{m,g} en cada celda", "los pesos no lo ven", "queda sesgo"],
                  fuente=Fuente(9884, "149", 157, "depende de todas o algunas de las variables de interés", "no ignorable")),
    ],
    verificaciones=[
        Verificacion("la fórmula del sesgo en 200 poblaciones", _v_identidad),
        Verificacion("los tres estimadores por simulación", _v_simulacion),
        Verificacion("los pesos 1/(πφ) dan un total insesgado", _v_pesos),
        Verificacion("MCAR, MAR y no ignorable", _v_casos),
        Verificacion("más muestra no arregla el sesgo", _v_mas_muestra),
    ],
)
