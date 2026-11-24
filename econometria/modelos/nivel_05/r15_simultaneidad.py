"""simuladores/econometria/modelos/nivel_05/r15_simultaneidad.py — simultaneidad oferta-demanda e identificación (sección V).

Mercado en desviaciones de su equilibrio medio (precio 10, cantidad 10):
  demanda  q = −α·p + ε_d        oferta  q = β·p + δ·z + ε_s        (z: precio de un insumo, observable y exógeno; δ ≤ 0)
  forma reducida  p = (ε_d − ε_s − δz)/(α + β)
Cada dato es un equilibrio. La regresión de q sobre p no estima ni la demanda ni la oferta, sino una mezcla:
  plim b = β·w − α·(1 − w),   w = σ_d²/(σ_d² + σ_s² + δ²)
Lo que desplaza la oferta y no la demanda (z) identifica la demanda: b_VI = Cov(z, q)/Cov(z, p) → −α.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS, _C, _NMAX = 2500, 10.0, 150


def _mercado(p, reps, semilla):
    """(p, q, z) en desviaciones del equilibrio medio, (réplicas × n)."""
    n = int(round(p["n"]))
    z, ed, es = np.random.default_rng(semilla).standard_normal((3, reps, n))
    ed, es = p["sd"] * ed, p["ss"] * es
    precio = (ed - es - p["delta"] * z) / (p["alfa"] + p["beta"])
    return precio, -p["alfa"] * precio + ed, z


@lru_cache(maxsize=32)
def _simular(clave, reps=_REPS, semilla=_mc.SEMILLA + 16):
    """(MCO, VI, F de primera etapa) por réplica; `clave` son los parámetros como tupla ordenada."""
    precio, q, z = _mercado(dict(clave), reps, semilla)
    n = precio.shape[1]
    precio, q, z = (v - v.mean(axis=1, keepdims=True) for v in (precio, q, z))
    s = lambda a, b: np.einsum("ij,ij->i", a, b)  # noqa: E731
    spp, szp, szz = s(precio, precio), s(z, precio), s(z, z)
    f = szp ** 2 / szz / ((spp - szp ** 2 / szz) / (n - 2))
    return s(precio, q) / spp, s(z, q) / szp, f


def _sim(p):
    return _simular(tuple(sorted(p.items())))


def _teoria(p):
    """(w, plim de MCO)."""
    w = p["sd"] ** 2 / (p["sd"] ** 2 + p["ss"] ** 2 + p["delta"] ** 2)
    return w, p["beta"] * w - p["alfa"] * (1 - w)


def _resultados(p):
    mco, vi, f = _sim(p)
    w, plim = _teoria(p)
    return {"pendiente verdadera de la demanda (−α)": -p["alfa"], "plim de MCO": plim, "media de MCO": float(mco.mean()),
            "peso de la oferta en MCO (w)": w, "mediana de VI": float(np.median(vi)),
            "rango intercuartílico de VI": float(np.subtract(*np.percentile(vi, [75, 25]))),
            "MCO con signo de oferta (%)": 100 * float(np.mean(mco > 0)), "F de la primera etapa (mediana)": float(np.median(f))}


def _recta(pend, p_lim, q_lim):
    """Puntos (cantidad, precio) de q = 10 + pend·(p − 10) dentro del recuadro de los datos."""
    pr = np.linspace(p_lim[0], p_lim[1], 400)
    q = _C + pend * (pr - _C)
    ok = (q >= q_lim[0]) & (q <= q_lim[1])
    if ok.sum() < 2:
        ok = np.argsort(np.abs(q - _C))[:2]
    return q[ok], pr[ok]


def _curvas(p):
    precio, q, z = _mercado(p, 1, _mc.SEMILLA + 17)
    pr, qu = _C + precio[0], _C + q[0]
    mco, vi, f = _sim(p)
    w, plim = _teoria(p)
    dp, dq = 1.1 * max(np.abs(pr - _C).max(), 1e-6), 1.1 * max(np.abs(qu - _C).max(), 1e-6)
    lim = ((_C - dp, _C + dp), (_C - dq, _C + dq))
    return {"lineas": {"demanda": (*_recta(-p["alfa"], *lim), config.AZUL2),
                       "oferta ($z = 0$)": (*_recta(p["beta"], *lim), config.VERDE),
                       "MCO de $q$ sobre $p$ (en el límite)": (*_recta(plim, *lim), config.ROJO)},
            "equilibrio": (_C, _C),
            "puntos": [(float(a), float(c), "") for a, c in zip(qu, pr)],      # los equilibrios observados
            "anotacion": (f"pendiente $dq/dp$: demanda {-p['alfa']:.2f}, oferta {p['beta']:.2f}\n"
                          f"MCO {mco.mean():.2f}  (límite {plim:.2f}; peso de la oferta {w:.2f})\n"
                          f"VI con $z$: mediana {np.median(vi):.2f};  F de primera etapa {np.median(f):.1f}")}


def _ecuaciones_calibradas(p):
    w, plim = _teoria(p)
    s = p["alfa"] + p["beta"]
    czp, czq = -p["delta"] / s, p["alfa"] * p["delta"] / s
    vi = (f"\\frac{{\\mathrm{{Cov}}(z,q)}}{{\\mathrm{{Cov}}(z,p)}} = \\frac{{{czq:.3f}}}{{{czp:.3f}}} = {-p['alfa']:.2f}" if abs(p["delta"]) > 1e-9
          else "\\mathrm{Cov}(z,p) = 0: \\; \\mathrm{la\\ demanda\\ no\\ se\\ identifica}")
    return [f"q = {-p['alfa']:.2f}\\,p + \\varepsilon_d, \\quad q = {p['beta']:.2f}\\,p + {p['delta']:.2f}\\,z + \\varepsilon_s",
            f"w = \\frac{{{p['sd'] ** 2:.2f}}}{{{p['sd'] ** 2:.2f} + {p['ss'] ** 2:.2f} + {p['delta'] ** 2:.2f}}} = {w:.3f}",
            f"\\mathrm{{plim}}\\, b = {p['beta']:.2f} \\times {w:.3f} - {p['alfa']:.2f} \\times {1 - w:.3f} = {plim:.3f}", vi]


_P0 = {"alfa": 1.0, "beta": 1.0, "sd": 1.0, "ss": 0.5, "delta": -0.7, "n": 100.0}


def _v_plim():
    peor, det = 0.0, []
    for cambios in ({}, {"sd": 0.3}, {"sd": 3.0}, {"beta": 0.2, "ss": 1.5}):
        p = dict(_P0, n=2000.0, **cambios)
        mco = _simular(tuple(sorted(p.items())), 400, 161)[0]
        plim = _teoria(p)[1]
        peor = max(peor, abs(mco.mean() - plim) / (mco.std() / 20))
        det.append(f"{mco.mean():+.3f}/{plim:+.3f}")
    return peor < 4, "media/plim: " + ", ".join(det) + f" (máximo {peor:.1f} errores estándar)"


def _v_vi():
    """VI consistente con desviación asintótica σ_d/(√n·|π₁|), π₁ = δ/(α + β)."""
    p = dict(_P0, n=1500.0)
    vi = _simular(tuple(sorted(p.items())), 800, 162)[1]
    teo = 1.0 / (np.sqrt(1500) * 0.7 / 2)
    return abs(vi.mean() + 1) < 4 * vi.std() / np.sqrt(800) + 0.005 and abs(vi.std() / teo - 1) < 4 / np.sqrt(1600) + 0.02, \
        f"media {vi.mean():.4f} (−α = −1); desviación {vi.std():.4f} (asintótica {teo:.4f})"


def _v_indirectos():
    """Mínimos cuadrados indirectos: el cociente de los coeficientes de la forma reducida es exactamente VI."""
    precio, q, z = (v[0] for v in _mercado(_P0, 1, 163))
    X = np.column_stack([np.ones_like(z), z])
    pi_p, pi_q = np.linalg.solve(X.T @ X, X.T @ precio)[1], np.linalg.solve(X.T @ X, X.T @ q)[1]
    zc = z - z.mean()
    vi = float(zc @ q / (zc @ precio))
    xh = X @ np.linalg.solve(X.T @ X, X.T @ precio)
    X2 = np.column_stack([np.ones_like(z), xh])
    dos = np.linalg.solve(X2.T @ X2, X2.T @ q)[1]
    return abs(pi_q / pi_p - vi) < 1e-10 and abs(dos - vi) < 1e-10, f"π_q/π_p = {pi_q / pi_p:.6f} = VI {vi:.6f} = dos etapas {dos:.6f}"


def _v_traza():
    """Si solo se mueve la oferta (σ_d = 0) los equilibrios caen sobre la demanda y MCO la recupera sin error."""
    precio, q, z = (v[0] for v in _mercado(dict(_P0, sd=0.0), 1, 164))
    pc, qc = precio - precio.mean(), q - q.mean()
    b = float(pc @ qc / (pc @ pc))
    eq = np.abs(q - (_P0["beta"] * precio)).max() > 0.1
    return abs(b + 1) < 1e-12 and eq, f"MCO = {b:.12f} = −α; los puntos no están sobre la oferta"


def _v_no_identificada():
    """Con δ = 0 no hay instrumento: la mediana de VI va al límite de MCO y su dispersión no baja con n."""
    ric, med = [], []
    for n in (100.0, 1600.0):
        p = dict(_P0, delta=0.0, n=n)
        mco, vi, _f = _simular(tuple(sorted(p.items())), 2000 if n < 200 else 800, 165)
        ric.append(float(np.subtract(*np.percentile(vi, [75, 25]))))
        med.append(float(np.median(vi)))
    plim = _teoria(dict(_P0, delta=0.0))[1]
    tol = 4 * 1.25 * ric[0] / 1.349 / np.sqrt(800)                   # error estándar de una mediana: 1,25·σ/√R (aprox.)
    return max(abs(m - plim) for m in med) < tol + 0.05 and ric[1] > 0.7 * ric[0], \
        f"mediana de VI {med[0]:.2f} y {med[1]:.2f} (límite de MCO {plim:.2f}); RIC {ric[0]:.2f} con n = 100 y {ric[1]:.2f} con n = 1600"


MODELO = Modelo(
    id="r15", nivel=5, nombre="Simultaneidad de oferta y demanda: qué identifica la demanda",
    xlabel="Cantidad ($q$)", ylabel="Precio ($p$)",
    parametros=[
        Parametro("alfa", _P0["alfa"], 0.2, 2, 0.1, "Pendiente de la demanda α", grupo="curvas", unidad="cantidad por S/",
                  definicion="cuánto baja la cantidad demandada por cada unidad más de precio"),
        Parametro("beta", _P0["beta"], 0, 2, 0.1, "Pendiente de la oferta β", grupo="curvas", unidad="cantidad por S/",
                  definicion="cuánto sube la cantidad ofrecida por cada unidad más de precio"),
        Parametro("sd", _P0["sd"], 0.1, 3, 0.1, "Choques de demanda σ_d", grupo="qué se mueve", unidad="cantidad",
                  definicion="desviación de los desplazamientos no observados de la demanda"),
        Parametro("ss", _P0["ss"], 0.1, 3, 0.1, "Choques de oferta σ_s", grupo="qué se mueve", unidad="cantidad",
                  definicion="desviación de los desplazamientos no observados de la oferta"),
        Parametro("delta", _P0["delta"], -2, 0, 0.1, "Efecto de z en la oferta δ", grupo="qué se mueve", unidad="cantidad",
                  definicion="cuánto mueve la oferta una desviación del precio del insumo z (la reduce); con 0 no hay instrumento"),
        Parametro("n", _P0["n"], 30, _NMAX, 10, "Equilibrios observados n", grupo="muestra", unidad="observaciones",
                  definicion="pares de precio y cantidad de equilibrio que se observan"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si cada precio y cantidad observados son el cruce de dos curvas que se mueven, ¿qué recta estima una "
                 "regresión de cantidad sobre precio?",
        contexto="La figura de este modelo, los equilibrios que no son ni la demanda ni la oferta, la adapta Greene de "
                 "Working (1927). Philip Wright (1928), que buscaba las elasticidades de la mantequilla y del aceite de "
                 "linaza, propuso el remedio: introducir «factores externos», variables que desplazan una curva y no la otra.",
        autores="Working (1927); P. G. Wright (1928); Haavelmo (1943) para las ecuaciones simultáneas.",
        supuestos=["Mercado en equilibrio en cada observación: oferta igual a demanda.",
                   "Choques de demanda, de oferta y z independientes entre sí; z con varianza 1.",
                   "z entra solo en la oferta (restricción de exclusión).",
                   "Curvas lineales y estables."],
        variables=[("p, q", "precio y cantidad — endógenas"), ("z", "desplazador observado de la oferta — exógeno"),
                   ("\\varepsilon_d, \\varepsilon_s", "choques no observados"),
                   ("\\alpha, \\beta, \\delta", "parámetros estructurales")],
        ecuaciones=[
            Ecuacion("q = \\alpha_1 p + \\beta_1 z_1 + u_1", "oferta",
                     "lo que los vendedores ofrecen; z₁, el precio de un insumo, solo está aquí",
                     Fuente(1208, "505", 529, "Write the system in equilibrium form"), "(16.15)", relacion="literal",
                     notacion="α₁ → β; β₁ → δ; z₁ → z; u₁ → ε_s"),
            Ecuacion("q = \\alpha_2 p + u_2", "demanda", "lo que los compradores piden a cada precio",
                     Fuente(1208, "505", 529, "The demand function contains no observed demand shifters"), "(16.16)", relacion="literal",
                     notacion="α₂ → −α; u₂ → ε_d"),
            Ecuacion("\\mathrm{plim}\\, b_1 = \\beta_1 + \\frac{\\mathrm{Cov}(x_1,u)}{\\mathrm{Var}(x_1)}", "inconsistencia de MCO",
                     "aquí x₁ es el precio y Cov(p, ε_d) no es cero",
                     Fuente(1208, "151", 175, "the numerator and denominator converge in probability to the population quantities"), "(5.3)", relacion="literal",
                     notacion="β̂₁ → b; β₁ → −α"),
            Ecuacion("\\beta_1 = \\frac{\\mathrm{Cov}(z,y)}{\\mathrm{Cov}(z,x)}", "identificación con un instrumento",
                     "los movimientos de p que vienen de z recorren la demanda",
                     Fuente(1208, "465", 489, "is the population covariance between z and y divided by"), "(15.9)", relacion="literal",
                     notacion="y → q; x → p; β₁ → −α"),
        ],
        derivacion=["-\\alpha p + \\varepsilon_d = \\beta p + \\delta z + \\varepsilon_s \\;\\Rightarrow\\; p = \\frac{\\varepsilon_d - \\varepsilon_s - \\delta z}{\\alpha + \\beta}",
                    "\\mathrm{Cov}(p, \\varepsilon_d) = \\frac{\\sigma_d^2}{\\alpha + \\beta} > 0",
                    "\\mathrm{Var}(p) = \\frac{\\sigma_d^2 + \\sigma_s^2 + \\delta^2}{(\\alpha+\\beta)^2}",
                    "\\mathrm{plim}\\, b = -\\alpha + (\\alpha + \\beta)\\,w, \\quad w = \\frac{\\sigma_d^2}{\\sigma_d^2+\\sigma_s^2+\\delta^2}",
                    "\\mathrm{plim}\\, b = \\beta w - \\alpha(1 - w)",
                    "\\mathrm{Cov}(z,q) = -\\alpha\\,\\mathrm{Cov}(z,p) + \\mathrm{Cov}(z,\\varepsilon_d), \\quad \\mathrm{Cov}(z,\\varepsilon_d) = 0"],
        intuicion="Los puntos no están sobre ninguna curva: son cruces. Si sobre todo se mueve la oferta, dibujan la demanda; "
                  "si se mueve sobre todo la demanda, dibujan la oferta; si ambas, una nube cuya recta no es nada. Un mal "
                  "año de cosecha o un insumo caro mueve la oferta sin tocar los gustos: esos cambios sí trazan la demanda.",
        equilibrio="La ecuación de demanda está identificada si y solo si δ ≠ 0. La de oferta no lo está nunca aquí: "
                   "ninguna variable observada desplaza la demanda.",
        limitaciones=["Si z también afecta a la demanda (o se correlaciona con sus choques), VI deja de ser consistente (r16).",
                      "Con δ pequeño el instrumento es débil y VI se comporta mal (r17).",
                      "Con expectativas, inventarios o racionamiento los datos no son cruces de las dos curvas.",
                      "Se supone un mercado competitivo lineal; calibración ilustrativa."],
        evolucion="Es la endogeneidad de r04 con nombre económico. Su solución general es VI y mínimos cuadrados en dos "
                  "etapas (r16). El mercado competitivo está en microeconomía (u02).",
        fuentes=[Fuente(955, "316", 358, "The price elasticity of demand cannot be consistently estimated by least squares",
                        "forma reducida (10-41) y covarianza del precio con el choque"),
                 Fuente(1208, "505", 529, "It turns out that the demand equation, (16.16), is identified, but the supply equation",
                        "qué ecuación se identifica y por qué"),
                 Fuente(319, "307", 342, "encontrar una tercera variable que desplazara la oferta pero dejara sin desplazar la demanda",
                        "la idea de Wright"),
                 Fuente(319, "306", 341, "El apéndice ofrece dos deducciones del", "Wright (1928): factores externos, mantequilla y aceite de linaza"),
                 Fuente(955, "326", 368, "which has been adapted to produce Figure 8.1", "la figura viene de Working (1927)"),
                 Fuente(1208, "504", 528, "we say that OLS suffers from simultaneity bias",
                        "sesgo de simultaneidad")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(955, "229", 271, "The market equilibria in Figure 8.1a are scattered about"), "Figure 8.1",
                          "cantidad en el horizontal, precio en el vertical",
                          "los paneles a a c: los equilibrios observados, la demanda y la oferta (en su posición media) y "
                          "la recta de MCO de cantidad sobre precio, que no es ninguna de las dos. El escenario con σ_d "
                          "pequeña es la figura 12.1 c de Stock y Watson"),
        ],
    ),
    escenarios=[
        Escenario("se_mueve_la_oferta", "la demanda casi no se mueve (σ_d = 0,2)", {"sd": 0.2},
                  "Si se desplaza la oferta y la demanda queda quieta, los equilibrios dibujan la demanda: MCO casi"
                  " la recupera (−0,90 frente a −1) sin instrumento.",
                  cadena=["↓σ_d", "los cruces recorren la demanda", "w cerca de 0", "plim de MCO cerca de −α"],
                  fuente=Fuente(319, "307", 342, "cantidades dibujan la curva de demanda")),
        Escenario("se_mueve_la_demanda", "choques de demanda grandes (σ_d = 3)", {"sd": 3.0},
                  "La nube se alinea con la oferta y MCO da una pendiente positiva (0,85): una mezcla de las dos curvas "
                  "que no es la demanda.",
                  cadena=["↑σ_d", "los cruces recorren la oferta", "w cerca de 1", "plim de MCO cerca de β"],
                  fuente=Fuente(955, "315", 357, "will compute an ambiguous mixture of the supply and demand functions")),
        Escenario("sin_instrumento", "z no afecta a la oferta (δ = 0)", {"delta": 0.0},
                  "La demanda deja de estar identificada: no hay factor observado que desplace la oferta, VI divide"
                  " entre una covarianza que es puro ruido y su mediana se va al límite de MCO (0,6).",
                  cadena=["δ = 0", "Cov(z, p) = 0", "F de primera etapa sin señal (mediana 0,45)", "VI sin sentido"],
                  fuente=Fuente(955, "317", 359, "without some further assumptions, the sample contains no other information")),
    ],
    verificaciones=[
        Verificacion("plim de MCO = βw − α(1 − w)", _v_plim),
        Verificacion("VI consistente y con su desviación asintótica", _v_vi),
        Verificacion("mínimos cuadrados indirectos = VI = dos etapas", _v_indirectos),
        Verificacion("si solo se mueve la oferta, los datos trazan la demanda", _v_traza),
        Verificacion("sin instrumento la demanda no se identifica", _v_no_identificada),
    ],
)
