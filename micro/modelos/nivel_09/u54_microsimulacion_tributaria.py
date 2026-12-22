"""simuladores/micro/modelos/nivel_09/u54_microsimulacion_tributaria.py — microsimulación de una reforma tributaria (sección IX).

Una población sintética de 2000 hogares con ingresos lognormales (ingreso medio 100). Se le aplica, hogar por hogar,
  el impuesto vigente:  T₀(y) = t₀·y                                           proporcional
  la reforma:           T₁(y) = t₁·(min(y, U) − E)⁺ + t₂·(y − max(U, E))⁺       tramo exento y dos tasas marginales
y se mide lo que cambia: recaudación, Gini del ingreso neto, progresividad (Kakwani, K = C_T − G_Y) y capacidad
redistributiva (Reynolds-Smolensky, RS = G_Y − G_{Y−T}). Es una microsimulación aritmética: los hogares no cambian su
conducta ante el impuesto. La curva de Lorenz y el Gini, sin impuestos, están en x12.
"""

from math import erf, sqrt
from statistics import NormalDist

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N = 2000
_Z = np.array([NormalDist().inv_cdf((i + 0.5) / _N) for i in range(_N)])       # cuantiles de la normal: población sin azar
_MEDIA = 100.0


def _ingresos(sigma, z=_Z):
    """Ingresos lognormales ordenados de menor a mayor, con media 100."""
    y = np.exp(sigma * z)
    return _MEDIA * y / y.mean()


def _gini(y):
    """Gini por la fórmula de trapecios bajo la curva de Lorenz, con los hogares ya ordenados y una observación por intervalo."""
    L = np.concatenate([[0.0], np.cumsum(y) / y.sum()])
    return float(1 - np.sum(L[1:] + L[:-1]) / len(y))


def _concentracion(t):
    """Igual que el Gini, pero acumulando el impuesto con los hogares ordenados por ingreso (no por impuesto)."""
    return _gini(t) if t.sum() > 0 else 0.0


def _reforma(y, p):
    E, U = p["exento"] * _MEDIA, p["umbral"] * _MEDIA
    return (p["t1"] / 100 * np.clip(np.minimum(y, U) - E, 0, None) + p["t2"] / 100 * np.clip(y - max(U, E), 0, None))


def _sistema(y, t):
    """Indicadores de un impuesto t aplicado a los ingresos y (ordenados)."""
    tasa = float(t.sum() / y.sum())
    gy, ct, gn = _gini(y), _concentracion(t), _gini(y - t)
    return {"tasa": tasa, "gini_neto": gn, "kakwani": ct - gy if tasa > 0 else 0.0, "rs": gy - gn + 0.0, "ct": ct}


def _simular(p):
    y = _ingresos(p["sigma"])
    t0, t1 = p["t0"] / 100 * y, _reforma(y, p)
    return y, t0, t1


def _resultados(p):
    y, t0, t1 = _simular(p)
    s0, s1 = _sistema(y, t0), _sistema(y, t1)
    return {"recaudación vigente (% del ingreso)": 100 * s0["tasa"], "recaudación con la reforma (% del ingreso)": 100 * s1["tasa"],
            "cambio de la recaudación (%)": 100 * (s1["tasa"] / s0["tasa"] - 1) if s0["tasa"] > 0 else 0.0,
            "Gini antes de impuestos": _gini(y), "Gini del ingreso neto, vigente": s0["gini_neto"],
            "Gini del ingreso neto, reforma": s1["gini_neto"],
            "progresividad de la reforma (Kakwani)": s1["kakwani"], "redistribución de la reforma (Reynolds-Smolensky)": s1["rs"],
            "hogares que pagan con la reforma (%)": 100 * float(np.mean(t1 > 0)),
            "hogares que pagan menos que hoy (%)": 100 * float(np.mean(t1 < t0 - 1e-12))}


def _lorenz(v):
    return np.concatenate([[0.0], 100 * np.cumsum(v) / v.sum()]) if v.sum() > 0 else np.zeros(len(v) + 1)


def _curvas(p):
    y, t0, t1 = _simular(p)
    r = _resultados(p)
    x = np.linspace(0, 100, _N + 1)
    lineas = {"igualdad perfecta": (np.array([0.0, 100.0]), np.array([0.0, 100.0]), config.GRIS),
              "Lorenz del ingreso": (x, _lorenz(y), config.AZUL2),
              "concentración del impuesto (reforma)": (x, _lorenz(t1), config.ROJO),
              "Lorenz del ingreso neto (reforma)": (x, _lorenz(y - t1), config.VERDE)}
    return {"lineas": lineas,
            "anotacion": (f"recaudación: {r['recaudación vigente (% del ingreso)']:.1f} % → {r['recaudación con la reforma (% del ingreso)']:.1f} % del ingreso\n"
                          f"Gini: {r['Gini antes de impuestos']:.3f} antes de impuestos; {r['Gini del ingreso neto, reforma']:.3f} neto con la reforma\n"
                          f"$K = {r['progresividad de la reforma (Kakwani)']:.3f}$;  $RS = {r['redistribución de la reforma (Reynolds-Smolensky)']:.4f}$")}


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    return [f"vigente: $T_0(y) = {p['t0'] / 100:.2f}\\,y$",
            f"reforma: exento hasta ${p['exento'] * _MEDIA:.0f}$; ${p['t1']:.0f}\\%$ hasta ${p['umbral'] * _MEDIA:.0f}$; ${p['t2']:.0f}\\%$ sobre el exceso",
            f"$G_Y = {r['Gini antes de impuestos']:.3f}$,  $G_{{Y-T}} = {r['Gini del ingreso neto, reforma']:.3f}$",
            f"$K = {r['progresividad de la reforma (Kakwani)']:.3f}$,  $RS = {r['redistribución de la reforma (Reynolds-Smolensky)']:.4f}$"]


_P0 = {"sigma": 0.8, "t0": 10.0, "exento": 0.5, "t1": 15.0, "umbral": 2.0, "t2": 30.0}


def _azar(rng):
    return {"sigma": rng.uniform(0.4, 1.2), "t0": rng.uniform(1, 30), "exento": rng.uniform(0, 3), "t1": rng.uniform(0, 40),
            "umbral": rng.uniform(1, 6), "t2": rng.uniform(1, 60)}


def _v_lognormal():
    """El Gini de la población sintética frente al de la lognormal exacta: G = 2Φ(σ/√2) − 1."""
    peor = 0.0
    for s in (0.4, 0.6, 0.8, 1.0, 1.2):
        exacto = erf(s / 2)                                  # 2Φ(σ/√2) − 1 = erf(σ/2)
        peor = max(peor, abs(MODELO.calcular(sigma=s)["Gini antes de impuestos"] - exacto))
    return peor < 0.01, f"diferencia máxima {peor:.4f} en cinco dispersiones (la población de 2000 hogares recorta las colas)"


def _v_tabla():
    """Tabla 15.1 de Haughton y Khandker: el impuesto progresivo, el proporcional y el regresivo, con sus cinco grupos."""
    y = np.array([1200.0, 2000, 3200, 4400, 9200])
    casos = {"progresivo": np.array([80.0, 150, 270, 450, 1050]), "proporcional": np.array([120.0, 200, 320, 440, 920]),
             "regresivo": np.array([200.0, 300, 400, 500, 600])}
    s = {k: _sistema(y, t) for k, t in casos.items()}
    signos = s["progresivo"]["kakwani"] > 0 and abs(s["proporcional"]["kakwani"]) < 1e-12 and s["regresivo"]["kakwani"] < 0
    signos = signos and s["progresivo"]["rs"] > 0 and abs(s["proporcional"]["rs"]) < 1e-12 and s["regresivo"]["rs"] < 0
    tasas = all(abs(v["tasa"] - 0.10) < 1e-12 for v in s.values())
    k, rs = s["progresivo"]["kakwani"], s["progresivo"]["rs"]
    cerca = abs(k - 0.086) < 0.01 and abs(rs - 0.0096) < 0.001      # el libro usa los datos individuales; aquí, los cinco grupos
    return signos and tasas and cerca, (f"caso progresivo con cinco grupos: K = {k:.3f} y RS = {rs:.4f} (el libro, con los datos "
                                         "individuales: 0,086 y 0,0096); proporcional: 0 y 0; regresivo: ambos negativos")


def _v_identidad():
    """Sin cambio de orden entre hogares, RS = t/(1 − t)·K exactamente, en 200 reformas al azar."""
    rng, peor = np.random.default_rng(54), 0.0
    for _ in range(200):
        p = _azar(rng)
        r = MODELO.calcular(**p)
        t = r["recaudación con la reforma (% del ingreso)"] / 100
        peor = max(peor, abs(r["redistribución de la reforma (Reynolds-Smolensky)"]
                             - t / (1 - t) * r["progresividad de la reforma (Kakwani)"]))
    return peor < 1e-12, f"diferencia máxima {peor:.1e}: con tasas marginales menores que 1 el impuesto no reordena a los hogares"


def _v_proporcional():
    """El impuesto vigente, proporcional, no cambia el Gini; y una reforma igual al vigente no cambia nada."""
    rng, peor = np.random.default_rng(55), 0.0
    for _ in range(100):
        p = _azar(rng)
        r = MODELO.calcular(**dict(p, exento=0.0, t1=p["t0"], t2=p["t0"]))
        peor = max(peor, abs(r["Gini del ingreso neto, vigente"] - r["Gini antes de impuestos"]),
                   abs(r["Gini del ingreso neto, reforma"] - r["Gini antes de impuestos"]), abs(r["cambio de la recaudación (%)"]),
                   abs(r["progresividad de la reforma (Kakwani)"]))
    return peor < 1e-9, f"diferencia máxima {peor:.1e} en 100 casos"


def _v_recaudacion():
    """La recaudación de la reforma, sumada hogar por hogar con la tabla de tramos escrita como condicional."""
    rng, peor = np.random.default_rng(56), 0.0
    for _ in range(50):
        p = _azar(rng)
        y = _ingresos(p["sigma"])
        E, U, total = p["exento"] * _MEDIA, p["umbral"] * _MEDIA, 0.0
        for v in y:
            if U <= E:
                total += p["t2"] / 100 * max(v - E, 0.0)
            elif v <= E:
                total += 0.0
            elif v <= U:
                total += p["t1"] / 100 * (v - E)
            else:
                total += p["t1"] / 100 * (U - E) + p["t2"] / 100 * (v - U)
        peor = max(peor, abs(100 * total / y.sum() - MODELO.calcular(**p)["recaudación con la reforma (% del ingreso)"]))
    return peor < 1e-9, f"diferencia máxima {peor:.1e} puntos del ingreso en 50 reformas"


def _v_gini():
    """El Gini por trapecios coincide con la fórmula de rangos Σ(2i − N − 1)·y_i/(N·Σy), y no cambia si se duplican los ingresos."""
    rng, peor = np.random.default_rng(57), 0.0
    for _ in range(100):
        y = np.sort(rng.lognormal(0, rng.uniform(0.3, 1.2), 500))
        n = len(y)
        rangos = float(np.sum((2 * np.arange(1, n + 1) - n - 1) * y) / (n * y.sum()))
        peor = max(peor, abs(_gini(y) - rangos), abs(_gini(2 * y) - _gini(y)))
    return peor < 1e-12, f"diferencia máxima {peor:.1e} en 100 muestras de 500 ingresos"


_HK = 10421
_F298 = lambda pasaje, afirma="": Fuente(_HK, "298", 322, pasaje, afirma)      # noqa: E731
_F299 = lambda pasaje, afirma="": Fuente(_HK, "299", 323, pasaje, afirma)      # noqa: E731
_F296 = lambda pasaje, afirma="": Fuente(_HK, "296", 320, pasaje, afirma)      # noqa: E731

MODELO = Modelo(
    id="u54", nivel=9, nombre="Microsimulación de una reforma tributaria: recaudación, Gini y progresividad",
    xlabel="Porcentaje acumulado de hogares", ylabel="Porcentaje acumulado del ingreso o del impuesto",
    parametros=[
        Parametro("sigma", _P0["sigma"], 0.4, 1.2, 0.05, "Dispersión del ingreso", grupo="población", unidad="σ del logaritmo",
                  definicion="desviación estándar del logaritmo del ingreso; con 0,8 el Gini es cercano a 0,43"),
        Parametro("t0", _P0["t0"], 1, 30, 1, "Tasa del impuesto vigente", grupo="impuesto vigente", unidad="% del ingreso",
                  definicion="tasa única que hoy paga cada hogar sobre todo su ingreso"),
        Parametro("exento", _P0["exento"], 0, 3, 0.1, "Tramo exento", grupo="reforma", unidad="veces el ingreso medio",
                  definicion="ingreso por debajo del cual no se paga impuesto con la reforma"),
        Parametro("t1", _P0["t1"], 0, 40, 1, "Tasa marginal del primer tramo", grupo="reforma", unidad="%",
                  definicion="tasa sobre el ingreso que excede el tramo exento, hasta el umbral"),
        Parametro("umbral", _P0["umbral"], 1, 6, 0.25, "Umbral del segundo tramo", grupo="reforma", unidad="veces el ingreso medio",
                  definicion="ingreso desde el cual se aplica la tasa alta"),
        Parametro("t2", _P0["t2"], 1, 60, 1, "Tasa marginal del segundo tramo", grupo="reforma", unidad="%",
                  definicion="tasa sobre el ingreso que excede el umbral"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se cambia la tabla del impuesto a la renta, ¿cuánto se recauda, quién paga y cuánto se mueve la desigualdad?",
        contexto="Orcutt propuso en 1957 simular la política sobre hogares individuales y no sobre promedios. Con las encuestas "
                 "de hogares, la microsimulación se volvió la herramienta corriente para evaluar reformas tributarias antes de "
                 "aprobarlas. Kakwani (1977) y Reynolds y Smolensky (1977) dieron las dos medidas con que se resume el resultado.",
        autores="Orcutt (1957); Kakwani (1977); Reynolds y Smolensky (1977); Haughton y Khandker (2009, manual del Banco Mundial).",
        supuestos=["Población sintética de 2000 hogares con ingresos lognormales; no es una encuesta.",
                   "Microsimulación aritmética: los hogares no cambian su trabajo, su ahorro ni su declaración ante el impuesto.",
                   "La incidencia efectiva es la legal: paga el impuesto quien la ley dice.",
                   "No hay evasión ni informalidad: todo el ingreso es base del impuesto.",
                   "El impuesto vigente es proporcional; la reforma tiene un tramo exento y dos tasas marginales."],
        variables=[("recaudación, G_{Y−T}, K, RS", "recaudación, Gini del ingreso neto, progresividad y redistribución — endógenos"),
                   ("σ, t₀, E, t₁, U, t₂", "dispersión del ingreso, tasa vigente, tramo exento, tasas y umbral de la reforma — exógenos")],
        ecuaciones=[
            Ecuacion(r"G = 1 - \frac{1}{N}\sum_{i=1}^{N} (y_i + y_{i-1})", "coeficiente de Gini",
                     "uno menos el doble del área bajo la curva de Lorenz, medida por trapecios",
                     Fuente(_HK, "104", 128, "When there are N equal intervals on the x-axis"), "(6.2)", relacion="literal",
                     notacion="y_i es aquí la proporción acumulada del ingreso hasta el hogar i (en el código, L)"),
            Ecuacion(r"K = C_T - G_Y", "progresividad de Kakwani",
                     "cuánto más concentrado está el impuesto que el ingreso; positiva si el impuesto es progresivo",
                     _F298("Compute the Kakwani measure as"), "s. n.", relacion="literal"),
            Ecuacion(r"RS = G_Y - G_{Y-T}", "capacidad redistributiva de Reynolds-Smolensky",
                     "cuántos puntos de Gini quita el impuesto",
                     _F299("where GY is the Gini coefficient for pre-tax income and GY-T the Gini coefficient"), "s. n.",
                     relacion="literal", notacion="RS2 → RS"),
            Ecuacion(r"RS = \frac{t}{1-t}\,K", "redistribución = tasa × progresividad",
                     "un impuesto redistribuye según lo progresivo que es y según cuánto recauda",
                     _F299("The redistributive capacity of a tax depends both on its progressivity and on the"), "s. n.",
                     relacion="literal", notacion="la obra escribe ≈; es exacta cuando el impuesto no cambia el orden de los hogares"),
        ],
        derivacion=[r"T_1(y) = t_1\,(\min(y, U) - E)^+ + t_2\,(y - \max(U, E))^+",
                    r"t = \frac{\sum_i T(y_i)}{\sum_i y_i}",
                    r"L_{Y-T} = \frac{L_Y - t\,L_T}{1 - t}",
                    r"G_{Y-T} = \frac{G_Y - t\,C_T}{1 - t} \;\Rightarrow\; G_Y - G_{Y-T} = \frac{t}{1-t}\,(C_T - G_Y)"],
        intuicion="Un impuesto iguala cuando los que más tienen pagan una parte mayor de su ingreso, y cuánto iguala depende "
                  "además de cuánto recauda. Un impuesto muy progresivo que casi nadie paga mueve poco el Gini; uno "
                  "moderadamente progresivo que recauda mucho lo mueve más. La reforma se juzga con los dos números a la vez.",
        equilibrio="No hay equilibrio: es una contabilidad hogar por hogar. El resultado es el efecto de primera vuelta, "
                   "antes de cualquier reacción de los contribuyentes.",
        limitaciones=["Sin respuesta de conducta: una tasa alta recauda aquí lo que dice la aritmética, no lo que resulte tras la evasión o el menor esfuerzo.",
                      "Ingresos sintéticos: la lognormal subestima la cola alta, donde se concentra la recaudación de la tasa mayor.",
                      "Solo el impuesto directo: no mide el gasto que la recaudación financia, que suele redistribuir más que el impuesto.",
                      "El Gini resume toda la distribución en un número; dos reformas con el mismo Gini pueden tratar distinto a los más pobres."],
        evolucion="La curva de Lorenz y el Gini están en x12; la incidencia de un impuesto sobre un mercado, en u05; la función "
                  "de bienestar con que se valoran estos cambios, en u31. El paso siguiente es la microsimulación con conducta "
                  "y con una encuesta de hogares.",
        fuentes=[Fuente(_HK, "300", 324, "Any serious discussion of tax reform needs to include information about the",
                        "por qué una reforma se evalúa por sus efectos redistributivos"),
                 Fuente(_HK, "295", 319, "The basic idea behind benefit or tax incidence is to determine how much each",
                        "qué mide el análisis de incidencia"),
                 _F296("tax payments are distributed more unequally than income, which means that",
                       "cómo se lee la curva de concentración del impuesto"),
                 Fuente(_HK, "104", 128, "The most widely used single measure of inequality is the Gini coefficient", "el Gini")],
        graficos=[FuenteGrafica("reproduce", _F298("It is sometimes helpful to generate a summary measure of the progressivity",
                                                   "la curva de Lorenz y la de concentración del impuesto"),
                                "Figure 15.2", "porcentaje acumulado de hogares en el horizontal y porcentaje acumulado del "
                                               "ingreso o del impuesto en el vertical",
                                "la diagonal de igualdad, la curva de Lorenz del ingreso y, más abajo, la de concentración del "
                                "impuesto; se añade la Lorenz del ingreso neto, que la figura no trae")],
    ),
    escenarios=[
        Escenario("tasa_alta_45", "la tasa del segundo tramo sube de 30 % a 45 %", {"t2": 45.0},
                  "Sube la recaudación y sube la redistribución: la tasa alta recae en pocos hogares de ingreso alto, así que "
                  "el impuesto se concentra más y pesa más.",
                  cadena=["↑ t₂", "↑ impuesto de los hogares sobre el umbral", "↑ recaudación", "↑ concentración del impuesto (K)",
                          "↓ Gini del ingreso neto"],
                  fuente=_F299("The redistributive capacity of a tax depends both on its progressivity and on the")),
        Escenario("exento_amplio", "el tramo exento sube de 0,5 a 1,5 veces el ingreso medio", {"exento": 1.5},
                  "El impuesto se vuelve mucho más progresivo (K sube), pero recauda bastante menos y por eso redistribuye "
                  "menos. La progresividad sola no dice cuánto iguala un impuesto.",
                  cadena=["↑ tramo exento", "↓ hogares que pagan", "↑ K: el impuesto se concentra arriba", "↓ recaudación",
                          "↓ redistribución (RS)"],
                  fuente=_F299("does not serve as a good guide to the impact that a change in")),
        Escenario("tasa_plana", "la reforma es una tasa única de 10 %, sin tramo exento", {"exento": 0.0, "t1": 10.0, "t2": 10.0},
                  "Es el impuesto vigente: todos pagan la misma proporción, la curva de concentración coincide con la de "
                  "Lorenz y el Gini no se mueve.",
                  cadena=["E = 0 y t₁ = t₂", "todos pagan la misma proporción", "C_T = G_Y", "K = 0", "RS = 0"],
                  fuente=_F296("pays the same proportion of their income in taxes")),
        Escenario("regresiva", "sin tramo exento, 15 % hasta el umbral y 5 % sobre el exceso", {"exento": 0.0, "t1": 15.0, "t2": 5.0},
                  "La proporción del ingreso que se paga cae al subir el ingreso: la curva de concentración queda sobre la "
                  "de Lorenz, K es negativa y el Gini del ingreso neto sube.",
                  cadena=["t₂ < t₁ y E = 0", "↓ tasa media al subir el ingreso", "C_T < G_Y", "K < 0", "↑ Gini del ingreso neto"],
                  fuente=_F296("proportion of income paid to taxes actually falls as one moves from poorer to richer")),
        Escenario("mas_desigualdad", "la misma reforma en una población más desigual (σ = 1,1)", {"sigma": 1.1},
                  "Con más hogares sobre el umbral, la misma tabla recauda más y quita más puntos de Gini. El efecto de una "
                  "reforma no se puede trasladar de un país a otro sin su distribución.",
                  cadena=["↑ σ", "↑ Gini antes de impuestos", "↑ ingreso sobre el umbral", "↑ recaudación", "↑ redistribución (RS)"],
                  fuente=Fuente(_HK, "104", 128, "The most widely used single measure of inequality is the Gini coefficient")),
    ],
    verificaciones=[
        Verificacion("Gini de la población = Gini exacto de la lognormal", _v_lognormal),
        Verificacion("tabla 15.1: progresivo, proporcional y regresivo", _v_tabla),
        Verificacion("RS = t/(1 − t)·K, exacta sin reordenamiento", _v_identidad),
        Verificacion("un impuesto proporcional no mueve el Gini", _v_proporcional),
        Verificacion("recaudación hogar por hogar con la tabla de tramos", _v_recaudacion),
        Verificacion("Gini por trapecios = fórmula de rangos; no depende de la escala", _v_gini),
    ],
)
