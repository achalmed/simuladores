"""simuladores/macro/modelos/nivel_05/m27_estado_estacionario.py — la transición hacia el estado estacionario (nivel 5).

El diagrama de m26 dice A DÓNDE va la economía; este modelo dice CÓMO y
CUÁN RÁPIDO: trayectorias k_t desde distintos puntos de partida y la
velocidad de convergencia λ ≈ (1−α)(n+δ) — verificable contra la semivida
simulada. Es la física del "largo plazo": ¿cuántos AÑOS son?

Procedencia: Barro y Sala-i-Martin (λ y semivida, pp. 57-58) y Romer, en la
biblioteca (las citas, en la ficha); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_05 import _solow
import config


def _ngd(p):
    return p["n"] + p["delta"]


def _curvas(p):
    ngd = _ngd(p)
    ks = _solow.k_estrella(p["s"], p["A"], p["alpha"], ngd)
    T = int(round(p["T"]))
    t = np.arange(T + 1)
    k_pobre = _solow.trayectoria(p["k0_frac"] * ks, p["s"], p["A"], p["alpha"], ngd, T)
    k_rico = _solow.trayectoria(1.8 * ks, p["s"], p["A"], p["alpha"], ngd, T)
    lam = _solow.velocidad(p["alpha"], ngd)
    return {"lineas": {"desde abajo ($k_0 < k^*$)": (t, k_pobre, config.AZUL2),
                       "desde arriba ($k_0 > k^*$)": (t, k_rico, config.ROJO),
                       "$k^*$": (t, np.full(T + 1, ks), config.GRIS)},
            "anotacion": (f"$k^* = {ks:.2f}$\n"
                          f"$\\lambda \\approx (1-\\alpha)(n+\\delta) = {lam:.3f}$\n"
                          f"semivida $\\approx \\ln 2/\\lambda = {np.log(2) / lam:.0f}$ períodos")}


def _resultados(p):
    ngd = _ngd(p)
    ks = _solow.k_estrella(p["s"], p["A"], p["alpha"], ngd)
    lam = _solow.velocidad(p["alpha"], ngd)
    k = _solow.trayectoria(p["k0_frac"] * ks, p["s"], p["A"], p["alpha"], ngd, int(p["T"]))
    return {"k*": ks, "y*": _solow.f(ks, p["A"], p["alpha"]),
            "velocidad λ = (1−α)(n+δ)": lam,
            "semivida teórica (períodos)": float(np.log(2) / lam),
            "k al final de la senda": float(k[-1]),
            "brecha restante (%)": float(100 * (ks - k[-1]) / ks)}


def _ecuaciones_calibradas(p):
    lam = _solow.velocidad(p["alpha"], _ngd(p))
    ks = _solow.k_estrella(p["s"], p["A"], p["alpha"], _ngd(p))
    return [f"$\\Delta k = {p['s']:.2f} \\times {p['A']:.2f}\\,k^{{{p['alpha']:.2f}}} - {_ngd(p):.3f}\\,k$",
            f"$k^* = {ks:.2f}, \\quad k_0 = {p['k0_frac']:.2f}\\,k^* = {p['k0_frac'] * ks:.2f}$",
            f"$\\lambda = {1 - p['alpha']:.2f} \\times {_ngd(p):.3f} = {lam:.4f}, \\quad \\ln 2/\\lambda = {np.log(2) / lam:.1f}$"]


_P0 = {"s": 0.20, "A": 1.0, "alpha": 0.33, "n": 0.01, "delta": 0.05,
       "k0_frac": 0.3, "T": 60.0}


def _v_semivida():
    ngd = _ngd(_P0)
    ks = _solow.k_estrella(_P0["s"], _P0["A"], _P0["alpha"], ngd)
    k0 = 0.9 * ks                       # cerca de k*: vale la linealización
    k = _solow.trayectoria(k0, _P0["s"], _P0["A"], _P0["alpha"], ngd, 400)
    brecha = np.abs(ks - k)
    idx = int(np.argmax(brecha <= brecha[0] / 2))
    teo = np.log(2) / _solow.velocidad(_P0["alpha"], ngd)
    ok = abs(idx - teo) / teo < 0.15
    return ok, f"semivida simulada ({idx} períodos) ≈ teórica ln2/λ ({teo:.1f}): la linealización manda"


def _v_lento():
    lam = _solow.velocidad(_P0["alpha"], _ngd(_P0))
    return np.log(2) / lam > 10, (f"con α=1/3 y (n+δ)=6%, la semivida es ~{np.log(2) / lam:.0f} "
                                  "períodos: el 'largo plazo' se mide en DÉCADAS")


def _v_mas_alpha_mas_lento():
    l1 = _solow.velocidad(0.33, _ngd(_P0))
    l2 = _solow.velocidad(0.6, _ngd(_P0))
    return l2 < l1, (f"con α=0.6 (capital amplio, incluye humano) λ cae de {l1:.3f} a {l2:.3f}: "
                     "más capital acumulable = convergencia más lenta (clave para m33)")


def _v_monotonia():
    ngd = _ngd(_P0)
    ks = _solow.k_estrella(_P0["s"], _P0["A"], _P0["alpha"], ngd)
    k = _solow.trayectoria(0.3 * ks, _P0["s"], _P0["A"], _P0["alpha"], ngd, 300)
    ok = bool(np.all(np.diff(k) > -1e-12)) and bool(np.all(k <= ks + 1e-9))
    return ok, "desde abajo, k_t sube SIN sobrepasar k*: transición monótona (sin ciclos)"


MODELO = Modelo(
    id="m27", nivel=5,
    nombre="Estado estacionario y transición",
    xlabel="Período $t$", ylabel="Capital por trabajador ($k_t$)",
    parametros=[
        Parametro("k0_frac", _P0["k0_frac"], 0.05, 0.95, 0.05, "Punto de partida (fracción de k*)",
                  grupo="historia",
                  definicion="capital inicial como fracción del de estado estacionario"),
        Parametro("T", _P0["T"], 20, 150, 5, "Períodos simulados", grupo="simulación", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
        Parametro("s", _P0["s"], 0.05, 0.6, 0.01, "Tasa de ahorro s", grupo="conducta",
                  definicion="fracción del ingreso que se ahorra e invierte"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.6, 0.01, "Participación del capital α", grupo="tecnología",
                  definicion="elasticidad del producto respecto del capital"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n",
                  grupo="filtraciones", unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ",
                  grupo="filtraciones", unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
        Parametro("A", _P0["A"], 0.5, 2.0, 0.05, "Productividad A", grupo="tecnología",
                  definicion="eficiencia con que el capital produce"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuántos períodos dura el 'largo plazo' — y de qué depende esa velocidad?",
        variables=[("k_t", "trayectoria del capital — endógena"),
                   ("k*", "destino — función de (s, A, α, n, δ)"),
                   ("λ", "velocidad de convergencia — resultado, no supuesto")],
        derivacion=["\\Delta k = s\\,A\\,k^{\\alpha} - (n+\\delta)\\,k \\;\\;(m26)",
                    "\\frac{d\\,\\Delta k}{dk}\\Big|_{k^*} = \\alpha\\,s\\,A\\,(k^*)^{\\alpha-1} - (n+\\delta) = -(1-\\alpha)\\,(n+\\delta) = -\\lambda",
                    "k_t - k^* \\approx e^{-\\lambda t}\\,(k_0 - k^*)",
                    "e^{-\\lambda t_{1/2}} = \\frac{1}{2} \\;\\Rightarrow\\; t_{1/2} = \\frac{\\ln 2}{\\lambda}"],
        contexto=("El diagrama de m26 es atemporal; la política y la vida no. Si una economía sube s o A hoy, "
                  "¿cuándo se nota? La respuesta de Solow es incómoda: con α≈1/3 y n+δ=6%, la mitad del camino toma "
                  "unos 17 períodos; y si la convergencia es de 2% al año, como se observa, unos 35 años (Barro y "
                  "Sala-i-Martin, p. 14)."),
        autores=("Dinámica de transición del modelo de Solow; la velocidad de convergencia y su contraste con el 2% "
                 "anual observado son de Barro y Sala-i-Martin (pp. 57-59)."),
        supuestos=["Los de m26 (rendimientos decrecientes, s exógena).",
                   "λ es una aproximación LOCAL (linealización): lejos de k* la velocidad real difiere.",
                   "Parámetros constantes durante toda la transición (décadas): heroico y explícito."],
        ecuaciones=[
            Ecuacion("\\lambda \\approx (1-\\alpha)\\,(n+\\delta)", "velocidad de convergencia",
                     "manda (1−α): si el capital pesa poco (α chico), sus rendimientos decrecen rápido y la brecha "
                     "se cierra rápido; con capital 'amplio' (α grande), lento.",
                     fuente=Fuente(150, "57", 76, "Therefore, in the neighborhood of the steady state, the speed of conver",
                                   "β* = (1 − α)(x + n + δ)"), numero="(1.45)",
                     relacion="algebra",
                     pasos="(1.45), β* = (1 − α)(x + n + δ), con x = 0 (sin progreso técnico)",
                     notacion="β* → λ"),
            Ecuacion("t_{1/2} = \\ln 2 / \\lambda", "semivida de la brecha",
                     "con α=1/3 y n+δ=6%: λ=0.04 → ~17 períodos para cerrar la mitad. La evidencia empírica (≈2% "
                     "anual) sugiere α EFECTIVO mayor: pista de m33.",
                     fuente=Fuente(150, "58", 77, "The time t for which log",
                                   "la semivida es log(2)/β*"), numero="s. n.",
                     relacion="literal",
                     notacion="β* → λ"),
        ],
        intuicion=("La velocidad no la eligen los gobiernos: la fija la curvatura de la tecnología. Una economía "
                   "lejos de su k* crece rápido (el capital escaso rinde mucho) y se frena al acercarse. Cuando el "
                   "crecimiento se desacelera, Solow pregunta: ¿se agotó la transición o cayó A?"),
        equilibrio=("k* atrae monótonamente (sin ciclos ni sobreimpulso, verificado): la transición de Solow es un "
                    "deslizamiento suave."),
        limitaciones=[
            "λ empírica (~2%/año) es MENOR que la que predice α=1/3 (~4%): o el capital es más amplio (humano, m33) o hay otras fricciones.",
            "La linealización engaña lejos de k*: ahí la velocidad verdadera difiere de λ (y si hay dos equilibrios, "
            "m31, el destino también).",
            "Transición con parámetros fijos por décadas: en la realidad s y A cambian por el camino.",
        ],
        evolucion=("La velocidad de convergencia es el puente hacia m30 (¿convergen "
                   "los países?) y la anomalía que motiva m33 (capital humano hace α "
                   "efectivo ≈ 2/3 y ralentiza λ hasta lo observado). m28 usa este "
                   "mismo aparato para preguntar cuánto ahorro es óptimo."),
        fuentes=[Fuente(378, "26", 48, "move 4 percent of the remaining distance toward",
                        "λ = (1 − α)(n + g + δ) ≈ 4 % y unos 17 años de semivida con α = 1/3")],
        graficos=[FuenteGrafica("deriva", Fuente(1052, "335", 336, "La ecuación puede expresarse, pues, de la forma siguiente",
                                "Δk = sf(k) − (δ + n)k"),
                                "s. n. · Δk = sf(k) − (δ + n)k",
                                ejes="tiempo en abscisas; k en ordenadas",
                                como="Las dos sendas de k que salen de iterar la ecuación, desde debajo y desde "
                                     "encima de k*, y la recta k*. La FIGURE 1.5 de 378 (p. 20, tercer panel) dibuja "
                                     "solo la que sube, tras un alza de s: se toma la idea, no la figura.",
                                busqueda=[378, 150, 1052, 182])],
    ),
    escenarios=[
        Escenario("despegue", "la economía parte al 15% de su k*",
                  {"k0_frac": 0.15},
                  "crecimiento inicial rápido que se apaga solo: a los 60 períodos k está a 9.1% de k*.",
                  cadena=["k lejos de k*", "rendimiento del capital alto", "crecimiento rápido",
                          "rendimientos decrecientes muerden", "desaceleración endógena", "k*"],
                  fuente=Fuente(150, "43", 62, "This growth rate declines as k rises",
                                "k lejos de k*: crecimiento alto que se apaga")),
        Escenario("capital_amplio", "α = 0.6 (capital físico + humano)",
                  {"alpha": 0.6},
                  "λ cae a 0.024 y la semivida sube a ~29 períodos: con capital amplio la velocidad se acerca al ~2% "
                  "anual observado — m33.",
                  cadena=["↑α", "los rendimientos decrecen más despacio", "↓λ",
                          "transiciones de generaciones", "más cerca del 2% observado"],
                  fuente=Fuente(150, "59", 78, "this share is reasonable for an expanded measure that also includes human",
                                "α mayor, convergencia más lenta")),
        Escenario("demografia_rapida", "n = 0.03 acelera el reloj",
                  {"n": 0.03},
                  "más dilución (n+δ) acelera la llegada (λ sube a 0.054, semivida 13) — pero a un k* MÁS POBRE (3.9 "
                  "en vez de 6.0). Converger rápido a poco no es buena noticia.",
                  cadena=["↑n", "↑λ = (1−α)(n+δ)", "semivida menor",
                          "pero k* cae (m26)", "rápido hacia un destino peor"],
                  fuente=Fuente(150, "34", 53, "upward and leads to a decrease in k",
                                "n mayor: k* menor; y λ = (1 − α)(n + δ) mayor, p. 57")),
    ],
    verificaciones=[
        Verificacion("semivida simulada = ln2/λ (linealización)", _v_semivida),
        Verificacion("el largo plazo se mide en décadas", _v_lento),
        Verificacion("más α ⇒ convergencia más lenta", _v_mas_alpha_mas_lento),
        Verificacion("transición monótona sin sobreimpulso", _v_monotonia),
    ],
    notas="El reloj del crecimiento: λ=(1−α)(n+δ).",
)
