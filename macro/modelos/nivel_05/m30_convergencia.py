"""simuladores/macro/modelos/nivel_05/m30_convergencia.py — convergencia: ¿los pobres alcanzan a los ricos?

(nivel 5).

Dos economías con la MISMA estructura (s, α, n, δ, A) y distinto k0: Solow
predice que la pobre crece más rápido y la brecha se cierra (β-convergencia).
Pero si difieren en s (o A), convergen a ESTADOS ESTACIONARIOS DISTINTOS:
convergencia CONDICIONAL, no absoluta — la clave que reconcilia el modelo
con los datos (los países pobres NO alcanzan en general; los parecidos, sí).

Procedencia: Barro y Sala-i-Martin (pp. 43-48), en la biblioteca (las citas,
en la ficha); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_05 import _solow
import config


def _ngd(p):
    return p["n"] + p["delta"]


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    ngd = _ngd(p)
    k_r = _solow.trayectoria(p["k0_rico"], p["s_rico"], p["A"], p["alpha"], ngd, T)
    k_p = _solow.trayectoria(p["k0_pobre"], p["s_pobre"], p["A"], p["alpha"], ngd, T)
    y_r = _solow.f(k_r, p["A"], p["alpha"])
    y_p = _solow.f(k_p, p["A"], p["alpha"])
    return np.arange(T + 1), y_p, y_r


def _curvas(p):
    _, y_p, y_r = _sendas(p)
    kmax = 1.3 * max(p["k0_rico"], p["k0_pobre"], _solow.k_estrella(max(p["s_pobre"], p["s_rico"]), p["A"], p["alpha"], _ngd(p)))
    k = np.linspace(0.6 * min(p["k0_pobre"], p["k0_rico"]), kmax, 300)
    media = lambda s, x: s * _solow.f(x, p["A"], p["alpha"]) / x            # s·f(k)/k, la curva de ahorro de la figura
    return {"lineas": {"país pobre: $s\\,f(k)/k$": (k, media(p["s_pobre"], k), config.ROJO),
                       "país rico: $s\\,f(k)/k$": (k, media(p["s_rico"], k), config.AZUL2),
                       "$n + \\delta$": (k, np.full_like(k, _ngd(p)), config.GRIS)},
            "puntos": [(p["k0_pobre"], media(p["s_pobre"], p["k0_pobre"]), "pobre hoy"),
                       (p["k0_rico"], media(p["s_rico"], p["k0_rico"]), "rico hoy")],
            "anotacion": (f"brecha inicial: {100 * (1 - y_p[0] / y_r[0]):.0f}%  →  "
                          f"final: {100 * (1 - y_p[-1] / y_r[-1]):.0f}%\n"
                          f"$s$ pobre = {p['s_pobre']:.2f}, $s$ rico = {p['s_rico']:.2f}"
                          + ("  (misma estructura)" if abs(p["s_pobre"] - p["s_rico"]) < 1e-9
                             else "  (estructuras distintas)"))}


def _resultados(p):
    t, y_p, y_r = _sendas(p)
    g_p = 100 * (y_p[1] / y_p[0] - 1)
    g_r = 100 * (y_r[1] / y_r[0] - 1)
    return {"y pobre inicial": float(y_p[0]), "y rico inicial": float(y_r[0]),
            "crecimiento inicial pobre (%)": g_p,
            "crecimiento inicial rico (%)": g_r,
            "brecha inicial (%)": 100 * (1 - y_p[0] / y_r[0]),
            "brecha final (%)": 100 * (1 - y_p[-1] / y_r[-1])}


def _ecuaciones_calibradas(p):
    ks = [_solow.k_estrella(s, p["A"], p["alpha"], _ngd(p)) for s in (p["s_pobre"], p["s_rico"])]
    return [f"$\\Delta k/k = s \\times {p['A']:.2f}\\,k^{{{p['alpha'] - 1:.2f}}} - {_ngd(p):.3f}$",
            f"$k^*_{{pobre}} = {ks[0]:.2f}, \\quad k^*_{{rico}} = {ks[1]:.2f}$",
            f"$y^*_{{pobre}} = {_solow.f(ks[0], p['A'], p['alpha']):.2f}, \\quad "
            f"y^*_{{rico}} = {_solow.f(ks[1], p['A'], p['alpha']):.2f}$"]


_P0 = {"s_pobre": 0.20, "s_rico": 0.20, "k0_pobre": 1.0, "k0_rico": 8.0,
       "A": 1.0, "alpha": 0.33, "n": 0.01, "delta": 0.05, "T": 80.0}


def _v_beta_convergencia():
    r = _resultados(_P0)
    return r["crecimiento inicial pobre (%)"] > r["crecimiento inicial rico (%)"], \
        (f"partiendo atrás se crece más rápido ({r['crecimiento inicial pobre (%)']:.1f}% vs "
         f"{r['crecimiento inicial rico (%)']:.1f}%): β-convergencia — rendimientos decrecientes en acción")


def _v_absoluta_con_misma_estructura():
    _, y_p, y_r = _sendas(_P0, T=3000)
    return abs(y_p[-1] - y_r[-1]) < 1e-9, ("con la MISMA estructura, la brecha desaparece por completo: "
                                           "convergencia absoluta entre economías gemelas")


def _v_condicional():
    p = dict(_P0, s_pobre=0.10)
    _, y_p, y_r = _sendas(p, T=3000)
    brecha = 1 - y_p[-1] / y_r[-1]
    return brecha > 0.25, (f"si el pobre ahorra 0.10 y el rico 0.20, la brecha NO se cierra "
                           f"({100 * brecha:.0f}% permanente): la convergencia es CONDICIONAL a la estructura")


def _v_mitad_de_camino():
    ngd = _ngd(_P0)
    ks = _solow.k_estrella(_P0["s_pobre"], _P0["A"], _P0["alpha"], ngd)
    lam = _solow.velocidad(_P0["alpha"], ngd)
    t_medio = int(np.ceil(np.log(2) / lam))
    k_p = _solow.trayectoria(0.9 * ks, _P0["s_pobre"], _P0["A"], _P0["alpha"], ngd, t_medio + 5)
    brecha0, brecha_t = ks - k_p[0], ks - k_p[t_medio]
    return brecha_t <= brecha0 / 2 + 1e-9, (f"la mitad de la brecha se cierra en ~{t_medio} períodos "
                                            "(el reloj de m27 gobierna también la convergencia entre países)")


MODELO = Modelo(
    id="m30", nivel=5,
    nombre="Convergencia (pobres y ricos)",
    xlabel="Capital por trabajador ($k$)", ylabel="$s\\,f(k)/k$  y  $n + \\delta$",
    parametros=[
        Parametro("s_pobre", _P0["s_pobre"], 0.05, 0.5, 0.01, "Ahorro del país pobre", grupo="estructura",
                  definicion="igual al rico = convergencia absoluta; distinto = condicional"),
        Parametro("s_rico", _P0["s_rico"], 0.05, 0.5, 0.01, "Ahorro del país rico", grupo="estructura",
                  definicion="fracción del ingreso que ahorra el país rico"),
        Parametro("k0_pobre", _P0["k0_pobre"], 0.2, 6.0, 0.2, "Capital inicial pobre", grupo="historia",
                  definicion="capital por trabajador con que parte el país pobre"),
        Parametro("k0_rico", _P0["k0_rico"], 2.0, 12.0, 0.5, "Capital inicial rico", grupo="historia",
                  definicion="capital por trabajador con que parte el país rico"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.5, 0.01, "Participación del capital α", grupo="estructura",
                  definicion="elasticidad del producto respecto del capital"),
        Parametro("A", _P0["A"], 0.5, 2.0, 0.05, "Productividad común A", grupo="estructura",
                  definicion="productividad, igual en los dos países"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n", grupo="estructura",
                  unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ", grupo="estructura",
                  unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
        Parametro("T", _P0["T"], 20, 150, 5, "Períodos simulados", grupo="historia", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Los países pobres alcanzan a los ricos — y por qué la respuesta empírica es 'solo los parecidos'?",
        variables=[("y_pobre, y_rico", "sendas de dos economías — endógenas"),
                   ("k0", "la HISTORIA de cada una — condición inicial"),
                   ("s, A, n, δ", "la ESTRUCTURA de cada una — su destino")],
        derivacion=["\\frac{\\Delta k}{k} = s\\,A\\,k^{\\alpha-1} - (n+\\delta)",
                    "k \\downarrow \\;\\Rightarrow\\; k^{\\alpha-1} \\uparrow \\;\\Rightarrow\\; crecer\\;m\\acute{a}s\\;r\\acute{a}pido",
                    "destino: k^*(s, A, n, \\delta) \\;— \\;la\\;estructura,\\;no\\;la\\;historia"],
        contexto=("¿Se cierra la brecha entre naciones? En 114 países, entre 1960 y 2000, los de mayor ingreso "
                  "inicial crecieron incluso algo más; en grupos homogéneos, como la OCDE, crecen más los que parten "
                  "atrás (Barro y Sala-i-Martin, pp. 14 y 45). Solow explica ambas cosas con un solo mecanismo: los "
                  "rendimientos decrecientes empujan a cada economía hacia SU k*. Las de estructura parecida "
                  "convergen entre sí; las de estructuras distintas convergen… a destinos distintos. La pregunta "
                  "correcta no es '¿alcanzarán?' sino '¿a qué estado estacionario va cada una?'"),
        autores=("El modelo de Solow aplicado a dos economías; la convergencia absoluta y la condicional, por Barro "
                 "y Sala-i-Martin, que citan a Baumol (1986) para la OCDE (p. 14)."),
        supuestos=["Ambas economías son Solow cerradas: sin comercio, migración ni flujos de capital entre ellas.",
                   "Misma tecnología A disponible (la difusión es gratis aquí).",
                   "Estructuras constantes: s y n no cambian con el nivel de ingreso."],
        ecuaciones=[
            Ecuacion("\\frac{\\Delta k}{k} = s\\,A\\,k^{\\alpha-1} - (n+\\delta)", "crecer según cuán lejos",
                     "el término k^{α−1} decrece con k: el capital escaso rinde más y crece más rápido quien parte "
                     "más lejos de su k*.",
                     fuente=Fuente(1052, "335", 336, "La ecuación puede expresarse, pues, de la forma siguiente",
                                   "Δk = sf(k) − (δ + n)k"), numero="s. n.",
                     relacion="algebra",
                     pasos="de Δk = sf(k) − (δ + n)k con f(k) = Ak^α, dividida entre k; es (1.28) de Barro y "
                           "Sala-i-Martin (2007, p. 43) en tiempo discreto"),
            Ecuacion("k^* = \\Big(\\frac{s\\,A}{n+\\delta}\\Big)^{\\frac{1}{1-\\alpha}}", "condicional vs absoluta",
                     "igual (s, A, n, δ) → mismo k*: la brecha muere. Distinta estructura → k* distintos: brechas "
                     "PERMANENTES aunque ambos crezcan.",
                     fuente=Fuente(150, "43", 62, "The steady-state capital-labor ratio is determined from equation",
                                   "k* = [sA/(n + δ)]^{1/(1 − α)}"), numero="(1.27)",
                     relacion="literal"),
        ],
        intuicion=("La convergencia no es solidaridad del sistema: es rendimiento decreciente. Por eso opera entre "
                   "economías de la misma estructura, aunque una parta con mucho menos capital, y no entre economías "
                   "con s, n o A distintas. Converger al ingreso de otra exige parecerse a ella en estructura, no "
                   "solo acumular."),
        equilibrio=("Cada economía converge monótonamente a su propio k* (m26-m27); "
                    "la 'brecha' es la diferencia de dos transiciones y muere solo si "
                    "los destinos coinciden."),
        limitaciones=[
            "Sin difusión tecnológica ni flujos de capital entre países, que cambiarían la velocidad y el destino.",
            "σ-convergencia (dispersión) puede no caer aunque haya β-convergencia (shocks nuevos re-abren brechas).",
            "Si la pobreza misma deprime s o A, la estructura es endógena — exactamente la trampa de m31.",
        ],
        evolucion=("La condicionalidad abre dos agendas: ¿qué pasa si la estructura "
                   "depende del nivel? (trampa de pobreza, m31); ¿y si α efectivo es "
                   "mayor por capital humano? (m33: convergencia lenta como la "
                   "observada). El caso peruano — converger o no con datos del BCRP — "
                   "es m97 (nivel 12)."),
        fuentes=[Fuente(150, "45", 64, "poor economies tend to grow faster per capita than rich ones",
                        "la convergencia absoluta como hipótesis"),
                 Fuente(182, "292", 313, "convergencia, pero convergencia condicional al estado estacionario",
                        "la convergencia condicional")],
        graficos=[FuenteGrafica("reproduce", Fuente(150, "48", 67, "If a rich economy has a higher saving rate than a poor economy",
                                       "las dos curvas s·f(k)/k y n + δ"),
                                "Figure 1.10",
                                ejes="k en abscisas; s·f(k)/k y n + δ en ordenadas",
                                como="Las curvas de ahorro del pobre y del rico y la recta n + δ: la distancia "
                                     "vertical es el crecimiento de k; en la base las dos curvas coinciden (figura "
                                     "1.4).")],
    ),
    escenarios=[
        Escenario("gemelos_estructurales", "misma estructura y una historia más dura: el pobre parte en k0 = 0.4",
                  {"s_pobre": 0.20, "s_rico": 0.20, "k0_pobre": 0.4},
                  "el pobre crece más rápido (9.3% al inicio frente a 4.4% en la base) y la brecha, de 63%, baja a "
                  "2% en 80 períodos.",
                  cadena=["mismo k* de destino", "el pobre está más lejos", "rendimientos altos del capital escaso",
                          "crece más rápido (β-convergencia)", "brecha → 0"],
                  fuente=Fuente(150, "45", 64, "is unambiguously higher for the economy with the lower",
                                "mismos parámetros: crece más el que parte más bajo")),
        Escenario("estructuras_distintas", "el pobre ahorra la mitad (s = 0.10)",
                  {"s_pobre": 0.10},
                  "crece al inicio (1.3%, menos que en la base: está más cerca de SU k*)… y se detiene lejos: brecha "
                  "permanente de ~29% — convergencia condicional.",
                  cadena=["k* pobre < k* rico", "β-convergencia hacia destinos DISTINTOS",
                          "el pobre se frena antes", "brecha permanente", "estructura > historia"],
                  fuente=Fuente(150, "48", 67, "The neoclassical model does predict that each economy converges to its own steady state",
                                "convergencia condicional")),
        Escenario("milagro_de_ahorro", "el pobre ahorra MÁS que el rico (s = 0.35)",
                  {"s_pobre": 0.35},
                  "el adelantamiento: parte con la octava parte del capital y en 80 períodos termina con 29% MÁS "
                  "ingreso que el rico.",
                  cadena=["s pobre > s rico", "k* pobre > k* rico", "β-convergencia + destino mayor",
                          "adelantamiento", "la historia no condena"],
                  fuente=Fuente(150, "48", 67, "The neoclassical model does predict that each economy converges to its own steady state",
                                "con más ahorro, un k* mayor que el del rico")),
    ],
    verificaciones=[
        Verificacion("β-convergencia: el que parte atrás crece más rápido", _v_beta_convergencia),
        Verificacion("misma estructura ⇒ brecha exactamente cero", _v_absoluta_con_misma_estructura),
        Verificacion("estructura distinta ⇒ brecha permanente", _v_condicional),
        Verificacion("el reloj de la convergencia es el de m27", _v_mitad_de_camino),
    ],
    notas="La estructura decide el destino; la historia solo decide desde dónde se parte.",
)
