"""simuladores/macro/modelos/nivel_05/m32_crecimiento_ak.py — crecimiento endógeno: el modelo AK (nivel 5).

  y = A·k  (α = 1: SIN rendimientos decrecientes)
  Δk/k = s·A − (n+δ) = γ  →  crecimiento CONSTANTE para siempre, sin k*.
El anti-Solow: aquí el ahorro SÍ compra crecimiento permanente y no hay
convergencia alguna. El precio: α=1 es un filo de navaja, y la evidencia
de convergencia condicional (m30) lo castiga.

Procedencia: Barro y Sala-i-Martin (pp. 63-65) y Jiménez, en la biblioteca
(las citas, en la ficha); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _gamma(p):
    return p["s"] * p["A"] - (p["n"] + p["delta"])


def _tray(p, T=None, k0=None):
    T = int(round(T if T is not None else p["T"]))
    g = _gamma(p)
    t = np.arange(T + 1)
    return t, (k0 if k0 is not None else p["k0"]) * (1 + g) ** t


def _curvas(p):
    g = _gamma(p)
    k = np.linspace(0.5 * p["k0"], 8 * p["k0"], 200)
    # contraste: un Solow (α=0.33) con el mismo arranque, para ver el aplanamiento
    from modelos.nivel_05 import _solow
    A_solow = p["A"] * p["k0"] ** (1 - 0.33)          # mismo y inicial
    return {"lineas": {"AK: $sA$": (k, np.full_like(k, p["s"] * p["A"]), config.AZUL2),
                       "$n + \\delta$": (k, np.full_like(k, p["n"] + p["delta"]), config.ROJO),
                       "Solow ($\\alpha=0.33$): $s\\,f(k)/k$": (k, p["s"] * _solow.f(k, A_solow, 0.33) / k, config.GRIS)},
            "anotacion": (f"$\\gamma = sA - (n{{+}}\\delta) = {p['s']:.2f}\\times{p['A']:.2f} - "
                          f"{p['n'] + p['delta']:.2f} = {100 * g:.2f}\\%$\n"
                          "$sA$ no baja con $k$; la curva de Solow sí: esa es TODA la diferencia")}


def _resultados(p):
    g = _gamma(p)
    t, k = _tray(p)
    return {"γ = sA − (n+δ) (%)": 100 * g,
            "crecimiento en t=1 (%)": 100 * (k[1] / k[0] - 1),
            "crecimiento en el último período (%)": 100 * (k[-1] / k[-2] - 1),
            "k al final": float(k[-1]),
            "¿existe k*?": 0.0,
            "duplicaciones de y por siglo": 100 * float(np.log2(1 + g))}


def _ecuaciones_calibradas(p):
    g = _gamma(p)
    return [f"$y = {p['A']:.2f}\\,k$",
            f"$\\gamma = {p['s']:.2f} \\times {p['A']:.2f} - {p['n'] + p['delta']:.2f} = {100 * g:.2f}\\%$",
            f"$k_t = {p['k0']:.1f}\\,(1{'+' if g >= 0 else ''}{g:.4f})^t$"]


_P0 = {"s": 0.20, "A": 0.35, "n": 0.01, "delta": 0.05, "k0": 1.0, "T": 80.0}


def _v_crecimiento_constante():
    t, k = _tray(_P0, T=500)
    tasas = k[1:] / k[:-1] - 1
    g = _gamma(_P0)
    return bool(np.all(np.abs(tasas - g) < 1e-12)), (f"la tasa de crecimiento es EXACTAMENTE γ={100 * g:.2f}% "
                                                     "en todos los períodos: sin transición, sin freno")


def _v_ahorro_compra_crecimiento():
    g1, g2 = _gamma(_P0), _gamma(dict(_P0, s=0.30))
    return g2 > g1, (f"s: 0.20→0.30 sube γ de {100 * g1:.2f}% a {100 * g2:.2f}% PARA SIEMPRE: "
                     "el anti-Solow — aquí la política de ahorro sí mueve el crecimiento")


def _v_sin_convergencia():
    _, k_pobre = _tray(_P0, T=500, k0=1.0)
    _, k_rico = _tray(_P0, T=500, k0=8.0)
    razones = k_rico / k_pobre
    return bool(np.all(np.abs(razones - 8.0) < 1e-9)), ("el rico queda 8 veces arriba PARA SIEMPRE: "
                                                        "sin rendimientos decrecientes no hay ventaja del atraso")


def _v_decadencia():
    g = _gamma(dict(_P0, s=0.15))
    return g < 0, (f"con s=0.15, γ={100 * g:.2f}%<0: la economía se ENCOGE por siempre — "
                   "en AK no hay piso de equilibrio que te sostenga")


MODELO = Modelo(
    id="m32", nivel=5,
    nombre="Crecimiento endógeno (modelo AK)",
    xlabel="Capital por trabajador ($k$)", ylabel="$s\\,f(k)/k$  y  $n + \\delta$",
    parametros=[
        Parametro("s", _P0["s"], 0.05, 0.5, 0.01, "Tasa de ahorro s", grupo="conducta",
                  definicion="aquí SÍ compra crecimiento permanente"),
        Parametro("A", _P0["A"], 0.1, 0.6, 0.01, "Productividad A", grupo="tecnología",
                  definicion="rendimiento constante del capital amplio"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n", grupo="filtraciones",
                  unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ", grupo="filtraciones",
                  unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
        Parametro("k0", _P0["k0"], 0.5, 10.0, 0.5, "Capital inicial k0", grupo="historia",
                  definicion="capital por trabajador con que parte la economía"),
        Parametro("T", _P0["T"], 20, 150, 5, "Períodos simulados", grupo="historia", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Y si el capital NO tuviera rendimientos decrecientes — puede la acumulación sola sostener el crecimiento?",
        variables=[("k", "capital AMPLIO (físico+humano+conocimiento) — endógena"),
                   ("γ", "tasa de crecimiento — por fin ENDÓGENA (función de s)"),
                   ("k*", "no existe: el sistema nunca se detiene")],
        derivacion=["y = A\\,k \\;\\Rightarrow\\; \\frac{y}{k} = A",
                    "\\gamma = \\frac{\\Delta k}{k} = s\\,\\frac{y}{k} - (n+\\delta) = s\\,A - (n+\\delta)",
                    "k_t = k_0\\,(1+\\gamma)^t, \\quad y_t = y_0\\,(1+\\gamma)^t"],
        contexto=("m29 dejó el crecimiento sin teoría: g era exógeno. La primera ola de modelos de crecimiento "
                  "endógeno (Romer 1986, Lucas 1988, Rebelo 1991; Barro y Sala-i-Martin, p. 19) respondió así: si el "
                  "capital se entiende AMPLIO — físico y humano —, sus rendimientos pueden no decrecer y la "
                  "acumulación misma sostiene el crecimiento. El modelo AK es esa idea en su esqueleto."),
        autores=("Romer (1986), Lucas (1988) y Rebelo (1991), la primera ola del crecimiento endógeno, citados por "
                 "Barro y Sala-i-Martin (p. 19)."),
        supuestos=[
            "α = 1 EXACTO: el capital amplio no sufre rendimientos decrecientes — el filo de navaja del modelo.",
            "s exógena, como en Solow.",
            "Sin transición: el modelo vive permanentemente en su senda de crecimiento.",
        ],
        ecuaciones=[
            Ecuacion("y = A\\,k", "producción lineal en el capital amplio",
                     "duplicar el capital (máquinas + saberes + organización) duplica el producto: las ideas que "
                     "acompañan a las máquinas no se agotan.",
                     fuente=Fuente(150, "63", 82, "The simplest version of a production function without diminishing returns",
                                   "Y = AK; por trabajador, y = Ak"), numero="(1.59)",
                     relacion="literal"),
            Ecuacion("\\gamma = s\\,A - (n+\\delta)", "crecimiento endógeno",
                     "la tasa de crecimiento es una DECISIÓN social: más ahorro, mejor A institucional, menos "
                     "filtraciones — todo mueve γ permanentemente.",
                     fuente=Fuente(150, "64", 83, "all the per capita variables in the model always grow at the same",
                                   "γ* = sA − (n + δ)"), numero="(1.60)",
                     relacion="literal",
                     notacion="γ* → γ"),
        ],
        intuicion=("Solow y AK difieren en UNA letra (α<1 vs α=1) y en todo lo demás: en Solow el ahorro compra "
                   "nivel; en AK compra crecimiento. La figura lo muestra: con el mismo k0 las dos economías ahorran "
                   "lo mismo por unidad de capital; al crecer k, la curva de Solow baja hasta cortar n+δ y la recta "
                   "sA no. La pregunta empírica decisiva es cuál α describe al capital amplio."),
        equilibrio=("No hay k*: el 'equilibrio' es la propia senda exponencial "
                    "(verificado: γ exacto todos los períodos). Sin fuerza "
                    "estabilizadora, γ<0 significa decadencia perpetua — AK no tiene "
                    "piso ni techo."),
        limitaciones=[
            "Filo de navaja: con α=0.99 vuelve Solow (a largo plazo); con α=1.01 el crecimiento EXPLOTA — la linealidad exacta es increíblemente exigente.",
            "Predice CERO convergencia (razón constante, verificado), en contra de la evidencia de convergencia "
            "condicional (Barro y Sala-i-Martin, p. 226).",
            "Con A constante no dice de dónde sale la productividad del capital amplio.",
        ],
        evolucion=("AK es el extremo puro; el término medio es m33 (capital humano: α+β≈2/3, convergencia lenta pero "
                   "real). Las ideas no rivales y la I+D quedan fuera del nivel."),
        fuentes=[Fuente(150, "63", 82, "The key property of this class of endogenous-growth models is the absence of diminishing returns",
                        "Y = AK y la ausencia de rendimientos decrecientes"),
                 Fuente(995, "442", 436, "esta tasa es constante independientemente del valor del stock de capital",
                        "γ = sA − (n + δ)")],
        graficos=[FuenteGrafica("reproduce", Fuente(150, "64", 83, "The AK Model",
                                       "la recta sA y la recta n + δ"),
                                "Figure 1.12",
                                ejes="k en abscisas; sA y n + δ en ordenadas",
                                como="Las dos rectas horizontales; se añade la curva s·f(k)/k de Solow (figura "
                                     "1.4) como contraste.")],
    ),
    escenarios=[
        Escenario("mas_ahorro_mas_crecimiento", "s: 0.20 → 0.30",
                  {"s": 0.30},
                  "γ salta de 1.0% a 4.5% PARA SIEMPRE: en AK la política de ahorro "
                  "es política de crecimiento — el anti-m26.",
                  cadena=["↑s", "más inversión en capital amplio", "sin rendimientos decrecientes que frenen",
                          "↑γ permanente", "el nivel Y la pendiente suben"],
                  fuente=Fuente(150, "65", 84, "a higher saving rate, s, leads to a higher rate of long-run per capita growth",
                                "s mayor, γ mayor para siempre")),
        Escenario("decadencia", "economía que ahorra poco (s = 0.15)",
                  {"s": 0.15},
                  "γ = −0.75%: se encoge por siempre — sin k* no hay red de "
                  "seguridad; el estancamiento es acumulativo.",
                  cadena=["s·A < n+δ", "la inversión no repone el capital amplio",
                          "γ < 0", "decadencia perpetua (sin piso de equilibrio)"],
                  fuente=Fuente(150, "64", 83, "is a horizontal line at the level",
                                "si sA < n + δ, k̇/k < 0 para todo k")),
        Escenario("mejora_institucional", "A sube de 0.35 a 0.42",
                  {"A": 0.42},
                  "γ pasa de 1.0% a 2.4%: en AK cualquier mejora de eficiencia es "
                  "crecimiento permanente, no un salto de nivel.",
                  cadena=["↑A", "cada unidad de capital amplio rinde más",
                          "↑γ = sA−(n+δ)", "crecimiento permanente (vs salto de nivel en m26)"],
                  fuente=Fuente(150, "65", 84, "raises A), then the long-run growth rate is higher",
                                "A mayor, γ mayor")),
    ],
    verificaciones=[
        Verificacion("crecimiento exactamente constante (γ, sin freno)", _v_crecimiento_constante),
        Verificacion("el ahorro compra CRECIMIENTO (anti-Solow)", _v_ahorro_compra_crecimiento),
        Verificacion("cero convergencia: el ratio rico/pobre no se mueve", _v_sin_convergencia),
        Verificacion("sin piso: γ<0 es decadencia perpetua", _v_decadencia),
    ],
    notas="Una letra de diferencia con Solow (α=1) y otra filosofía de política: aquí el crecimiento se ELIGE.",
)
