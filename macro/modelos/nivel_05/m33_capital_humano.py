"""simuladores/macro/modelos/nivel_05/m33_capital_humano.py — capital humano y crecimiento (Solow aumentado) — nivel 5.

Mankiw, Romer y Weil (1992): dos capitales que se acumulan,
  y = k^α·h^β ;  Δk = s_k·y − (n+g+δ)k ;  Δh = s_h·y − (n+g+δ)h
Estados estacionarios (por trabajador efectivo):
  k* = (s_k^{1−β} s_h^{β} / (n+g+δ))^{1/(1−α−β)} ;  h* análogo.
Con α+β ≈ 2/3 el capital "amplio" pesa mucho pero AÚN decrece: hay
convergencia, pero lenta (λ = (1−α−β)(n+g+δ) ≈ 2.7%), cerca del 2% observado.

Procedencia: Acemoglu (pp. 100-108) y Barro y Sala-i-Martin (pp. 60-61), que
exponen a Mankiw, Romer y Weil, en la biblioteca (las citas, en la ficha);
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _ngd(p):
    return p["n"] + p["g"] + p["delta"]


def _ee(p):
    ngd = _ngd(p)
    expo = 1 / (1 - p["alpha"] - p["beta"])
    k = (p["s_k"] ** (1 - p["beta"]) * p["s_h"] ** p["beta"] / ngd) ** expo
    h = (p["s_k"] ** p["alpha"] * p["s_h"] ** (1 - p["alpha"]) / ngd) ** expo
    return k, h, k ** p["alpha"] * h ** p["beta"]


def _tray(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    ngd = _ngd(p)
    k = np.empty(T + 1); h = np.empty(T + 1)
    k[0], h[0] = p["k0"], p["h0"]
    for t in range(T):
        y = k[t] ** p["alpha"] * h[t] ** p["beta"]
        k[t + 1] = k[t] + p["s_k"] * y - ngd * k[t]
        h[t + 1] = h[t] + p["s_h"] * y - ngd * h[t]
    return np.arange(T + 1), k, h, k ** p["alpha"] * h ** p["beta"]


def _curvas(p):
    _, kt, ht, _ = _tray(p)
    ks, hs, ys = _ee(p)
    ngd = _ngd(p)
    k = np.linspace(0.02, 1.6, 300) * max(ks, float(kt.max()))
    h_k0 = (ngd * k ** (1 - p["alpha"]) / p["s_k"]) ** (1 / p["beta"])      # k̇ = 0
    h_h0 = (p["s_h"] * k ** p["alpha"] / ngd) ** (1 / (1 - p["beta"]))      # ḣ = 0
    v = h_k0 <= 1.6 * max(hs, float(ht.max()))
    return {"lineas": {"$\\dot{k} = 0$": (k[v], h_k0[v], config.AZUL2),
                       "$\\dot{h} = 0$": (k, h_h0, config.VERDE),
                       "trayectoria $(k_t, h_t)$": (kt, ht, config.ROJO)},
            "equilibrio": (ks, hs),
            "anotacion": (f"$k^*={ks:.2f}$, $h^*={hs:.2f}$, $y^*={ys:.2f}$\n"
                          f"$\\lambda = (1-\\alpha-\\beta)(n{{+}}g{{+}}\\delta) = "
                          f"{(1 - p['alpha'] - p['beta']) * _ngd(p):.3f}$: convergencia LENTA")}


def _resultados(p):
    ks, hs, ys = _ee(p)
    t, k, h, y = _tray(p)
    return {"k* (físico)": ks, "h* (humano)": hs, "y*": ys,
            "y actual (fin de simulación)": float(y[-1]),
            "λ de convergencia": (1 - p["alpha"] - p["beta"]) * _ngd(p),
            "razón h*/k*": hs / ks,
            "y* si s_h fuera 0.05": _ee(dict(p, s_h=0.05))[2]}


def _ecuaciones_calibradas(p):
    ks, hs, ys = _ee(p)
    return [f"$y = k^{{{p['alpha']:.2f}}}\\,h^{{{p['beta']:.2f}}}$",
            f"$\\dot k = {p['s_k']:.2f}\\,y - {_ngd(p):.3f}\\,k, \\quad "
            f"\\dot h = {p['s_h']:.2f}\\,y - {_ngd(p):.3f}\\,h$",
            f"$\\lambda = (1-{p['alpha']:.2f}-{p['beta']:.2f}) \\times {_ngd(p):.3f} "
            f"= {(1 - p['alpha'] - p['beta']) * _ngd(p):.4f}$",
            f"$k^* = {ks:.2f}, \\quad h^* = {hs:.2f}, \\quad y^* = {ys:.2f}$"]


_P0 = {"s_k": 0.20, "s_h": 0.10, "alpha": 0.33, "beta": 0.33,
       "n": 0.01, "g": 0.02, "delta": 0.05, "k0": 1.0, "h0": 1.0, "T": 120.0}


def _v_punto_fijo():
    ks, hs, ys = _ee(_P0)
    _, k, h, y = _tray(_P0, T=5000)
    ok = abs(k[-1] - ks) < 1e-6 and abs(h[-1] - hs) < 1e-6
    return ok, (f"la iteración 2D converge exactamente a las fórmulas cerradas "
                f"(k*={ks:.3f}, h*={hs:.3f}): el sistema de dos capitales es estable")


def _v_educacion_paga():
    y1 = _ee(_P0)[2]
    y2 = _ee(dict(_P0, s_h=0.20))[2]
    return y2 > 1.8 * y1, (f"duplicar la inversión educativa (s_h: 0.10→0.20) casi duplica y* "
                           f"({y1:.2f}→{y2:.2f}): con β=1/3 la educación es tan motor como las máquinas")


def _v_convergencia_lenta():
    lam = (1 - _P0["alpha"] - _P0["beta"]) * _ngd(_P0)
    lam_solow = (1 - _P0["alpha"]) * _ngd(_P0)
    ok = lam < lam_solow and 0.02 < lam < 0.04
    return ok, (f"λ={lam:.3f} (vs {lam_solow:.3f} sin capital humano): la mitad de rápido, "
                "cerca del ~2% anual observado — la anomalía de m27, casi resuelta")


def _v_complementariedad():
    # invertir solo en máquinas sin educación rinde menos que balancear
    y_solo_k = _ee(dict(_P0, s_k=0.25, s_h=0.05))[2]
    y_balance = _ee(dict(_P0, s_k=0.15, s_h=0.15))[2]
    return y_balance > y_solo_k, (f"mismo esfuerzo total (0.30): balanceado y*={y_balance:.2f} > "
                                  f"solo-máquinas y*={y_solo_k:.2f} — k y h son complementarios")


MODELO = Modelo(
    id="m33", nivel=5,
    nombre="Capital humano y crecimiento (Solow aumentado)",
    xlabel="Capital físico ($k$)", ylabel="Capital humano ($h$)",
    parametros=[
        Parametro("s_h", _P0["s_h"], 0.02, 0.35, 0.01, "Inversión educativa s_h", grupo="conducta",
                  definicion="fracción del ingreso invertida en capital humano"),
        Parametro("s_k", _P0["s_k"], 0.05, 0.4, 0.01, "Inversión física s_k", grupo="conducta",
                  definicion="fracción invertida en máquinas e infraestructura"),
        Parametro("beta", _P0["beta"], 0.2, 0.45, 0.01, "Participación del capital humano β", grupo="tecnología",
                  definicion="elasticidad del producto respecto del capital humano"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.45, 0.01, "Participación del capital físico α", grupo="tecnología",
                  definicion="elasticidad del producto respecto del capital físico"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n", grupo="filtraciones",
                  unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("g", _P0["g"], 0.0, 0.04, 0.005, "Progreso técnico g", grupo="filtraciones", unidad="por período",
                  definicion="crecimiento de la eficiencia del trabajo"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ", grupo="filtraciones",
                  unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
        Parametro("k0", _P0["k0"], 0.2, 8.0, 0.2, "Capital físico inicial", grupo="historia",
                  definicion="capital físico por trabajador efectivo en el período 0"),
        Parametro("h0", _P0["h0"], 0.2, 8.0, 0.2, "Capital humano inicial", grupo="historia",
                  definicion="capital humano por trabajador efectivo en el período 0"),
        Parametro("T", _P0["T"], 40, 250, 10, "Períodos simulados", grupo="historia", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto de las diferencias de ingreso entre países explican la educación y las máquinas juntas?",
        variables=[("k, h", "capital físico y humano — endógenas (dos acumulaciones)"),
                   ("y", "ingreso por trabajador efectivo — endógena"),
                   ("s_k, s_h", "las DOS decisiones de inversión de una sociedad"),
                   ("α+β", "peso del capital amplio — decide la velocidad de todo")],
        derivacion=["y = k^{\\alpha}\\,h^{\\beta}",
                    "\\dot{k} = s_k\\,y - (n+g+\\delta)\\,k = 0, \\;\\; \\dot{h} = s_h\\,y - (n+g+\\delta)\\,h = 0 \\;\\Rightarrow\\; \\frac{h^*}{k^*} = \\frac{s_h}{s_k}",
                    "(n+g+\\delta)\\,k^* = s_k\\,(k^*)^{\\alpha+\\beta}\\,\\Big(\\frac{s_h}{s_k}\\Big)^{\\beta}",
                    "k^* = \\Big(\\frac{s_k^{1-\\beta} s_h^{\\beta}}{n+g+\\delta}\\Big)^{\\frac{1}{1-\\alpha-\\beta}}"],
        contexto=("Frente al crecimiento endógeno (m32), Mankiw, Romer y Weil (1992) hicieron la pregunta contraria: "
                  "¿y si a Solow solo le faltaba UN factor? Con capital humano — educación acumulable como las "
                  "máquinas — su regresión explica cerca de 78% de las diferencias de ingreso por habitante entre "
                  "países (Acemoglu, p. 108; con datos posteriores, menos), y la convergencia se vuelve lenta, cerca "
                  "del 2% observado."),
        autores=("Mankiw, Romer y Weil (1992), por Acemoglu (cap. 3) y Barro y Sala-i-Martin (pp. 60-61)."),
        supuestos=[
            "El capital humano se ACUMULA como el físico (invirtiendo ingreso) y se deprecia igual.",
            "α+β < 1: el capital amplio pesa mucho (≈2/3) pero AÚN decrece — ni Solow puro ni AK.",
            "Misma tecnología g exógena para todos (la parte de m29 que sigue sin teoría).",
        ],
        ecuaciones=[
            Ecuacion("y = k^{\\alpha}\\,h^{\\beta}", "producción con dos capitales",
                     "máquinas y educación son factores SEPARADOS y complementarios: cada uno con rendimientos "
                     "decrecientes propios, potentes en conjunto.",
                     fuente=Fuente(1523, "103", 115, "suppose that the aggregate production function is",
                                   "ŷ = k^α h^β"), numero="(3.18)",
                     relacion="literal",
                     notacion="por unidad de trabajo efectivo"),
            Ecuacion("\\dot{k} = s_k\\,k^{\\alpha} h^{\\beta} - (n+g+\\delta)\\,k", "acumulación de capital físico",
                     "la fracción s_k del producto se invierte en capital físico.",
                     fuente=Fuente(150, "60", 79, "they assume that the investment rates in the two forms of capital",
                                   "k̂̇ = sk Ã k̂^{α−1} ĥ^η − (δ + n + x)"), numero="(1.55)",
                     relacion="algebra", pasos="(1.55) multiplicada por k̂, con Ã = 1",
                     notacion="η → β; x → g; por unidad de trabajo efectivo"),
            Ecuacion("\\dot{h} = s_h\\,k^{\\alpha} h^{\\beta} - (n+g+\\delta)\\,h", "acumulación de capital humano",
                     "la fracción s_h del producto se invierte en educación.",
                     fuente=Fuente(150, "61", 80, "is another exogenous constant",
                                   "ĥ̇ = sh Ã k̂^α ĥ^{η−1} − (δ + n + x)"), numero="(1.56)",
                     relacion="algebra", pasos="(1.56) multiplicada por ĥ, con Ã = 1",
                     notacion="η → β; x → g; por unidad de trabajo efectivo"),
            Ecuacion("\\lambda = (1-\\alpha-\\beta)\\,(n+g+\\delta)", "la velocidad reconciliada",
                     "con α+β=2/3, λ≈2.7%: la convergencia lenta que m27 no podía explicar con α=1/3 — el capital "
                     "amplio hace largos los largos plazos.",
                     fuente=Fuente(150, "60", 79, "an expression for the convergence coefficient in the steady state",
                                   "β* = (1 − α − η)(δ + n + x)"), numero="(1.54)",
                     relacion="literal",
                     notacion="β* → λ; η → β; x → g"),
        ],
        intuicion=("Entre Solow (α=1/3, converge rápido) y AK (α=1, no converge nunca) está α+β≈2/3: converge "
                   "despacio. Las máquinas sin escuelas rinden menos y las escuelas sin máquinas también "
                   "(complementariedad verificada): la política de crecimiento es una CARTERA, no una bala de plata."),
        equilibrio=("Sistema 2D con punto fijo (k*, h*) único; la simulación llega a las fórmulas (verificado): la "
                    "lógica de Solow sobrevive con dos capitales — mientras α+β<1."),
        limitaciones=[
            "Mide la educación por la inversión, no por su CALIDAD.",
            "La regresión no identifica la causalidad: si la tecnología se correlaciona con la inversión, el ajuste "
            "atribuye de más a los capitales (Acemoglu, p. 108).",
            "h como 'stock' individual ignora externalidades del conocimiento: si existen, el mundo se acerca a m32.",
            "g sigue exógeno: el modelo explica NIVELES y transiciones, no la frontera tecnológica.",
        ],
        evolucion=("Cierra el nivel 5: con α+β≈2/3 el modelo de Solow se acerca a la velocidad observada. Queda "
                   "fuera lo que el nivel no explica, g. El nivel 6 pasa al dinero."),
        fuentes=[Fuente(1523, "100", 112, "in the augmented Solow model with human capital, there exists a unique steady-state equilibrium",
                        "el Solow aumentado de Mankiw, Romer y Weil: (k*, h*) único"),
                 Fuente(150, "60", 79, "expression for the convergence coefficient in the steady state",
                        "λ = (1 − α − β)(n + g + δ); la obra escribe η y x")],
        graficos=[FuenteGrafica("reproduce", Fuente(1523, "103", 115, "Dynamics of physical capital-labor and human capital-labor ra",
                                       "los lugares k̇ = 0 y ḣ = 0"),
                                "Figure 3.2",
                                ejes="k en abscisas; h en ordenadas",
                                como="Los dos lugares crecientes, su cruce (k*, h*) y una trayectoria hacia él.")],
    ),
    escenarios=[
        Escenario("apuesta_educativa", "duplicar la inversión en educación (s_h: 0.10→0.20)",
                  {"s_h": 0.20},
                  "y* casi se duplica (+96%): con β = α la educación rinde tanto como las máquinas — pero tarda "
                  "(λ≈2.7%, semivida de unos 25 períodos).",
                  cadena=["↑s_h", "h se acumula despacio",
                          "y sube con h", "más ingreso financia también más k",
                          "y* casi el doble, a largo plazo"],
                  fuente=Fuente(1523, "102", 114, "will translate into higher normalized output per capita",
                                "s_h mayor, y* mayor")),
        Escenario("solo_maquinas", "todo a lo físico: s_k=0.25, s_h=0.05",
                  {"s_k": 0.25, "s_h": 0.05},
                  "y* = 1.92 frente a 3.39 con el MISMO esfuerzo total repartido por igual: con poco h, cada máquina "
                  "rinde menos.",
                  cadena=["↑s_k con ↓s_h", "k abundante, h escaso",
                          "rendimiento de k cae (falta h complementario)", "y* menor que balanceado"],
                  fuente=Fuente(1523, "104", 116, "The same applies for a higher saving rate in human capital",
                                "k* y h* dependen de las dos tasas (3.19)")),
        Escenario("cartera_balanceada", "mismo esfuerzo total, repartido: s_k=s_h=0.15",
                  {"s_k": 0.15, "s_h": 0.15},
                  "con α=β, el reparto simétrico maximiza y* para un esfuerzo dado: "
                  "la política de crecimiento como problema de cartera.",
                  cadena=["s_k = s_h", "k y h crecen a la par", "ningún factor estrangula al otro",
                          "y* máximo para el esfuerzo total dado"],
                  fuente=Fuente(1523, "104", 116, "This expression shows that the relative contributions of the saving rates for physical and",
                                "(3.20): con α = β, las dos tasas pesan igual")),
    ],
    verificaciones=[
        Verificacion("punto fijo 2D: iteración = fórmulas cerradas", _v_punto_fijo),
        Verificacion("la educación paga: ↑s_h casi duplica y*", _v_educacion_paga),
        Verificacion("λ ≈ 2-3%: convergencia lenta, cerca de la observada", _v_convergencia_lenta),
        Verificacion("complementariedad: balancear > solo máquinas", _v_complementariedad),
    ],
    notas="Solow con la escuela: α+β≈2/3 acerca la teoría a los datos. Cierra el nivel 5.",
)
