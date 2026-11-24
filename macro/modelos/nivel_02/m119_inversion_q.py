"""simuladores/macro/modelos/nivel_02/m119_inversion_q.py — inversión: costo de uso, costos de ajuste y la q de Tobin (nivel 2).

El modelo de Barro y Sala-i-Martin (§3.2) con tasa de interés dada y costos de ajuste φ(î/k̂) = (b/2)(î/k̂):
  î/k̂ = (q − 1)/b                                                     (3.36)
  dk̂/dt = [(q − 1)/b − (x + n + δ)]·k̂                                 (3.37)
  dq/dt = (r + δ)·q − [f'(k̂) + (q − 1)²/2b]                           (3.38)
con f(k̂) = A·k̂^α. Sin costos de ajuste, f'(k̂) = r + δ: el costo de uso. El brazo estable se calcula eliminando el tiempo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_ALFA, _X, _N = 0.75, 0.02, 0.01                      # los valores de la obra (p. 158)


def _g(p):
    return _X + _N + p["delta"]


def _estado(p):
    """(k*, q*) de (3.39) y (3.41)."""
    f = p["r"] + p["delta"] + p["b"] * _g(p) * (p["r"] + p["delta"] - _g(p) / 2)
    return (_ALFA * p["A"] / f) ** (1 / (1 - _ALFA)), 1 + p["b"] * _g(p)


def _fp(p, k):
    return _ALFA * p["A"] * k ** (_ALFA - 1)


def _dq(p, k, q):
    return (p["r"] + p["delta"]) * q - _fp(p, k) - (q - 1) ** 2 / (2 * p["b"])


def _dlnk(p, q):
    return (q - 1) / p["b"] - _g(p)


def _beta(p):
    """Velocidad de convergencia: el valor propio negativo del sistema en (ln k̂, q), con el signo cambiado."""
    f, c = _fp(p, _estado(p)[0]), p["r"] + p["delta"] - _g(p)
    return float((np.sqrt(c * c + 4 * (1 - _ALFA) * f / p["b"]) - c) / 2)


def _brazo(p, hasta, n=240):
    """Brazo estable de k* a k = hasta: (k, q), por Runge-Kutta en el logaritmo de la distancia."""
    k, q = _estado(p)
    sg, fin = np.sign(np.log(hasta / k)), np.log(abs(np.log(hasta / k)))
    w, pend = np.log(1e-4), -_beta(p) * p["b"]                              # dq/d ln k en k*: del vector propio estable
    h = (fin - w) / n

    def der(v, y):
        d = sg * np.exp(v)
        return _dq(p, k * np.exp(d), y) / _dlnk(p, y) * d
    y, ks, qs = q + pend * sg * 1e-4, [k], [q]
    for _ in range(n):
        a1 = der(w, y)
        a2 = der(w + h / 2, y + h / 2 * a1)
        a3 = der(w + h / 2, y + h / 2 * a2)
        a4 = der(w + h, y + h * a3)
        y, w = y + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6, w + h
        ks.append(k * np.exp(sg * np.exp(w)))
        qs.append(y)
    return np.array(ks), np.array(qs)


_P0 = {"r": 0.06, "b": 2.0, "A": 1.0, "delta": 0.05, "k0": 0.5}
_KREF = _estado(_P0)[0]                               # k* de la calibración de partida: la unidad del eje


def _q0(p):
    k = p["k0"] * _KREF
    return _estado(p)[1] if abs(np.log(k / _estado(p)[0])) < 1e-6 else float(_brazo(p, k)[1][-1])


def _resultados(p):
    k, q = _estado(p)
    q0, b = _q0(p), _beta(p)
    uso = p["r"] + p["delta"]
    return {"capital estacionario (veces el de partida)": k / _KREF, "q estacionaria": q, "q de hoy": q0,
            "inversión bruta de hoy î/k̂ (% al año)": 100 * (q0 - 1) / p["b"], "inversión estacionaria (% al año)": 100 * _g(p),
            "costo de uso sin costos de ajuste r + δ (%)": 100 * uso, "producto marginal estacionario (%)": 100 * _fp(p, k),
            "capital sin costos de ajuste (veces el de partida)": float((_ALFA * p["A"] / uso) ** (1 / (1 - _ALFA)) / _KREF),
            "velocidad de convergencia (% al año)": 100 * b}


def _curvas(p):
    k, q = _estado(p)
    k0 = p["k0"] * _KREF
    lo, hi = 0.8 * min(k, k0), 1.2 * max(k, k0)
    a, b = _brazo(p, lo), _brazo(p, hi)
    ks, qs = np.concatenate([a[0][::-1], b[0][1:]]), np.concatenate([a[1][::-1], b[1][1:]])
    z = np.linspace(max(0.05, qs.min() - 0.1), qs.max() + 0.1, 240)          # q̇ = 0: se da q y se despeja k
    f = (p["r"] + p["delta"]) * z - (z - 1) ** 2 / (2 * p["b"])
    with np.errstate(all="ignore"):
        kz = np.where(f > 0, (_ALFA * p["A"] / np.maximum(f, 1e-9)) ** (1 / (1 - _ALFA)), np.nan)
    kz = np.where((kz >= lo) & (kz <= hi), kz, np.nan)
    if np.isnan(kz).all():
        kz = np.full_like(z, k)
    R = _resultados(p)
    return {"lineas": {"$d\\hat{k}/dt = 0$": (np.array([lo, hi]) / _KREF, np.array([q, q]), config.VERDE),
                       "$dq/dt = 0$": (kz / _KREF, np.where(np.isnan(kz), np.nan, z), config.AZUL2),
                       "brazo estable": (ks / _KREF, qs, config.ROJO)},
            "puntos": [(k / _KREF, q, "estacionario")] + ([(p["k0"], R["q de hoy"], "hoy")] if abs(np.log(k / k0)) > 0.05 else []),
            "anotacion": (f"$q^* = {q:.2f}$, q de hoy {R['q de hoy']:.2f}\ninversión {R['inversión bruta de hoy î/k̂ (% al año)']:.1f} % "
                          f"(estacionaria {100 * _g(p):.1f} %)\nconvergencia {R['velocidad de convergencia (% al año)']:.1f} % al año")}


def _ecuaciones_calibradas(p):
    k, q = _estado(p)
    return [f"$\\hat{{\\imath}}/\\hat{{k}} = (q - 1)/{p['b']:.2f}$".replace("\\imath", "i"),
            f"$q^* = 1 + {p['b']:.2f} \\cdot {_g(p):.3f} = {q:.3f}$",
            f"$f'(\\hat{{k}}^*) = {p['r'] + p['delta']:.3f} + {p['b']:.2f} \\cdot {_g(p):.3f}\\,[{p['r'] + p['delta']:.3f} - {_g(p) / 2:.3f}] = {_fp(p, k):.4f}$",
            f"$\\beta = {100 * _beta(p):.2f}$ % al año"]


def _v_barro():
    """Velocidades publicadas (p. 158 y nota 9): 0,16 con b = 1, 0,11 con b = 2, 0,09 con b = 3 y 0,025 con b enorme; q* = 1,08 y 1,80."""
    v = [_beta(dict(_P0, b=x)) for x in (1.0, 2.0, 3.0, 1e7)]
    q = [_estado(dict(_P0, b=x))[1] for x in (1.0, 10.0)]
    return np.allclose(v[:3], [0.16, 0.11, 0.09], atol=5e-3) and abs(v[3] - 0.025) < 5e-4 and np.allclose(q, [1.08, 1.80]), ", ".join(f"{x:.3f}" for x in v) + f"; q* {q[0]:.2f} y {q[1]:.2f}"


def _v_estado():
    """En (k*, q*) nada se mueve, y con b casi cero el producto marginal es el costo de uso r + δ."""
    peor = 0.0
    for c in ({}, {"r": 0.08, "b": 5.0}, {"A": 1.1, "delta": 0.04}):
        p = dict(_P0, **c)
        k, q = _estado(p)
        peor = max(peor, abs(_dq(p, k, q)), abs(_dlnk(p, q)))
    p = dict(_P0, b=1e-6)
    return peor < 1e-12 and abs(_fp(p, _estado(p)[0]) - 0.11) < 1e-6, f"derivadas {peor:.0e}; sin costos f' = {100 * _fp(p, _estado(p)[0]):.3f} %"


def _v_valor():
    """q es el valor presente de lo que rinde una unidad de capital en el brazo: integral de e^(−(r+δ)t)·[f' + (q−1)²/2b] (de 3.38)."""
    ks, qs = _brazo(_P0, 0.4 * _estado(_P0)[0], 1200)
    ks, qs = ks[::-1], qs[::-1]
    dt = np.diff(np.log(ks[:-1])) / _dlnk(_P0, (qs[:-2] + qs[1:-1]) / 2)       # tiempo entre puntos del brazo, hasta casi k*
    t = np.concatenate([[0], np.cumsum(dt)])
    u = np.exp(-0.11 * t) * (_fp(_P0, ks[:-1]) + (qs[:-1] - 1) ** 2 / (2 * _P0["b"]))
    v = float(np.sum((u[1:] + u[:-1]) / 2 * dt) + np.exp(-0.11 * t[-1]) * qs[-2])
    return abs(v / qs[0] - 1) < 2e-4, f"valor presente {v:.4f}, q del brazo {qs[0]:.4f}"


def _v_brazo():
    """El brazo baja siempre: con poco capital q > q* y con mucho q < q*; y siguiendo el sistema en el tiempo desde él se llega a k*."""
    ks, qs = _brazo(_P0, 0.3 * _KREF)
    k2, q2 = _brazo(_P0, 2 * _KREF)
    k, q, T, n = ks[-1], qs[-1], 60.0, 6000
    for _ in range(n):
        h = T / n
        a = (k * _dlnk(_P0, q), _dq(_P0, k, q))
        m = (k + h / 2 * a[0], q + h / 2 * a[1])
        k, q = k + h * m[0] * _dlnk(_P0, m[1]), q + h * _dq(_P0, *m)
    return np.all(np.diff(qs) > 0) and np.all(np.diff(q2) < 0) and abs(k / _KREF - 1) < 0.01, f"a los 60 años, k = {k / _KREF:.4f} veces k*"


def _v_interes():
    """Bajar el interés o subir la productividad sube q de inmediato con el mismo capital, y el capital a la larga."""
    R = [_resultados(dict(_P0, k0=1.0, **c)) for c in ({}, {"r": 0.05}, {"A": 1.1})]
    ok = all(R[i]["q de hoy"] > R[0]["q de hoy"] and R[i]["capital estacionario (veces el de partida)"] > 1.05 for i in (1, 2)) and abs(R[0]["q de hoy"] - 1.16) < 1e-9
    return ok, f"q de hoy: {R[0]['q de hoy']:.3f}; con r = 5 %, {R[1]['q de hoy']:.3f}; con A = 1,1, {R[2]['q de hoy']:.3f}"


MODELO = Modelo(
    id="m119", nivel=2, nombre="Inversión: costo de uso, costos de ajuste y q de Tobin",
    xlabel="Capital por trabajador efectivo (veces el estacionario de partida)", ylabel="Valor de una unidad de capital ($q$)",
    parametros=[
        Parametro("r", _P0["r"], 0.05, 0.08, 0.0025, "Tasa de interés real r", grupo="mercado", unidad="por año",
                  definicion="lo que rinde el dinero en otra parte; la fija el mundo"),
        Parametro("A", _P0["A"], 0.9, 1.1, 0.01, "Productividad A", grupo="empresa", unidad="",
                  definicion="cuánto se produce con el mismo capital: sube con la demanda o la técnica"),
        Parametro("b", _P0["b"], 0.5, 6, 0.25, "Costo de ajuste b", grupo="empresa", unidad="",
                  definicion="cuánto encarece instalar capital deprisa; con 0 la inversión saltaría"),
        Parametro("delta", _P0["delta"], 0.04, 0.06, 0.0025, "Depreciación δ", grupo="empresa", unidad="por año",
                  definicion="fracción del capital que se gasta cada año"),
        Parametro("k0", _P0["k0"], 0.3, 1.8, 0.1, "Capital de hoy (veces el de partida)", grupo="arranque", unidad="veces",
                  definicion="capital con que se empieza, en unidades del estacionario de la calibración de partida"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el interés baja hoy, ¿por qué las empresas no compran de golpe todo el capital que les conviene?",
        contexto="Con el costo de uso solo, la inversión sería infinita un instante y cero después. Instalar cuesta, y cuesta más cuanto más "
                 "deprisa: por eso la inversión se reparte en el tiempo. Tobin propuso mirar un solo número, cuánto vale en la bolsa una unidad "
                 "de capital instalado frente a lo que cuesta comprarla.",
        autores="Brainard y Tobin (1968), la q; Hayashi (1982), cuándo se puede medir con la bolsa. La exposición es de Barro y Sala-i-Martin.",
        supuestos=["La empresa toma dada la tasa de interés, constante.", "Costo de ajuste proporcional a la inversión sobre el capital.",
                   "Producción Cobb-Douglas con rendimientos constantes; el trabajo se ajusta sin costo."],
        variables=[("k̂, q", "capital y su valor — endógenas"), ("î/k̂", "inversión bruta sobre capital — endógena"), ("r, A, b, δ", "interés, productividad, ajuste y depreciación")],
        ecuaciones=[
            Ecuacion(r"\mathrm{Coste\ real\ del\ capital} = (P_K/P)\,(r + \delta)", "costo de uso", "interés que se deja de ganar más lo que se gasta",
                     Fuente(1052, "683", 684, "el coste real del capital depende del precio relativo de"), "s. n.", relacion="literal"),
            Ecuacion(r"\phi(\hat{i}/\hat{k}) = (b/2)\,(\hat{i}/\hat{k})", "costo de ajuste", "instalar el doble cuesta, por unidad, el doble de más",
                     Fuente(150, "156", 175, "so that"), "(3.35)", relacion="literal"),
            Ecuacion(r"\hat{i}/\hat{k} = \psi(q) = (q - 1)/b", "función de inversión", "se invierte más cuanto más vale el capital instalado",
                     Fuente(150, "156", 175, "linear relation between"), "(3.36)", relacion="literal"),
            Ecuacion(r"\dot{\hat{k}} = [(q-1)/b - (x + n + \delta)]\,\hat{k}", "movimiento del capital", "crece si q pasa de q*",
                     Fuente(150, "156", 175, "can be expressed as a function"), "(3.37)", relacion="literal"),
            Ecuacion(r"\dot{q} = (r + \delta)\,q - [f'(\hat{k}) + (q-1)^2/2b]", "movimiento de q", "ganancia de capital que se exige al valorar a q lo que rinde el capital",
                     Fuente(150, "156", 175, "from equations (3.35) and (3.36) into equation (3.32)"), "(3.38)", relacion="literal"),
            Ecuacion(r"q^* = 1 + b\,(x + n + \delta)", "q estacionaria", "pasa de 1 porque reponer el capital también cuesta instalarlo",
                     Fuente(150, "156", 175, "The steady-state value of q exceeds 1"), "(3.39)", relacion="literal"),
            Ecuacion(r"f'(\hat{k}^*) = r + \delta + b\,(x+n+\delta)\,[r + \delta - \frac{1}{2}(x+n+\delta)]", "capital estacionario",
                     "el costo de uso, más lo que añade instalar", Fuente(150, "157", 176, "must satisfy the condition"), "(3.41)", relacion="literal")],
        derivacion=[r"J = e^{-\bar{r}t}\,\{F(K, \hat{L}) - wL - I\,[1 + \phi(I/K)] + q\,(I - \delta K)\}",
                    r"\frac{\partial J}{\partial I} = 0 \Rightarrow q = 1 + \phi + (\hat{i}/\hat{k})\,\phi' = 1 + b\,(\hat{i}/\hat{k})",
                    r"\dot{q} = (r+\delta)\,q - [f'(\hat{k}) + (\hat{i}/\hat{k})^2\,\phi'], \quad \phi' = b/2",
                    r"\dot{\hat{k}} = 0 \Rightarrow q = q^*, \quad \dot{q} = 0 \Rightarrow f'(\hat{k}) = (r+\delta)\,q - (q-1)^2/2b",
                    r"b \to 0 \Rightarrow f'(\hat{k}^*) = r + \delta",
                    r"c = r + \delta - (x+n+\delta): \quad \beta = \frac{1}{2}\left\{\left[c^2 + \frac{4\,(1-\alpha)\,f'(\hat{k}^*)}{b}\right]^{1/2} - c\right\}"],
        intuicion="q resume todo lo que se espera: si vale más que comprar e instalar, se invierte. Cuando cae el interés, el capital que ya existe vale más "
                  "de inmediato, la inversión sube, el capital crece, su rendimiento baja y q vuelve poco a poco a su sitio.",
        equilibrio="Un punto de silla: dado el capital de hoy, solo una q lleva al estado estacionario, la del brazo estable, que baja al crecer el capital.",
        limitaciones=["En los datos la inversión responde a q mucho menos de lo que dice el modelo.",
                      "Con costos de ajuste realistas, la convergencia sale más rápida que la observada: la obra lo discute.",
                      "Interés dado: en una economía cerrada también se mueve.", "Los parámetros son los de referencia de la obra (α = 0,75, capital en sentido amplio)."],
        evolucion="La inversión de m06 y m07 depende del interés sin decir por qué; aquí sale de una decisión. El método es el hamiltoniano de x22. "
                  "Si el crédito se encarece cuando cae el capital propio, la inversión cae con él: es el acelerador de m79.",
        fuentes=[Fuente(150, "158", 177, "The system described in ﬁgure 3.3 exhibits saddle-path stability", "el punto de silla"),
                 Fuente(150, "155", 174, "coincide, however, in", "q media y marginal"),
                 Fuente(1052, "688", 689, "Valor de mercado del c", "la q de Tobin")],
        graficos=[FuenteGrafica("reproduce", Fuente(150, "157", 176, "The phase diagram for the model with adjustment costs"), "Figure 3.3",
                                ejes="k̂ en el horizontal (aquí, en unidades del estacionario de partida) y q en el vertical",
                                como="los dos lugares de movimiento nulo, el brazo estable y el punto de partida con q de hoy mayor que q*")],
    ),
    escenarios=[
        Escenario("interes_baja", "con el capital ya en su sitio, el interés baja a 5 %", {"r": 0.05, "k0": 1.0},
                  "El capital vale más al instante: q salta por encima de q*, la inversión sube y el capital crece hasta un nivel mayor.",
                  cadena=["↓r", "↑ valor presente del rendimiento", "q salta", "↑ inversión", "↑k̂, ↓q poco a poco"],
                  fuente=Fuente(378, "422", 444, "A permanent decline in the")),
        Escenario("demanda_sube", "con el capital ya en su sitio, la productividad sube 10 %", {"A": 1.1, "k0": 1.0},
                  "Suben los beneficios del capital que hay: q salta y la inversión sube un tiempo; al crecer el capital vuelve a lo normal.",
                  cadena=["↑A", "↑ rendimiento del capital", "q salta al nuevo brazo", "↑ inversión por un tiempo", "↑k̂"],
                  fuente=Fuente(378, "419", 441, "the new saddle path for the given")),
        Escenario("sin_friccion", "ajustar cuesta la cuarta parte (b = 0,5)", {"b": 0.5},
                  "Con poco costo, la misma brecha de capital se cierra mucho más deprisa y q se aleja menos de 1.",
                  cadena=["↓b", "instalar deprisa cuesta poco", "↑ inversión con la misma q", "↑ velocidad de convergencia"],
                  fuente=Fuente(150, "158", 177, "to 0.16 when b = 1, 0.11 when b = 2, and 0.09")),
    ],
    verificaciones=[
        Verificacion("velocidades y q* publicadas por Barro y Sala-i-Martin", _v_barro),
        Verificacion("estado estacionario y costo de uso", _v_estado),
        Verificacion("q es el valor presente de lo que rinde el capital", _v_valor),
        Verificacion("el brazo estable baja y lleva a k*", _v_brazo),
        Verificacion("interés y productividad mueven q al instante", _v_interes),
    ],
)
