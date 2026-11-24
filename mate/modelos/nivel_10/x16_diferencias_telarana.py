"""simuladores/mate/modelos/nivel_10/x16_diferencias_telarana.py — ecuación en diferencias de primer orden y telaraña (sección X).

¿Por qué un precio agrícola sube un año y baja al siguiente sin que pase nada? Se siembra según el precio esperado y se vende
lo cosechado:
  q_t = b + β·p^e_t,   a − γ·p_t = q_t,   p^e_{t+1} = p^e_t + θ·(p_t − p^e_t)
  ⇒ p^e_{t+1} = A·p^e_t + B,   A = 1 − θ(1 + β/γ),   p* = (a − b)/(β + γ)
Solución x_t = p* + Aᵗ(x₀ − p*): converge si |A| < 1 y alterna si A < 0. Con θ = 1 (se espera el precio de ayer) A = −β/γ: es la
telaraña, estable solo si la oferta responde menos que la demanda. En la figura el precio y la cantidad se recortan en cero.
Reúne: solución, estado estacionario, estabilidad, alternancia, expectativas adaptativas.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _coef(p):
    return 1 - p["theta"] * (1 + p["beta"] / p["gamma"])


def _estacionario(p):
    return (p["a"] - p["b"]) / (p["beta"] + p["gamma"])


def _senda(p, T, recorte=True):
    """(p^e_t, q_t, p_t) de T + 1 cosechas. Con recorte, ni el precio ni la cantidad pasan de [0, a/γ] y [0, a]."""
    pe, filas = p["p0"], []
    for _ in range(T + 1):
        q = p["b"] + p["beta"] * pe
        if recorte:
            q = min(max(q, 0.0), p["a"])
        pr = (p["a"] - q) / p["gamma"]
        filas.append((pe, q, pr))
        pe = pe + p["theta"] * (pr - pe)
    return np.array(filas)


def _clase(A):
    if abs(abs(A) - 1) < 1e-9:
        return "oscila sin acercarse ni alejarse" if A < 0 else "se queda donde está"
    return ("alterna y " if A < 0 else "sin alternar, ") + ("converge" if abs(A) < 1 else "se aleja")


def _resultados(p):
    A, ps, T = _coef(p), _estacionario(p), int(round(p["T"]))
    s = _senda(p, T)
    return {"precio estacionario p*": ps, "cantidad estacionaria q*": p["b"] + p["beta"] * ps, "coeficiente A": A,
            "primer precio p₀": s[0, 2], "precio tras T cosechas": s[-1, 2], "desvío final |p_T − p*|": abs(s[-1, 2] - ps),
            "desvío que queda por cosecha (%)": 100 * abs(A), "θ máximo estable": 2 / (1 + p["beta"] / p["gamma"])}


def _curvas(p):
    A, ps, T = _coef(p), _estacionario(p), int(round(p["T"]))
    s = _senda(p, T)
    z = np.linspace(0, p["a"], 100)
    of = (z - p["b"]) / p["beta"]
    ok = (of >= 0) & (of <= 1.05 * p["a"] / p["gamma"])
    tx, ty = [s[0, 1]], [s[0, 2]]
    for k in range(1, T + 1):                                    # horizontal hasta lo que se espera, vertical hasta la demanda
        tx += [s[k, 1], s[k, 1]]
        ty += [s[k, 0], s[k, 2]]
    datos = {"lineas": {"demanda": (z, (p["a"] - z) / p["gamma"], config.AZUL2), "telaraña": (np.array(tx), np.array(ty), config.DORADO),
                        "oferta (según el precio esperado)": (z[ok] if ok.sum() > 1 else z[:1], of[ok] if ok.sum() > 1 else of[:1], config.ROJO)},
             "equilibrio": (p["b"] + p["beta"] * ps, ps), "puntos": [(s[0, 1], s[0, 2], "$t = 0$")],
             "anotacion": f"$A = {A:.2f}$: {_clase(A)}\n$p^* = {ps:.2f}$,  $p_T = {s[-1, 2]:.2f}$"}
    return datos


def _ecuaciones_calibradas(p):
    A, ps = _coef(p), _estacionario(p)
    return [f"$q_t = {p['b']:.0f} + {p['beta']:.2f}\\,p^e_t, \\quad p_t = ({p['a']:.0f} - q_t) / {p['gamma']:.2f}$",
            f"$p^e_{{t+1}} = p^e_t + {p['theta']:.2f}\\,(p_t - p^e_t)$",
            f"$A = 1 - {p['theta']:.2f}\\,(1 + {p['beta']:.2f}/{p['gamma']:.2f}) = {A:.3f}$",
            f"$p^e_t = {ps:.2f} + ({A:.3f})^t\\,({p['p0']:.1f} - {ps:.2f})$"]


_P0 = {"a": 100.0, "gamma": 2.0, "b": 10.0, "beta": 1.5, "p0": 15.0, "theta": 1.0, "T": 12.0}


def _v_solucion():
    """La simulación sin recorte coincide con p* + Aᵗ(x₀ − p*) en 200 calibraciones estables e inestables."""
    rng, peor = np.random.default_rng(18), 0.0
    for _ in range(200):
        p = {"a": rng.uniform(80, 150), "gamma": rng.uniform(.5, 3), "b": rng.uniform(0, 30), "beta": rng.uniform(.3, 3),
             "p0": rng.uniform(5, 60), "theta": rng.uniform(.1, 1)}
        s = _senda(p, 15, recorte=False)[:, 0]
        f = _estacionario(p) + _coef(p) ** np.arange(16.0) * (p["p0"] - _estacionario(p))
        peor = max(peor, float(np.max(np.abs(s - f) / (1 + np.abs(f)))))
    return peor < 1e-9, f"diferencia relativa máxima {peor:.1e}"


def _v_libros():
    """Sydsæter, ejemplo 11.8.4: x_{t+1} = x_t/3 − 8 → −12 + (x₀ + 12)/3ᵗ; Pemberton y Rau, §23.4: y = 4 − 2(1/2)ᵗ."""
    x, y = 6.0, 2.0
    for _ in range(7):
        x, y = x / 3 - 8, y / 2 + 2
    return abs(x - (-12 + 18 / 3 ** 7)) < 1e-12 and abs(y - (4 - 2 / 2 ** 7)) < 1e-12, f"x₇ = {x:.6f}, y₇ = {y:.6f}"


def _v_estabilidad():
    """Con θ = 1 la telaraña converge si y solo si β < γ; el umbral general es θ < 2/(1 + β/γ)."""
    malos = 0
    for beta in (0.5, 1.9, 2.1, 3.0):
        for th in (0.2, 0.6, 1.0):
            p = dict(_P0, beta=beta, theta=th)
            d = np.abs(_senda(p, 400, recorte=False)[:, 0] - _estacionario(p)) if abs(_coef(p)) < 1.6 else np.array([1, 9e9])
            malos += (d[-1] < d[0]) != (th < 2 / (1 + beta / p["gamma"]))
    return malos == 0, f"{malos} discrepancias en 12 casos; con θ = 1 el umbral es β = γ"


def _v_chiang():
    """Chiang y Wainwright: coeficiente 1 − η − ηδ/β; con η = 1/2 la razón de pendientes estable se ensancha de 1 a 3."""
    ok = abs(_coef(dict(_P0, gamma=1.0, beta=2.999, theta=0.5))) < 1 < abs(_coef(dict(_P0, gamma=1.0, beta=3.001, theta=0.5)))
    ok &= abs(_coef(dict(_P0, gamma=1.0, beta=0.999))) < 1 < abs(_coef(dict(_P0, gamma=1.0, beta=1.001)))
    return ok, "con η = 1/2 el límite es δ/β = 3; con η = 1 es δ/β = 1"


def _v_enders():
    """Enders (1.39): p_t = (−β/γ)p_{t−1} + (a − b)/γ, iterada, da la misma senda de precios."""
    s = _senda(_P0, 10, recorte=False)[:, 2]
    v = [s[0]]
    for _ in range(10):
        v.append(-_P0["beta"] / _P0["gamma"] * v[-1] + (_P0["a"] - _P0["b"]) / _P0["gamma"])
    return np.allclose(v, s), f"diez cosechas: diferencia máxima {float(np.max(np.abs(np.array(v) - s))):.1e}"


def _v_figura():
    """Figura 1.3 de Enders: los vértices impares están en la oferta y los pares en la demanda (con θ = 1)."""
    (q, v, _a), (tx, ty, _b), (qo, po, _c) = _curvas(_P0)["lineas"].values()
    e = max(float(np.max(np.abs(q + 2 * v - 100))), float(np.max(np.abs(qo - 10 - 1.5 * po))))
    of, de = float(np.max(np.abs(tx[1::2] - 10 - 1.5 * ty[1::2]))), float(np.max(np.abs(tx[0::2] + 2 * ty[0::2] - 100)))
    return max(e, of, de) < 1e-9, f"rectas {e:.0e}; vértices en la oferta {of:.0e} y en la demanda {de:.0e}"


MODELO = Modelo(
    id="x16", nivel=10, nombre="Ecuación en diferencias y telaraña: precios que se persiguen a sí mismos",
    xlabel="Cosecha ($q$)", ylabel="Precio ($p$)",
    parametros=[
        Parametro("theta", _P0["theta"], 0.1, 1, 0.05, "Corrección de la expectativa θ", grupo="expectativas", unidad="",
                  definicion="1: se espera el precio de la última cosecha; menor: se corrige solo una parte del error"),
        Parametro("p0", _P0["p0"], 5, 60, 1, "Precio esperado inicial", grupo="expectativas", unidad="S/",
                  definicion="precio que se esperaba al sembrar la primera vez"),
        Parametro("beta", _P0["beta"], 0.3, 3, 0.1, "Pendiente de la oferta β", grupo="mercado", unidad="t por S/",
                  definicion="cuánto más se siembra por cada sol de precio esperado"),
        Parametro("gamma", _P0["gamma"], 0.5, 3, 0.1, "Pendiente de la demanda γ", grupo="mercado", unidad="t por S/",
                  definicion="cuánto menos se compra por cada sol de precio"),
        Parametro("a", _P0["a"], 80, 150, 5, "Demanda autónoma a", grupo="mercado", unidad="t",
                  definicion="lo que se compraría gratis"),
        Parametro("b", _P0["b"], 0, 30, 2, "Oferta autónoma b", grupo="mercado", unidad="t", definicion="lo que se siembra a precio cero"),
        Parametro("T", _P0["T"], 3, 30, 1, "Cosechas T", grupo="tiempo", unidad="campañas", definicion="cuántas campañas se siguen"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los agricultores siembran según el precio del año pasado, ¿se acerca el mercado al equilibrio o se aleja?",
        contexto="La telaraña nació para explicar la inestabilidad de los precios agrícolas (el «ciclo del cerdo» es su ejemplo de "
                 "manual). Muestra que la estática comparativa no basta: el mismo equilibrio puede ser alcanzable o no.",
        autores="Nerlove (1958), las expectativas adaptativas; la telaraña, en las versiones de Enders y de Pemberton y Rau.",
        supuestos=["Se decide la cosecha una campaña antes de venderla.", "La cosecha se vende entera al precio que la agota.",
                   "Oferta y demanda lineales y sin choques."],
        variables=[("p_t, q_t, p^e_t", "precio, cosecha y precio esperado — endógenas"), ("a, γ, b, β", "mercado — exógenas"),
                   ("θ", "cómo se forman las expectativas — exógena")],
        ecuaciones=[Ecuacion(r"d_t = a - \gamma p_t", "demanda", "lo que se compra al precio de la campaña",
                             Fuente(9609, "18", 30, "consumers buy as much wheat as is desired"), "(1.35)", relacion="literal"),
                    Ecuacion(r"s_t = b + \beta p_t^* + \varepsilon_t", "siembra", "lo cosechado depende del precio que se esperaba",
                             Fuente(9609, "18", 30, "they base their supply decision on the expected price"), "(1.36)", relacion="literal",
                             notacion="p* → p^e (p* es aquí el de equilibrio); sin choques: ε = 0; s → q"),
                    Ecuacion(r"P_t^* = P_{t-1}^* + \eta\,(P_{t-1} - P_{t-1}^*)", "expectativas adaptativas",
                             "se corrige una parte del último error",
                             Fuente(632, "558", 579, "un coeficiente de ajuste de expectativa"), "s. n.", relacion="literal",
                             notacion="P* → p^e; η → θ"),
                    Ecuacion(r"P_{t+1} - \left(1 - \eta - \frac{\eta \delta}{\beta}\right) P_t = \frac{\eta\,(\alpha + \gamma)}{\beta}", "con expectativas adaptativas",
                             "se corrige una parte η del error de predicción; con η = 1 es la telaraña",
                             Fuente(634, "119", 121, "the model reduces to the cobweb model"), "s. n.", relacion="literal",
                             notacion="η → θ; δ → β; β → γ; α → a; γ → −b"),
                    Ecuacion(r"x_{t+1} = a x_t + b \Leftrightarrow x_t = a^t \left(x_0 - \frac{b}{1-a}\right) + \frac{b}{1-a}", "solución",
                             "el desvío respecto del estado estacionario se multiplica por el mismo factor cada período",
                             Fuente(9818, "427", 446, "By the summation"), "(11.8.4)", relacion="literal",
                             notacion="a → A; x → p^e")],
        derivacion=[r"p_t = \frac{a - b}{\gamma} - \frac{\beta}{\gamma}\,p^e_t",
                    r"p^e_{t+1} = p^e_t + \theta\,(p_t - p^e_t) = \left[1 - \theta\left(1 + \frac{\beta}{\gamma}\right)\right] p^e_t + \theta\,\frac{a - b}{\gamma}",
                    r"p^* = \frac{a - b}{\beta + \gamma}, \quad A = 1 - \theta\left(1 + \frac{\beta}{\gamma}\right)",
                    r"|A| < 1 \Leftrightarrow \theta < \frac{2}{1 + \beta/\gamma}; \quad \theta = 1: \; \beta < \gamma"],
        intuicion="Una cosecha corta encarece; el precio alto anima a sembrar de más; la cosecha grande hunde el precio. Si la oferta "
                  "responde menos que la demanda, cada vuelta es menor. Si responde más, cada error es mayor que el anterior. "
                  "Corregir solo una parte del error (θ < 1) amortigua.",
        equilibrio="El cruce de oferta y demanda. Es estable si |A| < 1.",
        limitaciones=["Calibración ilustrativa.", "Los agricultores de la telaraña se equivocan siempre igual y no aprenden.",
                      "Cuando se aleja, la recta daría precios negativos: se recorta en cero y queda un ciclo, que ya no es lineal."],
        evolucion="Con dos retardos aparecen las oscilaciones de verdad (x17). El saldo de un préstamo (x13) es la misma ecuación con "
                  "A = 1 + i. En tiempo continuo, x18: allí una ecuación de primer orden no puede alternar.",
        graficos=[FuenteGrafica("reproduce", Fuente(9609, "19", 31, "The Cobweb Model"), "F I G U R E 1.3",
                                ejes="cantidad y precio, como en la obra",
                                como="la oferta, la demanda y el recorrido 1-2-3-4: del precio a la siembra y de la cosecha al precio"),
                  FuenteGrafica("reproduce", Fuente(9821, "525", 545, "The cobweb model"), "Figure 23.3",
                                ejes="q y p", como="los casos amortiguado y explosivo, aquí con rectas en vez de elasticidades constantes")],
        fuentes=[Fuente(9821, "523", 543, "well-known economic model leading to alternating behaviour is the cobweb model",
                        "la telaraña como ejemplo de alternancia"),
                 Fuente(9818, "427", 446, "the solution converges to the equilibrium state as t", "solución y estabilidad (11.8.4)"),
                 Fuente(9609, "19", 31, "is a stochastic first-order linear difference equation with constant", "ecuación (1.39) de la telaraña"),
                 Fuente(634, "120", 122, "If 0 < η < 1, however, the range will become wider", "expectativas adaptativas y estabilidad")],
    ),
    escenarios=[
        Escenario("oferta_sensible", "la oferta responde más que la demanda (β = 2,4)", {"beta": 2.4},
                  "|A| > 1: cada cosecha se pasa más que la anterior y el precio se aleja hasta tocar el límite.",
                  cadena=["↑β", "|A| > 1", "cada error es mayor", "la telaraña se abre"],
                  fuente=Fuente(9609, "21", 33, "the oscillations will be explosive")),
        Escenario("adaptativas", "se corrige la mitad del error (θ = 0,5)", {"theta": 0.5},
                  "A pasa de −0,75 a 0,125: ya no hay alternancia y en dos o tres cosechas se llega.",
                  cadena=["↓θ", "A deja de ser negativo", "se corrige sin pasarse", "convergencia rápida"],
                  fuente=Fuente(634, "120", 122, "however, the range will become wider")),
        Escenario("equilibrio", "se empieza en el precio de equilibrio (β = 2,5 y p^e = 20)", {"beta": 2.5, "p0": 20.0},
                  "Aunque la telaraña es inestable, quien empieza justo en el equilibrio se queda en él: nada lo aparta.",
                  cadena=["p^e₀ = p*", "q₀ = q*", "el precio es el esperado", "no hay error que corregir"],
                  fuente=Fuente(9609, "21", 33, "we begin the process at point E, the system remains in long-run equilibrium")),
        Escenario("neutra", "oferta y demanda igual de sensibles (β = γ = 2)", {"beta": 2.0},
                  "A = −1: el precio salta para siempre entre los dos mismos valores.",
                  cadena=["β = γ", "A = −1", "ni converge ni se aleja", "ciclo de dos campañas"],
                  fuente=Fuente(632, "558", 579, "el precio oscilará uniformemente sin amortiguamiento ni explosión")),
    ],
    verificaciones=[
        Verificacion("simulación = solución cerrada", _v_solucion),
        Verificacion("Sydsæter 11.8.4 y Pemberton y Rau §23.4", _v_libros),
        Verificacion("condición de estabilidad", _v_estabilidad),
        Verificacion("Chiang y Wainwright: expectativas adaptativas", _v_chiang),
        Verificacion("Enders (1.39)", _v_enders),
        Verificacion("la figura: demanda, oferta y vértices de la telaraña", _v_figura),
    ],
)
