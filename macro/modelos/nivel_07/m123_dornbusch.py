"""simuladores/macro/modelos/nivel_07/m123_dornbusch.py — Dornbusch: la sobrerreacción del tipo de cambio (nivel 7).

El modelo básico de Mendoza (cap. 9), con previsión perfecta y precios lentos. Todo en logaritmos (por ciento), salvo las tasas:
  i = i* + ė                                     (9.3)    paridad de intereses
  m − p = ψ·ȳ − α·i                              (9.4)    mercado de dinero
  ṗ = q·[β₀ + β₁(e + p* − p) − (1 − β₂)ȳ − β₃·i]  (9.7)    curva de Phillips
Senda estable: e = (1/αλ₂)(p − p̃) + ẽ, con λ₂ < 0 (9.21) y (9.23). Se parte del equilibrio estacionario (p = e = 0) y cambian para
siempre, sin aviso, el dinero, la tasa externa o el gasto.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _lambda2(p):
    """La raíz negativa del sistema, (9.23)."""
    b = p["q"] * (p["b1"] + p["b3"] / p["alfa"])
    return -(b + np.sqrt(b * b + 4 * p["q"] * p["b1"] / p["alfa"])) / 2


def _largo_plazo(p):
    """(dp̃, dẽ) de (9.17) y (9.18), sin cambios en el producto ni en los precios externos."""
    return p["dm"] + p["alfa"] * p["di"], p["dm"] - p["db0"] / p["b1"] + (p["alfa"] * p["b1"] + p["b3"]) / p["b1"] * p["di"]


def _salto(p):
    """de(0), (9.24)."""
    P, E = _largo_plazo(p)
    return E - P / (p["alfa"] * _lambda2(p))


def _sendas(p, t):
    """(p, e, i − i* inicial) en los tiempos t, (9.28), (9.29) y (9.31)."""
    P, _E = _largo_plazo(p)
    z = np.exp(_lambda2(p) * np.asarray(t, float))
    return P * (1 - z), _E - P * z / (p["alfa"] * _lambda2(p)), p["di"] - P * z / p["alfa"]


def _resultados(p):
    P, E = _largo_plazo(p)
    e0, l2 = _salto(p), _lambda2(p)
    return {"tipo de cambio, salto inicial (%)": float(e0), "tipo de cambio a la larga (%)": float(E), "sobrerreacción: salto menos largo plazo (%)": float(e0 - E),
            "precios a la larga (%)": float(P), "tasa de interés al instante (puntos)": float(p["di"] - P / p["alfa"]),
            "tipo de cambio real a la larga (%)": float(E - P), "raíz estable λ₂": float(l2),
            "años para cerrar la mitad": float(np.log(2) / -l2)}


def _curvas(p):
    P, E = _largo_plazo(p)
    e0, l2 = _salto(p), _lambda2(p)
    a = max(1.0, 0.6 * abs(P), 0.35 * abs(e0), 0.35 * abs(E))
    x = np.array([min(0.0, P) - a, max(0.0, P) + a])
    ymin, ymax = min(0.0, E, e0) - a, max(0.0, E, e0) + a
    s, g = 1 / (p["alfa"] * l2), 1 + p["b3"] / (p["alfa"] * p["b1"])

    def par(f0, f1, x0=x, x1=x):
        """Dos rectas en una sola línea: la de antes y la de después."""
        return np.concatenate([x0, [np.nan], x1]), np.concatenate([f0, [np.nan], f1])

    def recorte(x_, y_):
        z = np.linspace(x_[0], x_[1], 200)
        v = np.interp(z, x_, y_)
        return z, np.where((v < ymin) | (v > ymax), np.nan, v)
    i0, i1 = recorte(x, g * x), recorte(x, E + g * (x - P))
    s0, s1 = recorte(x, s * x), recorte(x, E + s * (x - P))
    camino = _sendas(p, np.linspace(0, 12 / -l2, 80))
    return {"lineas": {"LM, antes y después": (np.array([0, 0, np.nan, P, P]), np.array([ymin, ymax, np.nan, ymin, ymax]), config.VERDE),
                       "IS, antes y después": (*par(i0[1], i1[1], i0[0], i1[0]), config.AZUL2),
                       "senda estable, antes y después": (*par(s0[1], s1[1], s0[0], s1[0]), config.GRIS),
                       "camino A-B-C": (np.concatenate([[0.0], camino[0]]), np.concatenate([[0.0], camino[1]]), config.ROJO)},
            "puntos": [(0.0, 0.0, "A")] + ([(0.0, float(e0), "B")] if abs(e0) > 0.2 else [])
            + ([(float(P), float(E), "C")] if abs(E - e0) + abs(P) > 0.2 else []),
            "anotacion": (f"salto {e0:.1f} %, a la larga {E:.1f} %\nprecios a la larga {P:.1f} %\n"
                          f"interés al instante {p['di'] - P / p['alfa']:+.2f} puntos")}


def _ecuaciones_calibradas(p):
    P, E = _largo_plazo(p)
    l2 = _lambda2(p)
    return [f"$d\\tilde{{p}} = {p['dm']:.1f} + {p['alfa']:.1f} \\cdot {p['di']:.2f} = {P:.2f}$",
            f"$d\\tilde{{e}} = {p['dm']:.1f} - {p['db0']:.1f}/{p['b1']:.2f} + {(p['alfa'] * p['b1'] + p['b3']) / p['b1']:.2f} \\cdot {p['di']:.2f} = {E:.2f}$",
            f"$\\lambda_2 = {l2:.4f}, \\quad 1/(\\alpha\\lambda_2) = {1 / (p['alfa'] * l2):.3f}$",
            f"$de(0) = {E:.2f} {-1 / (p['alfa'] * l2):+.3f} \\cdot {P:.2f} = {_salto(p):.2f}$"]


_P0 = {"dm": 10.0, "di": 0.0, "db0": 0.0, "alfa": 4.0, "q": 0.5, "b1": 0.4, "b3": 0.2}


def _sistema(p, pr, e):
    """(ṗ, ė) de (9.8) y (9.9) en desvíos, con i despejada de (9.4)."""
    i = (pr - p["dm"]) / p["alfa"]
    return p["q"] * (p["db0"] + p["b1"] * (e - pr) - p["b3"] * i), i - p["di"]


def _v_sistema():
    """Las sendas (9.28) y (9.29) cumplen las ecuaciones (9.8) y (9.9): se derivan en el tiempo y se comparan, en cuatro choques."""
    peor = 0.0
    for c in ({}, {"dm": 0.0, "di": 1.0}, {"dm": 0.0, "db0": 2.0}, {"dm": 5.0, "di": -0.5, "db0": 1.0, "alfa": 2.0}):
        p, h = dict(_P0, **c), 1e-5
        for t in (0.1, 1.0, 4.0):
            a, b = _sendas(p, t + h), _sendas(p, t - h)
            dp, de = _sistema(p, *_sendas(p, t)[:2])
            peor = max(peor, abs((a[0] - b[0]) / (2 * h) - dp), abs((a[1] - b[1]) / (2 * h) - de))
    return peor < 1e-7, f"residuo máximo {peor:.0e}"


def _v_silla():
    """Los valores propios del sistema tienen signos opuestos, λ₂ es el negativo (9.23) y la pendiente de la senda es 1/(αλ₂) (9.22)."""
    peor, silla = 0.0, True
    for c in ({}, {"alfa": 1.5, "q": 1.5}, {"b1": 0.9, "b3": 0.0}):
        p = dict(_P0, **c)
        J = np.array([[-p["q"] * (p["b1"] + p["b3"] / p["alfa"]), p["q"] * p["b1"]], [1 / p["alfa"], 0.0]])
        w, v = np.linalg.eig(J)
        k = int(np.argmin(w))
        silla = silla and w.min() < 0 < w.max()
        peor = max(peor, abs(w[k] - _lambda2(p)), abs(v[1, k] / v[0, k] - 1 / (p["alfa"] * _lambda2(p))))
    return silla and peor < 1e-12, f"diferencia máxima {peor:.0e}"


def _v_unico():
    """Solo el salto (9.24) lleva al nuevo equilibrio: integrando (9.8) y (9.9) desde ahí se llega; con 2 % más o menos, se aleja."""
    d = []
    for m in (1.0, 1.02, 0.98):
        pr, e, h = 0.0, m * _salto(_P0), 0.005
        for _ in range(6000):
            a = _sistema(_P0, pr, e)
            b = _sistema(_P0, pr + h / 2 * a[0], e + h / 2 * a[1])
            pr, e = pr + h * b[0], e + h * b[1]
        d.append(float(np.hypot(pr - 10, e - 10)))
    return d[0] < 0.2 and min(d[1:]) > 10, f"distancia al equilibrio a los 30 años: {d[0]:.3f}; con ±2 %: {d[1]:.0f} y {d[2]:.0f}"


def _v_neutral():
    """Dinero: a la larga precios y tipo de cambio suben uno a uno (9.17 y 9.18) y el tipo de cambio real y el interés no cambian; el salto es mayor que 1 a 1."""
    ok, f = True, []
    for c in ({}, {"alfa": 1.0}, {"q": 2.0}, {"b1": 1.0, "b3": 0.6}):
        R = _resultados(dict(_P0, **c))
        ok &= abs(R["tipo de cambio a la larga (%)"] - 10) < 1e-12 and abs(R["precios a la larga (%)"] - 10) < 1e-12 and abs(R["tipo de cambio real a la larga (%)"]) < 1e-12
        ok &= R["sobrerreacción: salto menos largo plazo (%)"] > 0 and abs(R["tasa de interés al instante (puntos)"] + 10 / dict(_P0, **c)["alfa"]) < 1e-12
        f.append(R["tipo de cambio, salto inicial (%)"] / 10)
    return bool(ok), "salto por cada 1 % de dinero: " + ", ".join(f"{x:.2f}" for x in f)


def _v_paridad():
    """En todo el camino se cumple la paridad i = i* + ė, y la apreciación acumulada deshace la sobrerreacción."""
    t = np.linspace(0, 60, 60001)
    _pr, e, i = _sendas(_P0, t)
    ac = float(np.sum((i[1:] + i[:-1]) / 2 * np.diff(t)))
    return abs(ac - (e[-1] - e[0])) < 1e-6, f"suma de i − i* = {ac:.4f}; variación de e = {e[-1] - e[0]:.4f}"


MODELO = Modelo(
    id="m123", nivel=7, nombre="Dornbusch: la sobrerreacción del tipo de cambio",
    xlabel="Nivel de precios, desvío en % ($p$)", ylabel="Tipo de cambio, desvío en % ($e$)",
    parametros=[
        Parametro("dm", _P0["dm"], 0, 20, 1, "Aumento del dinero", grupo="choque", unidad="%",
                  definicion="cuánto sube para siempre, sin aviso, la oferta nominal de dinero"),
        Parametro("di", _P0["di"], -1, 1, 0.1, "Cambio de la tasa externa", grupo="choque", unidad="puntos",
                  definicion="cuánto cambia para siempre la tasa de interés internacional"),
        Parametro("db0", _P0["db0"], -4, 4, 0.5, "Cambio del gasto autónomo", grupo="choque", unidad="%",
                  definicion="cuánto cambia para siempre el gasto que no depende del ingreso ni del interés"),
        Parametro("q", _P0["q"], 0.1, 2, 0.1, "Velocidad de los precios q", grupo="economía", unidad="por año",
                  definicion="cuánto suben los precios por cada punto de exceso de demanda"),
        Parametro("alfa", _P0["alfa"], 1, 8, 0.5, "Respuesta de la demanda de dinero α", grupo="economía", unidad="% por punto",
                  definicion="cuánto baja la demanda de dinero si la tasa de interés sube un punto"),
        Parametro("b1", _P0["b1"], 0.1, 1, 0.05, "Efecto del tipo de cambio real β₁", grupo="economía", unidad="",
                  definicion="cuánto sube la demanda de bienes por cada 1 % de depreciación real"),
        Parametro("b3", _P0["b3"], 0, 1, 0.05, "Efecto del interés β₃", grupo="economía", unidad="% por punto",
                  definicion="cuánto baja la demanda de bienes si la tasa de interés sube un punto"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    notas="Calibración ilustrativa; el choque es permanente y no anunciado.",
    ficha=Ficha(
        pregunta="Si el dinero sube 10 % y a la larga el tipo de cambio también sube 10 %, ¿por qué el primer día puede subir más?",
        contexto="Al flotar las monedas en los setenta, los tipos de cambio se movían mucho más que los precios. Dornbusch (1976) mostró que no hace falta "
                 "irracionalidad: basta que los mercados financieros se ajusten al instante y los precios de los bienes, despacio.",
        autores="Dornbusch (1976); la versión con previsión perfecta es de Mendoza Bellido.",
        supuestos=["Activos internos y externos son sustitutos perfectos: rige la paridad descubierta.", "Previsión perfecta tras el choque.",
                   "El producto está en pleno empleo; los precios se mueven con el exceso de demanda.", "Tipo de cambio flexible; e sube cuando la moneda nacional se deprecia."],
        variables=[("e, p, i", "tipo de cambio, precios y tasa de interés — endógenas"), ("m, i*, β₀", "dinero, tasa externa y gasto — exógenas"),
                   ("α, β₁, β₃, q", "respuestas del dinero, de la demanda y de los precios")],
        ecuaciones=[
            Ecuacion(r"i = i^* + \dot{e}", "paridad de intereses", "si el interés interno es menor, se espera que la moneda se aprecie",
                     Fuente(9912, "340", 340, "la ecuación de paridad no cubierta de intereses, con expectativas"), "(9.3)", relacion="literal"),
            Ecuacion(r"m - p = \psi\,\bar{y} - \alpha\,i", "mercado de dinero", "con precios quietos, más dinero baja el interés al instante",
                     Fuente(9912, "340", 340, "El equilibrio en el mercado monetario se produce cuando la oferta real de dinero"), "(9.4)", relacion="literal"),
            Ecuacion(r"\dot{p} = q\,[\beta_0 + \beta_1(e + p^* - p) - (1 - \beta_2)\,\bar{y} - \beta_3\,i]", "curva de Phillips", "los precios suben si la demanda pasa del producto",
                     Fuente(9912, "341", 341, "tenemos la curva de Phillips, que incor"), "(9.7)", relacion="literal"),
            Ecuacion(r"\dot{e} = \frac{1}{\alpha}\,(p - m + \psi\,\bar{y}) - i^*", "dinámica del tipo de cambio", "paridad y dinero en una sola ecuación",
                     Fuente(9912, "341", 341, "La ecuación diferencial que describe la dinámica del tipo de cambio se determina"), "(9.8)", relacion="literal"),
            Ecuacion(r"e = \frac{1}{\alpha\lambda_2}\,p - \frac{1}{\alpha\lambda_2}\,\tilde{p} + \tilde{e}", "senda estable", "baja: con precios por debajo de su meta, el tipo de cambio está por encima",
                     Fuente(9912, "347", 347, "La ecuación que describe esta senda"), "(9.21)", relacion="literal"),
            Ecuacion(r"de(0) = -\frac{1}{\alpha\lambda_2}\,d\tilde{p} + d\tilde{e}, \quad \lambda_2 < 0", "salto inicial", "lo de largo plazo más una proporción de lo que subirán los precios",
                     Fuente(9912, "348", 348, "la variación del tipo de cambio en el corto plazo es igual a la variación"), "(9.24)", relacion="literal"),
            Ecuacion(r"d\tilde{p} = dm + \alpha\,di^*, \quad d\tilde{e} = dm - \frac{d\beta_0}{\beta_1} + \frac{\alpha\beta_1 + \beta_3}{\beta_1}\,di^*", "largo plazo", "el dinero es neutral a la larga",
                     Fuente(9912, "345", 345, "Estos efectos se obtie"), "(9.17)", relacion="algebra",
                     pasos="(9.17) y (9.18) con el producto y los precios externos constantes: dȳ = dp* = 0")],
        derivacion=[r"\dot{e} = \dot{p} = 0 \Rightarrow \tilde{p} = m - \psi\,\bar{y} + \alpha\,i^*",
                    r"\lambda^2 + q\left(\beta_1 + \frac{\beta_3}{\alpha}\right)\lambda - \frac{q\,\beta_1}{\alpha} = 0",
                    r"\lambda_2 = -\frac{1}{2}\left[q\left(\beta_1 + \frac{\beta_3}{\alpha}\right) + \sqrt{q^2\left(\beta_1 + \frac{\beta_3}{\alpha}\right)^2 + \frac{4 q \beta_1}{\alpha}}\right]",
                    r"p(t) = (\tilde{p}_0 - \tilde{p}_1)\,e^{\lambda_2 t} + \tilde{p}_1, \quad e(t) = \frac{1}{\alpha\lambda_2}\,(\tilde{p}_0 - \tilde{p}_1)\,e^{\lambda_2 t} + \tilde{e}_1",
                    r"de(0) = \left(1 - \frac{1}{\alpha\lambda_2}\right) dm > dm"],
        intuicion="Más dinero con precios quietos baja el interés. Nadie acepta un interés menor si no espera ganar por otro lado: la moneda tiene que "
                  "estar apreciándose. Pero a la larga valdrá menos; la única manera es que hoy caiga más de lo que caerá a la larga y desde ahí se recupere.",
        equilibrio="Un punto de silla: los precios no saltan, el tipo de cambio sí, justo a la senda estable (B); desde ahí, precios al alza y moneda que se aprecia hasta C.",
        limitaciones=["En los datos la paridad descubierta falla a menudo.", "El producto no se mueve: en otra versión del mismo modelo, sí.",
                      "Si la política se anuncia con tiempo, la sobrerreacción puede no darse.", "Calibración ilustrativa; desvíos en por ciento desde el equilibrio inicial."],
        evolucion="Une la paridad de m48 con la del poder adquisitivo de m47, que aquí rige solo a la larga, y da precios lentos a m49. El punto de silla es el de x19 y x22.",
        fuentes=[Fuente(9912, "354", 354, "En el nuevo equilibrio estacionario, los precios", "el efecto de la expansión monetaria"),
                 Fuente(182, "558", 579, "Este es el famoso overshooting o sobrerreacción del tipo de cambio", "la sobrerreacción"),
                 Fuente(255, "20", 33, "This phenomenon is known as overshooting", "la senda del tipo de cambio en el tiempo")],
        graficos=[FuenteGrafica("reproduce", Fuente(9912, "354", 354, "Efectos de una expansión monetaria permanente no anticipada"), "Figura 9.3",
                                ejes="precios en el horizontal y tipo de cambio en el vertical (aquí, desvíos en por ciento del equilibrio inicial)",
                                como="LM, IS y senda estable de antes y de después, y el camino de A a B y de B a C (no se dibuja la recta punteada del origen)")],
    ),
    escenarios=[
        Escenario("tasa_externa", "en vez de dinero, sube un punto la tasa externa", {"dm": 0.0, "di": 1.0},
                  "La moneda se deprecia de golpe más de lo que lo hará a la larga, y los precios suben después; el interés interno termina un punto más alto.",
                  cadena=["↑i*", "el activo externo rinde más", "salta e", "↑ demanda de bienes", "↑p, ↓e hasta el nuevo equilibrio"],
                  fuente=Fuente(9912, "357", 357, "En el punto A de la figura 9.5")),
        Escenario("fiscal", "en vez de dinero, sube el gasto autónomo 2 %", {"dm": 0.0, "db0": 2.0},
                  "La moneda se aprecia de una vez a su nuevo valor; como los precios de largo plazo no cambian, no hay sobrerreacción ni ajuste.",
                  cadena=["↑β₀", "exceso de demanda", "↓ẽ para desplazar el gasto", "p̃ igual", "salto directo"],
                  fuente=Fuente(9912, "361", 361, "En el punto A de la figura 9.7")),
        Escenario("precios_rapidos", "los precios se ajustan cuatro veces más deprisa (q = 2)", {"q": 2.0},
                  "El interés tarda menos en volver, así que hace falta una apreciación esperada más corta: la sobrerreacción es menor: "
                  "en (9.24) lo que se suma al largo plazo es el alza de los precios dividida entre α|λ₂|, y |λ₂| es mayor.",
                  cadena=["↑q", "|λ₂| mayor", "ajuste más corto", "↓ sobrerreacción", "el largo plazo es el mismo"],
                  fuente=Fuente(9912, "348", 348, "una proporción de la variación del nivel de precios en el largo plazo")),
    ],
    verificaciones=[
        Verificacion("las sendas cumplen (9.8) y (9.9)", _v_sistema),
        Verificacion("punto de silla: (9.22) y (9.23)", _v_silla),
        Verificacion("solo un salto lleva al equilibrio", _v_unico),
        Verificacion("neutralidad a la larga y sobrerreacción", _v_neutral),
        Verificacion("paridad de intereses en todo el camino", _v_paridad),
    ],
)
