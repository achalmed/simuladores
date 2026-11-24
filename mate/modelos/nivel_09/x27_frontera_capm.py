"""simuladores/mate/modelos/nivel_09/x27_frontera_capm.py — dos acciones, frontera eficiente, cartera tangente y CAPM (sección IX).

El ejemplo de Brealey, Myers y Allen (cap. 8 y 9): Wal-Mart (10 %, σ 19,8 %) e IBM (15 %, σ 29,7 %), correlación 0,35, letras al 5 %.
  rendimiento   r = x₁r₁ + x₂r₂,  varianza = x₁²σ₁² + x₂²σ₂² + 2x₁x₂ρσ₁σ₂
  cartera S     la que hace máxima la razón de Sharpe (r − r_f)/σ: la recta desde r_f toca allí a la frontera
  CAPM          r − r_f = β(r_m − r_f), β_i = σ_im/σ_m², con S como cartera de mercado
Sin ventas en corto, como en la figura 9.3.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_S1 = 19.8                                            # desviación de Wal-Mart en la obra


def _cartera(p, x2):
    """(rendimiento, desviación) en % con la proporción x2 en IBM."""
    x1 = 1 - x2
    v = x1 ** 2 * _S1 ** 2 + x2 ** 2 * p["s2"] ** 2 + 2 * x1 * x2 * p["rho"] * _S1 * p["s2"]
    return x1 * p["r1"] + x2 * p["r2"], np.sqrt(np.maximum(v, 0.0))


def _minimo(p):
    """Proporción en IBM de la cartera de riesgo mínimo, entre 0 y 1."""
    d = _S1 ** 2 + p["s2"] ** 2 - 2 * p["rho"] * _S1 * p["s2"]
    x = (_S1 ** 2 - p["rho"] * _S1 * p["s2"]) / d if d > 1e-9 else 0.0
    return float(np.clip(x, 0.0, 1.0))


def _tangente(p):
    """Proporción en IBM de la cartera con mayor razón de Sharpe, entre 0 y 1."""
    e1, e2, c = p["r1"] - p["rf"], p["r2"] - p["rf"], p["rho"] * _S1 * p["s2"]
    z1, z2 = e1 * p["s2"] ** 2 - e2 * c, e2 * _S1 ** 2 - e1 * c
    cand = [0.0, 1.0] + ([z2 / (z1 + z2)] if abs(z1 + z2) > 1e-9 and 0 < z2 / (z1 + z2) < 1 else [])
    return max(cand, key=lambda x: (_cartera(p, x)[0] - p["rf"]) / _cartera(p, x)[1])


def _betas(p):
    """β de cada acción frente a la cartera S."""
    x = _tangente(p)
    vm, c = _cartera(p, x)[1] ** 2, p["rho"] * _S1 * p["s2"]
    return ((1 - x) * _S1 ** 2 + x * c) / vm, ((1 - x) * c + x * p["s2"] ** 2) / vm


def _resultados(p):
    r, s = _cartera(p, p["x2"])
    xt, xm = _tangente(p), _minimo(p)
    rs, ss = _cartera(p, xt)
    b1, b2 = _betas(p)
    return {"rendimiento de la cartera (%)": float(r), "desviación de la cartera (%)": float(s),
            "desviación mínima posible (%)": float(_cartera(p, xm)[1]), "proporción en IBM de riesgo mínimo": xm,
            "proporción en IBM de la cartera S": float(xt), "razón de Sharpe de S": float((rs - p["rf"]) / ss),
            "rendimiento con S y letras (%)": float(p["rf"] + p["a"] * (rs - p["rf"])), "desviación con S y letras (%)": float(p["a"] * ss),
            "beta de IBM frente a S": float(b2)}


def _curvas(p):
    x = np.linspace(0, 1, 201)
    r, s = _cartera(p, x)
    xt, R = _tangente(p), _resultados(p)
    rs, ss = _cartera(p, xt)
    ef = r >= _cartera(p, _minimo(p))[0] - 1e-12 if p["r2"] > p["r1"] else r <= _cartera(p, _minimo(p))[0] + 1e-12
    a = np.array([0.0, max(1.6, p["a"])])
    return {"lineas": {"carteras de las dos acciones": (s, r, config.GRIS),
                       "carteras eficientes": (np.where(ef, s, np.nan), np.where(ef, r, np.nan), config.AZUL2),
                       "préstamo y deuda con S": (a * ss, p["rf"] + a * (rs - p["rf"]), config.ROJO)},
            "equilibrio": (float(ss), float(rs)),
            "puntos": [(_S1, p["r1"], "Wal-Mart"), (p["s2"], p["r2"], "IBM"), (R["desviación de la cartera (%)"], R["rendimiento de la cartera (%)"], f"{100 * p['x2']:.0f} % en IBM")],
            "anotacion": (f"S: {100 * xt:.0f} % en IBM, Sharpe {R['razón de Sharpe de S']:.3f}\n"
                          f"con {p['a']:.2f} de la riqueza en S: rendimiento {R['rendimiento con S y letras (%)']:.1f} %,\n"
                          f"desviación {R['desviación con S y letras (%)']:.1f} %")}


def _ecuaciones_calibradas(p):
    r, s = _cartera(p, p["x2"])
    x2 = p["x2"]
    rs, _ss = _cartera(p, _tangente(p))
    b1, b2 = _betas(p)
    return [f"$r = {1 - x2:.2f} \\cdot {p['r1']:.1f} + {x2:.2f} \\cdot {p['r2']:.1f} = {r:.2f}$ %",
            f"$\\sigma^2 = {1 - x2:.2f}^2 \\cdot {_S1}^2 + {x2:.2f}^2 \\cdot {p['s2']:.1f}^2 + 2 \\cdot {1 - x2:.2f} \\cdot {x2:.2f} \\cdot {p['rho']:.2f} \\cdot {_S1} \\cdot {p['s2']:.1f} = {s ** 2:.1f}$",
            f"$r_S = {rs:.2f}$ %, $\\quad \\beta_W = {b1:.3f}$, $\\quad \\beta_I = {b2:.3f}$",
            f"CAPM: ${p['rf']:.1f} + {b1:.3f}\\,({rs:.2f} - {p['rf']:.1f}) = {p['rf'] + b1 * (rs - p['rf']):.2f}$ % (Wal-Mart)"]


_P0 = {"rho": 0.35, "rf": 5.0, "r1": 10.0, "r2": 15.0, "s2": 29.7, "x2": 0.4, "a": 0.5}


def _v_brealey():
    """Varianzas de las páginas 191 y 209: 381,1 (σ = 19,5 %) con ρ = 0,35; 564,5 (23,8 %) con ρ = 1; 0 con ρ = −1."""
    v = [_cartera(dict(_P0, rho=r), 0.4)[1] ** 2 for r in (0.35, 1.0, -1.0)]
    return abs(v[0] - 381.1) < 0.06 and abs(v[1] - 564.5) < 0.1 and abs(v[2]) < 1e-9 and abs(_cartera(_P0, 0.4)[0] - 12) < 1e-12, \
        f"varianzas {v[0]:.1f}, {v[1]:.1f} y {v[2]:.1f}; rendimiento 12 %"


def _v_minimo():
    """Nota 4 de la página 209: la cartera de riesgo mínimo tiene 78,4 % en Wal-Mart; y en malla no hay otra mejor."""
    x = _minimo(_P0)
    malla = np.linspace(0, 1, 100001)
    return abs((1 - x) - 0.784) < 5e-4 and abs(malla[np.argmin(_cartera(_P0, malla)[1])] - x) < 2e-5, f"{100 * (1 - x):.1f} % en Wal-Mart"


def _v_tangente():
    """La cartera S maximiza la razón de Sharpe (búsqueda en malla) en 200 combinaciones al azar de los parámetros."""
    rng, peor = np.random.default_rng(4), 0.0
    malla = np.linspace(0, 1, 4001)
    for _ in range(200):
        p = {"rho": rng.uniform(-0.9, 1), "rf": rng.uniform(0, 5.5), "r1": rng.uniform(6, 14), "r2": rng.uniform(6, 20), "s2": rng.uniform(21, 40)}
        r, s = _cartera(p, malla)
        rt, st = _cartera(p, _tangente(p))
        peor = max(peor, float(np.max((r - p["rf"]) / s) - (rt - p["rf"]) / st))
    return peor < 1e-9, f"ninguna cartera supera la razón de Sharpe de S (máxima ventaja {peor:.0e})"


def _v_capm():
    """Con S como mercado, r_i − r_f = β_i(r_S − r_f) para las dos acciones, y la β media ponderada es 1."""
    peor = 0.0
    for q in ({}, {"rho": 0.0}, {"rf": 3.0, "r2": 13.0}, {"rho": -0.3, "s2": 35.0}):
        p = dict(_P0, **q)
        x = _tangente(p)
        rs, (b1, b2) = _cartera(p, x)[0], _betas(p)
        peor = max(peor, abs(p["rf"] + b1 * (rs - p["rf"]) - p["r1"]), abs(p["rf"] + b2 * (rs - p["rf"]) - p["r2"]), abs((1 - x) * b1 + x * b2 - 1))
    return peor < 1e-10, f"desvío máximo del rendimiento frente al CAPM: {peor:.0e}"


def _v_prestamo():
    """Páginas 212 y 213: con S de 15 % y σ 16 % y letras al 5 %, la mitad en S da 10 % y 8 %; el doble, con deuda, 25 % y 32 %."""
    p = dict(_P0, rho=1.0, r1=6.0, r2=15.0, s2=16.0)                          # la acción 2 domina: S es ella sola
    v = [_resultados(dict(p, a=a)) for a in (0.5, 2.0)]
    q = [(r["rendimiento con S y letras (%)"], r["desviación con S y letras (%)"]) for r in v]
    return np.allclose(q, [(10, 8), (25, 32)]), f"{q[0][0]:.0f} % y {q[0][1]:.0f} %; {q[1][0]:.0f} % y {q[1][1]:.0f} %"


MODELO = Modelo(
    id="x27", nivel=9, nombre="Cartera: frontera eficiente, cartera tangente y CAPM",
    xlabel="Desviación estándar ($\\sigma$), %", ylabel="Rendimiento esperado ($r$), %",
    parametros=[
        Parametro("rho", _P0["rho"], -0.9, 1, 0.05, "Correlación ρ", grupo="riesgo", unidad="",
                  definicion="cuánto se mueven juntas las dos acciones, de −1 a 1"),
        Parametro("s2", _P0["s2"], 20.7, 40.7, 1, "Desviación de IBM σ₂", grupo="riesgo", unidad="%",
                  definicion="cuánto varía el rendimiento de IBM; el de Wal-Mart varía 19,8 %"),
        Parametro("r1", _P0["r1"], 6, 14, 0.5, "Rendimiento de Wal-Mart r₁", grupo="rendimiento", unidad="%",
                  definicion="rendimiento esperado de Wal-Mart"),
        Parametro("r2", _P0["r2"], 10, 20, 0.5, "Rendimiento de IBM r₂", grupo="rendimiento", unidad="%",
                  definicion="rendimiento esperado de IBM"),
        Parametro("rf", _P0["rf"], 0, 5.5, 0.25, "Tasa libre de riesgo r_f", grupo="rendimiento", unidad="%",
                  definicion="a la que se presta y se toma prestado sin riesgo (letras del Tesoro)"),
        Parametro("x2", _P0["x2"], 0, 1, 0.05, "Proporción en IBM x₂", grupo="decisión", unidad="",
                  definicion="parte del dinero en acciones que va a IBM; el resto, a Wal-Mart"),
        Parametro("a", _P0["a"], 0, 2, 0.1, "Riqueza en la cartera S", grupo="decisión", unidad="veces",
                  definicion="parte de la riqueza que se pone en la cartera S; más de 1 es endeudarse para invertir"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si IBM es más riesgosa que Wal-Mart, ¿cómo puede una cartera con algo de IBM ser menos riesgosa que Wal-Mart sola?",
        contexto="Harry Markowitz mostró que el riesgo de una cartera no es el promedio de los riesgos: depende de cuánto se mueven juntas "
                 "las acciones. Sharpe, Lintner y Treynor sacaron la consecuencia para el mercado: solo se paga el riesgo que no se "
                 "puede diversificar, y se mide con beta.",
        autores="Markowitz, las carteras eficientes; Sharpe (1964), Lintner (1965) y Treynor, el CAPM. El ejemplo es de Brealey, Myers y Allen.",
        supuestos=["A los inversionistas les importan solo el rendimiento esperado y la desviación estándar.", "Sin ventas en corto.",
                   "Se presta y se toma prestado a la misma tasa libre de riesgo.", "Para el CAPM, todos esperan lo mismo y S es la cartera del mercado."],
        variables=[("x₁, x₂", "proporciones de la cartera — decisión"), ("r, σ", "rendimiento y desviación de la cartera — endógenas"),
                   ("r₁, r₂, σ₁, σ₂, ρ, r_f", "datos de las acciones y de la tasa — exógenas")],
        ecuaciones=[
            Ecuacion(r"\sigma_p^2 = x_1^2 \sigma_1^2 + x_2^2 \sigma_2^2 + 2\,x_1 x_2\,\rho_{12}\,\sigma_1 \sigma_2", "varianza del portafolio",
                     "el último término es lo que se gana o se pierde por moverse juntas",
                     Fuente(666, "209", 241, "La varianza de un portafolio con una inversión de 60% en Wal-Mart"), "s. n.", relacion="literal"),
            Ecuacion(r"r = x_1 r_1 + x_2 r_2", "rendimiento esperado", "un promedio ponderado, sin sorpresas",
                     Fuente(666, "209", 241, "tan sólo un promedio ponderado de los rendimientos esperados"), "s. n.", relacion="algebra",
                     pasos="la obra lo dice en palabras: el rendimiento esperado es el promedio ponderado de los dos; con 60 % y 40 %, "
                           "0,6·10 + 0,4·15 = 12 %"),
            Ecuacion(r"\mathrm{Sharpe} = \frac{r_P - r_f}{\sigma_P}", "razón de Sharpe", "prima de riesgo por unidad de desviación",
                     Fuente(666, "213", 245, "se conoce como la razón de Sharpe"), "s. n.", relacion="literal"),
            Ecuacion(r"r = r_f + a\,(r_S - r_f), \quad \sigma = a\,\sigma_S", "préstamo y deuda", "la recta que une la tasa libre de riesgo con S",
                     Fuente(666, "212", 244, "ubicada a lo largo de la línea recta que une"), "s. n.", relacion="algebra",
                     pasos="de la varianza y el rendimiento de dos activos cuando uno carece de riesgo (nota 6): con a en S y 1 − a al interés r_f, "
                           "r = a·r_S + (1 − a)·r_f y σ = a·σ_S; la obra lo hace con a = ½ y a = 2"),
            Ecuacion(r"\frac{x_2}{x_1} = \frac{(r_2 - r_f)\,\sigma_1^2 - (r_1 - r_f)\,\rho\,\sigma_1\sigma_2}{(r_1 - r_f)\,\sigma_2^2 - (r_2 - r_f)\,\rho\,\sigma_1\sigma_2}",
                     "cartera tangente", "las proporciones que hacen máxima la razón de Sharpe",
                     Fuente(666, "213", 245, "El portafolio eficiente que corresponde al punto"), "s. n.", relacion="algebra",
                     pasos="se deriva la razón de Sharpe respecto de x₁ y de x₂, con la varianza y el rendimiento de arriba, y se iguala a cero: "
                           "r_i − r_f es proporcional a la covarianza de i con la cartera, dos ecuaciones lineales que se resuelven por Cramer"),
            Ecuacion(r"r - r_f = \beta\,(r_m - r_f)", "CAPM", "solo se paga el riesgo que la acción añade a la cartera del mercado",
                     Fuente(666, "214", 246, "Escribimos esta relación como"), "s. n.", relacion="literal"),
            Ecuacion(r"\beta_i = \frac{\sigma_{im}}{\sigma_m^2}", "beta", "covarianza con el mercado entre varianza del mercado",
                     Fuente(666, "196", 228, "Un estadístico definiría la beta de una acción"), "s. n.", relacion="literal")],
        derivacion=[r"\frac{\partial}{\partial x_i}\left[\frac{x_1 r_1 + x_2 r_2 - (x_1 + x_2)\,r_f}{\sigma_P}\right] = 0 \Rightarrow r_i - r_f = \lambda\,\sigma_{iP}",
                    r"r_P - r_f = \lambda\,\sigma_P^2 \Rightarrow \lambda = \frac{r_P - r_f}{\sigma_P^2}",
                    r"r_i - r_f = \frac{\sigma_{iP}}{\sigma_P^2}\,(r_P - r_f) = \beta_i\,(r_P - r_f)",
                    r"\frac{d\sigma^2}{dx_2} = 0 \Rightarrow x_2 = \frac{\sigma_1^2 - \rho\,\sigma_1\sigma_2}{\sigma_1^2 + \sigma_2^2 - 2\rho\,\sigma_1\sigma_2}"],
        intuicion="Cuando una acción baja, la otra a veces sube: parte del riesgo se cancela. Por eso la curva se comba hacia la izquierda, y más "
                  "cuanto menor es la correlación. Con préstamos, todos quieren la misma mezcla de acciones, S, y solo difieren en cuánto "
                  "de su riqueza ponen en ella.",
        equilibrio="La cartera S es el punto donde la recta más empinada desde r_f toca a la frontera. Si S es el mercado, las dos acciones quedan sobre "
                   "la línea del mercado de valores.",
        limitaciones=["Los rendimientos esperados y la correlación se estiman con mucho error.", "Con solo dos acciones la frontera es una curva; con más, el borde de un área.",
                      "Si una acción domina, S queda en una sola y la igualdad del CAPM no vale para la otra.",
                      "Datos del ejemplo de la obra, no de hoy."],
        evolucion="Es minimizar con restricciones (x05) una forma cuadrática (x07). El rendimiento exigido del CAPM es la tasa con que se descuenta en x14. "
                  "Las opciones (x28) transforman el riesgo en vez de repartirlo.",
        fuentes=[Fuente(666, "191", 223, "El mayor beneficio de la diversificación surge cuando dos acciones se correlacionan", "correlación y diversificación"),
                 Fuente(666, "209", 241, "El portafolio con el riesgo mínimo tiene 78.4% de su inversión", "la cartera de riesgo mínimo"),
                 Fuente(2511, "80", 80, "Por ello, esta cartera se llama cartera tangente", "la cartera tangente")],
        graficos=[FuenteGrafica("reproduce", Fuente(666, "209", 241, "La línea curvada ilustra cómo el rendimiento"), "FIGURA 9.3",
                                ejes="desviación estándar (%) y rendimiento esperado (%)",
                                como="la curva de las combinaciones de Wal-Mart e IBM, con el punto de 40 % en IBM"),
                  FuenteGrafica("reproduce", Fuente(666, "212", 244, "Los préstamos y el endeudamiento extienden el"), "FIGURA 9.5",
                                ejes="desviación estándar y rendimiento esperado (%)",
                                como="la recta desde la tasa libre de riesgo que toca en S a las carteras eficientes, con préstamo a la izquierda de S y deuda a la "
                                     "derecha; con dos acciones, la zona sombreada de la figura se reduce a una curva")],
    ),
    escenarios=[
        Escenario("juntas", "las acciones se mueven exactamente juntas (ρ = 1)", {"rho": 1.0},
                  "Ya no hay nada que cancelar: la curva es una recta y la cartera con 40 % en IBM tiene 23,8 % de desviación, el promedio.",
                  cadena=["↑ρ", "↑ covarianza", "la curva se endereza", "σ = promedio de las σ", "sin diversificación"],
                  fuente=Fuente(666, "191", 223, "o 40% del camino entre 19.8 y 29.7")),
        Escenario("opuestas", "las acciones se mueven en direcciones casi opuestas (ρ = −0,9)", {"rho": -0.9},
                  "El riesgo casi desaparece en la mezcla adecuada: es donde más se gana diversificando.",
                  cadena=["↓ρ", "covarianza negativa", "los riesgos se compensan", "la curva casi toca el eje", "↑ razón de Sharpe"],
                  fuente=Fuente(666, "191", 223, "El mayor beneficio de la diversificación surge cuando dos acciones se correlacionan")),
        Escenario("endeudarse", "se pone en S el doble de la riqueza, con deuda", {"a": 2.0},
                  "Sobre la misma recta, más allá de S: el rendimiento en exceso y la desviación se duplican y la razón de Sharpe no cambia.",
                  cadena=["a = 2", "se paga r_f por lo prestado", "r = r_f + 2(r_S − r_f)", "σ = 2σ_S", "igual razón de Sharpe"],
                  fuente=Fuente(666, "213", 245, "Tenemos el doble del propio dinero invertido en S")),
        Escenario("riesgo_minimo", "solo 20 % en IBM", {"x2": 0.2},
                  "Cerca de la cartera de riesgo mínimo: rinde más que Wal-Mart sola y, aun así, varía menos.",
                  cadena=["↓x₂", "cerca de 21,6 % en IBM", "los riesgos únicos se cancelan", "σ menor que 19,8 %", "r mayor que 10 %"],
                  fuente=Fuente(666, "209", 241, "tendríamos que mantener una pequeña inversión en IBM")),
    ],
    verificaciones=[
        Verificacion("las varianzas publicadas: 381,1, 564,5 y 0", _v_brealey),
        Verificacion("riesgo mínimo: 78,4 % en Wal-Mart", _v_minimo),
        Verificacion("la cartera S maximiza la razón de Sharpe", _v_tangente),
        Verificacion("CAPM con S como mercado", _v_capm),
        Verificacion("préstamo y deuda: 10 % y 8 %; 25 % y 32 %", _v_prestamo),
    ],
)
