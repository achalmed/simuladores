"""simuladores/macro/modelos/nivel_08/m121_politica_optima_nk.py — política monetaria óptima: discreción frente a compromiso (nivel 8).

El problema de Galí (cap. 5, estado estacionario eficiente): el banco central minimiza E₀ Σ β^t(π_t² + α_x·x_t²) sujeto a
  π_t = β·E_t π_{t+1} + κ·x_t + u_t,   u_t = ρ_u·u_{t−1} + ε_t                          (2) y (3)
  discreción    x_t = −(κ/α_x)·π_t   →   π_t = α_x·Ψ·u_t,  Ψ = 1/[κ² + α_x(1 − βρ_u)]     (5) a (7)
  compromiso    x_t = −(κ/α_x)·p̂_t  →   p̂_t = δ·p̂_{t−1} + δ/(1 − δβρ_u)·u_t           (14) a (16)
Se dibuja la respuesta a un choque de costos de 1 %.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_H = 12                                               # trimestres que muestra la figura


def _delta(p):
    a = p["alfa_x"] / (p["alfa_x"] * (1 + p["beta"]) + p["kappa"] ** 2)
    return float((1 - np.sqrt(1 - 4 * p["beta"] * a * a)) / (2 * a * p["beta"]))


def _sendas(p, T=_H):
    """(π, x, p) con discreción y con compromiso ante u₀ = 1, trimestres 0…T."""
    t = np.arange(T + 1)
    u = p["rho"] ** t.astype(float)
    psi = 1 / (p["kappa"] ** 2 + p["alfa_x"] * (1 - p["beta"] * p["rho"]))
    pd = p["alfa_x"] * psi * u
    d = _delta(p)
    c = d / (1 - d * p["beta"] * p["rho"])
    pn = np.zeros(T + 1)
    for j in range(T + 1):
        pn[j] = (d * pn[j - 1] if j else 0.0) + c * u[j]
    k = p["kappa"] / p["alfa_x"]
    return (pd, -k * pd, np.cumsum(pd)), (np.diff(pn, prepend=0.0), -k * pn, pn)


def _perdida(p, s, T):
    b = p["beta"] ** np.arange(T + 1)
    return float(np.sum(b * (s[0] ** 2 + p["alfa_x"] * s[1] ** 2)))


def _resultados(p):
    d, c = _sendas(p, 600)
    ld, lc = _perdida(p, d, 600), _perdida(p, c, 600)
    return {"inflación inicial con discreción (%)": float(d[0][0]), "inflación inicial con compromiso (%)": float(c[0][0]),
            "brecha inicial con discreción (%)": float(d[1][0]), "brecha inicial con compromiso (%)": float(c[1][0]),
            "precios a los 12 trimestres, discreción (%)": float(d[2][_H]), "precios a los 12 trimestres, compromiso (%)": float(c[2][_H]),
            "pérdida con discreción": ld, "pérdida con compromiso": lc, "lo que ahorra comprometerse (%)": 100 * (1 - lc / ld)}


def _curvas(p):
    t = np.arange(_H + 1.0)
    d, c = _sendas(p)
    R = _resultados(p)
    return {"lineas": {"inflación, discreción": (t, d[0], config.AZUL2), "inflación, compromiso": (t, c[0], config.ROJO),
                       "nivel de precios, discreción": (t, d[2], config.GRIS), "nivel de precios, compromiso": (t, c[2], config.DORADO)},
            "anotacion": (f"brecha inicial: discreción {R['brecha inicial con discreción (%)']:.2f} %,\ncompromiso {R['brecha inicial con compromiso (%)']:.2f} %\n"
                          f"comprometerse ahorra {R['lo que ahorra comprometerse (%)']:.1f} % de la pérdida")}


def _ecuaciones_calibradas(p):
    psi = 1 / (p["kappa"] ** 2 + p["alfa_x"] * (1 - p["beta"] * p["rho"]))
    d = _delta(p)
    k = p["kappa"] / p["alfa_x"]
    return [f"$\\pi_t = {p['beta']:.3f}\\,E_t\\pi_{{t+1}} + {p['kappa']:.4f}\\,x_t + u_t, \\quad \\alpha_x = {p['alfa_x']:.5f}$",
            f"discreción: $\\pi_t = {p['alfa_x'] * psi:.3f}\\,u_t, \\quad x_t = -{p['kappa'] * psi:.3f}\\,u_t$",
            f"compromiso: $\\hat{{p}}_t = {d:.3f}\\,\\hat{{p}}_{{t-1}} + {d / (1 - d * p['beta'] * p['rho']):.3f}\\,u_t, \\quad x_t = -{k:.2f}\\,\\hat{{p}}_t$"]


# κ = λ(σ + (φ + α)/(1 − α)) y α_x = κ/ε con la calibración del capítulo 3: θ = 2/3, σ = φ = 1, α = 1/3, ε = 6
_P0 = {"rho": 0.0, "kappa": 0.1275, "alfa_x": 0.02125, "beta": 0.99}


def _v_galil():
    """Figuras 5.1 y 5.2 de Galí, leídas: con ρ = 0, π₀ ≈ 0,57 y 0,43, x₀ ≈ −3,4 y −2,6; con 0,8, π₀ ≈ 1,0 y 0,65, x₀ ≈ −6,2 y −3,9."""
    a, b = _resultados(_P0), _resultados(dict(_P0, rho=0.8))
    v = [a["inflación inicial con discreción (%)"], a["inflación inicial con compromiso (%)"], a["brecha inicial con discreción (%)"], a["brecha inicial con compromiso (%)"],
         b["inflación inicial con discreción (%)"], b["inflación inicial con compromiso (%)"], b["brecha inicial con discreción (%)"], b["brecha inicial con compromiso (%)"]]
    return np.allclose(v, [0.57, 0.43, -3.4, -2.6, 1.02, 0.65, -6.15, -3.9], atol=0.06), ", ".join(f"{x:.2f}" for x in v)


def _v_planificador():
    """El compromiso es el mínimo de la pérdida: se resuelve a fuerza bruta el problema cuadrático de 250 periodos en las brechas."""
    peor = 0.0
    for q in ({}, {"rho": 0.8}, {"alfa_x": 0.2, "rho": 0.5}):
        p, T = dict(_P0, **q), 250
        b, k = p["beta"], p["kappa"]
        i = np.arange(T)
        M = np.where(i[None, :] >= i[:, None], k * b ** (i[None, :] - i[:, None]).clip(0), 0.0)        # π_t = Σ β^j (κ x_{t+j} + u_{t+j})
        u = p["rho"] ** i.astype(float)
        cu = M @ u / k
        W = np.diag(b ** i)
        x = np.linalg.solve(M.T @ W @ M + p["alfa_x"] * W, -M.T @ W @ cu)
        peor = max(peor, float(np.max(np.abs(x[:40] - _sendas(p, 39)[1][1]))))
    return peor < 1e-6, f"diferencia máxima de la brecha en 40 trimestres: {peor:.0e}"


def _v_discrecion():
    """Discreción: dada la expectativa, la brecha elegida minimiza la pérdida del periodo (búsqueda en malla) y la curva de Phillips se cumple."""
    peor = 0.0
    for q in ({}, {"rho": 0.8}, {"alfa_x": 0.1}):
        p = dict(_P0, **q)
        (pi, x, _pr), _c = _sendas(p, 30)
        u = p["rho"] ** np.arange(31.0)
        peor = max(peor, float(np.max(np.abs(pi[:-1] - p["beta"] * pi[1:] - p["kappa"] * x[:-1] - u[:-1]))))
        v = p["beta"] * pi[1] + u[0]
        m = np.linspace(x[0] - 1, x[0] + 1, 200001)
        peor = max(peor, 0.0 if abs(m[np.argmin((p["kappa"] * m + v) ** 2 + p["alfa_x"] * m ** 2)] - x[0]) < 2e-5 else 1.0)
    return peor < 1e-9, f"residuo de la curva de Phillips {peor:.0e}"


def _v_precios():
    """Con compromiso el nivel de precios vuelve a su sitio; con discreción queda más alto para siempre. Y comprometerse nunca pierde más."""
    ok, g = True, []
    for rho in (0.0, 0.5, 0.8):
        for ax in (0.005, 0.02125, 0.2):
            p = dict(_P0, rho=rho, alfa_x=ax)
            d, c = _sendas(p, 600)
            R = _resultados(p)
            ok &= abs(c[2][-1]) < 1e-6 and d[2][-1] > 0.05 and R["pérdida con compromiso"] < R["pérdida con discreción"]
            g.append(R["lo que ahorra comprometerse (%)"])
    return ok, f"nueve casos: comprometerse ahorra entre {min(g):.1f} y {max(g):.1f} % de la pérdida"


def _v_limites():
    """Clarida, Galí y Gertler (3.7) y (3.8): sin cuidar la producción, π = 0 y x = −u/κ; cuidando solo la producción, π = u/(1 − βρ) y x = 0."""
    a, b = _sendas(dict(_P0, alfa_x=1e-9, rho=0.5))[0], _sendas(dict(_P0, alfa_x=1e9, rho=0.5))[0]
    return abs(a[0][0]) < 1e-5 and abs(a[1][0] + 1 / 0.1275) < 1e-4 and abs(b[0][0] - 1 / (1 - 0.495)) < 1e-6 and abs(b[1][0]) < 1e-6, \
        f"x = {a[1][0]:.3f} y π = {b[0][0]:.3f}"


MODELO = Modelo(
    id="m121", nivel=8, nombre="Política monetaria óptima: discreción frente a compromiso",
    xlabel="Trimestres desde el choque ($t$)", ylabel="Desvío, % (inflación y nivel de precios)",
    parametros=[
        Parametro("rho", _P0["rho"], 0, 0.9, 0.05, "Persistencia del choque ρ", grupo="choque", unidad="",
                  definicion="qué parte del choque de costos queda al trimestre siguiente"),
        Parametro("alfa_x", _P0["alfa_x"], 0.00125, 0.25, 0.00125, "Peso de la producción α_x", grupo="banco central", unidad="",
                  definicion="cuánto le importa al banco central la brecha de producto frente a la inflación"),
        Parametro("kappa", _P0["kappa"], 0.03, 0.5, 0.0025, "Pendiente de la curva de Phillips κ", grupo="economía", unidad="",
                  definicion="cuánto baja la inflación si la producción cae por debajo de la eficiente; pequeña si los precios son rígidos"),
        Parametro("beta", _P0["beta"], 0.9, 0.995, 0.005, "Factor de descuento β", grupo="economía", unidad="",
                  definicion="cuánto pesa la inflación esperada en la de hoy"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando suben los costos, ¿cómo puede una promesa sobre los próximos trimestres bajar la inflación de hoy?",
        contexto="Un choque de costos obliga a elegir: menos inflación o menos caída de la producción. En el modelo nuevo keynesiano la inflación de hoy "
                 "depende de lo que se espera de mañana, y entonces importa si el banco central puede atarse a un plan o decide cada vez de nuevo.",
        autores="Clarida, Galí y Gertler (1999); Woodford; la exposición es de Galí.",
        supuestos=["El estado estacionario es eficiente: no hay sesgo inflacionario, solo de estabilización.", "El banco central controla la brecha y la inflación de cada trimestre.",
                   "La gente cree el plan cuando hay compromiso.", "Un solo choque de costos de 1 % en el trimestre 0."],
        variables=[("π_t, x_t", "inflación y brecha de producto — endógenas"), ("p̂_t", "nivel de precios, frente al de antes del choque"), ("u_t", "choque de costos — exógeno"),
                   ("α_x, κ, β", "preferencias del banco central y economía")],
        ecuaciones=[
            Ecuacion(r"E_0 \sum_{t=0}^{\infty} \beta^t\,(\pi_t^2 + \alpha_x\,x_t^2)", "pérdida", "lo que el banco central quiere hacer pequeño",
                     Fuente(483, "2", 124, "denotes the welfare-relevant output gap"), "(1)", relacion="literal"),
            Ecuacion(r"\pi_t = \beta\,E_t\{\pi_{t+1}\} + \kappa\,x_t + u_t", "curva de Phillips", "la inflación mira al futuro; el choque de costos crea el dilema",
                     Fuente(483, "3", 125, "Following much of the literature, we refer to disturbance"), "(2)", relacion="literal"),
            Ecuacion(r"x_t = -\frac{\kappa}{\alpha_x}\,\pi_t", "regla con discreción", "contra el viento: si hay inflación, se enfría la economía",
                     Fuente(483, "5", 127, "The optimality condition for the problem above is given by"), "(5)", relacion="literal"),
            Ecuacion(r"\pi_t = \alpha_x\,\Psi\,u_t, \quad \Psi = \frac{1}{\kappa^2 + \alpha_x(1 - \beta\rho_u)}", "equilibrio con discreción", "nada queda cuando el choque se va",
                     Fuente(483, "5", 127, "Iterating the previous equation forward we obtain an expression for equi"), "(6)", relacion="literal"),
            Ecuacion(r"x_t = -\frac{\kappa}{\alpha_x}\,\hat{p}_t", "regla con compromiso", "contra el nivel de precios, no contra la inflación",
                     Fuente(483, "9", 131, "central bank sets the sign and"), "(14)", relacion="literal",
                     notacion="p̂_t = p_t − p_{−1}"),
            Ecuacion(r"\hat{p}_t = \delta\,\hat{p}_{t-1} + \frac{\delta}{1 - \delta\beta\rho_u}\,u_t", "precios con compromiso", "suben y vuelven: δ es menor que 1",
                     Fuente(483, "9", 131, "The stationary solution to the previous"), "(15)", relacion="literal",
                     notacion="δ = [1 − √(1 − 4βa²)]/(2aβ), a = α_x/[α_x(1 + β) + κ²]"),
            Ecuacion(r"x_t = \delta\,x_{t-1} - \frac{\kappa\,\delta}{\alpha_x(1 - \delta\beta\rho_u)}\,u_t", "brecha con compromiso", "sigue abierta cuando el choque ya pasó",
                     Fuente(483, "9", 131, "the equilibrium process for the output gap"), "(16)", relacion="literal")],
        derivacion=[r"\mathrm{mín}\;\pi_t^2 + \alpha_x x_t^2 \quad \mathrm{con} \quad \pi_t = \kappa x_t + v_t \Rightarrow x_t = -\frac{\kappa}{\alpha_x}\,\pi_t",
                    r"\pi_t = \frac{\alpha_x\beta}{\alpha_x + \kappa^2}\,E_t\{\pi_{t+1}\} + \frac{\alpha_x}{\alpha_x + \kappa^2}\,u_t",
                    r"\alpha_x x_t - \kappa\gamma_t = 0, \quad \pi_t + \gamma_t - \gamma_{t-1} = 0, \quad \gamma_{-1} = 0",
                    r"x_0 = -\frac{\kappa}{\alpha_x}\pi_0, \quad x_t = x_{t-1} - \frac{\kappa}{\alpha_x}\pi_t",
                    r"\pi_t = \kappa x_t + \kappa \sum_{k=1}^{\infty} \beta^k E_t\{x_{t+k}\} + \frac{u_t}{1 - \beta\rho_u}"],
        intuicion="Prometer que la economía seguirá algo fría los próximos trimestres baja la inflación que se espera, y con ella la de hoy: se consigue menos "
                  "inflación con menos caída de la producción. Pero, llegado el momento, conviene no cumplir: por eso sin compromiso nadie lo cree.",
        equilibrio="Con compromiso, la inflación pasa por debajo de cero para deshacer la subida de precios; con discreción, los precios quedan más altos para siempre.",
        limitaciones=["El compromiso no es creíble por sí solo: hay que sostenerlo con reputación o con reglas.",
                      "Se necesita observar la brecha eficiente y el choque.", "Calibración trimestral de la obra (capítulo 3: β, σ, φ y θ). α = 1/3 y ε = 6 no están escritos en ese manuscrito: son los que dan "
                      "las cifras de la figura 5.1. El choque es de 1 %.",
                      "La brecha no se dibuja: es varias veces mayor y se lee en los resultados."],
        evolucion="Cierra el modelo de tres ecuaciones (m56) con un banco central que optimiza en vez de seguir la regla de Taylor (m38). El sesgo inflacionario, "
                  "distinto, es el de m41; la curva de Phillips, la de m55.",
        fuentes=[Fuente(483, "11", 133, "often referred to as the stabilization bias", "el sesgo de estabilización"),
                 Fuente(51, "1672", 12, "To the extent cost push inflation is present, there", "el dilema entre inflación y producción"),
                 Fuente(483, "14", 67, "In the baseline calibration of the model", "la calibración del capítulo 3")],
        graficos=[FuenteGrafica("reproduce", Fuente(483, "s. f.", 150, "Optimal Responses to a Transitory Cost-Push Shock"), "Figure 5.1",
                                ejes="trimestres (0 a 12) y desvío en por ciento",
                                como="los paneles de inflación y de nivel de precios, discreción y compromiso, en un solo gráfico; la brecha va en los resultados")],
    ),
    escenarios=[
        Escenario("persistente", "el choque dura (ρ = 0,8)", {"rho": 0.8},
                  "Los precios con compromiso tardan más en volver, pero vuelven; con discreción suben casi cinco por ciento y se quedan.",
                  cadena=["↑ρ", "presiones de costos que siguen", "↑ inflación esperada", "el compromiso frena más la inicial", "los precios vuelven"],
                  fuente=Fuente(483, "11", 133, "displays analogous impulse responses")),
        Escenario("solo_inflacion", "al banco central casi no le importa la producción (α_x = 0,00125)", {"alfa_x": 0.00125},
                  "La inflación se lleva a su meta casi de inmediato, a costa de una caída mayor de la producción.",
                  cadena=["↓α_x", "respuesta κ/α_x enorme", "la producción cae más", "inflación casi en la meta", "poca ganancia de comprometerse"],
                  fuente=Fuente(51, "1673", 13, "no concern for output deviations (i.e.,")),
        Escenario("precios_rigidos", "los precios son más rígidos (κ = 0,05)", {"kappa": 0.05},
                  "Enfriar la economía baja poco la inflación: el choque pasa casi entero a los precios en cualquiera de los dos regímenes.",
                  cadena=["↓κ", "la brecha pesa poco en la inflación", "regla menos activa", "↑ inflación inicial"],
                  fuente=Fuente(483, "8", 61, "is strictly decreasing in the index of price stickiness")),
    ],
    verificaciones=[
        Verificacion("las figuras 5.1 y 5.2 de Galí", _v_galil),
        Verificacion("compromiso: el mínimo a fuerza bruta", _v_planificador),
        Verificacion("discreción: óptima en cada periodo", _v_discrecion),
        Verificacion("precios que vuelven y ganancia de comprometerse", _v_precios),
        Verificacion("los límites de Clarida, Galí y Gertler", _v_limites),
    ],
)
