"""simuladores/micro/modelos/nivel_06/u27_principal_agente.py — riesgo moral y contrato óptimo (sección VI).

Laffont y Martimort, capítulo 4: esfuerzo e ∈ {0, 1} con costo ψ; producción alta con probabilidad π1 si hay esfuerzo y π0
si no (Δπ = π1 − π0). El principal, neutral al riesgo, paga t̄ si la producción es alta y t̲ si es baja. Utilidad inversa
del pago, h(u) = u + r·u²/2 (r: aversión al riesgo).
  esfuerzo observable   C^FB = ψ + rψ²/2                      (paga lo mismo en los dos casos)
  esfuerzo oculto       ū = ψ + (1−π1)ψ/Δπ,  u̲ = ψ − π1ψ/Δπ   C^SB = C^FB + rψ²π1(1−π1)/[2(Δπ)²]
Se induce el esfuerzo si B = Δπ·ΔS no es menor que su costo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _h(p, u):
    return u + p["r"] * u ** 2 / 2


def _pi1(p):
    return p["pi0"] + p["dpi"]


def _utilidades(p):
    """(ū, u̲) del contrato óptimo con esfuerzo oculto."""
    return p["psi"] + (1 - _pi1(p)) * p["psi"] / p["dpi"], p["psi"] - _pi1(p) * p["psi"] / p["dpi"]


def _costos(p):
    """(C^FB, C^SB)"""
    fb = _h(p, p["psi"])
    return fb, fb + p["r"] * p["psi"] ** 2 * _pi1(p) * (1 - _pi1(p)) / (2 * p["dpi"] ** 2)


def _B(p):
    return p["dpi"] * p["dS"]


def _resultados(p):
    (ua, ub), (fb, sb), B = _utilidades(p), _costos(p), _B(p)
    return {"pago si la producción es alta": _h(p, ua), "pago si la producción es baja": _h(p, ub),
            "pago fijo si el esfuerzo se viera": fb, "costo de inducir el esfuerzo oculto": sb, "costo de agencia": sb - fb,
            "beneficio del esfuerzo B": B, "¿hay esfuerzo si se observa? (1 sí)": float(B >= fb),
            "¿hay esfuerzo si no se observa? (1 sí)": float(B >= sb)}


def _curvas(p):
    (fb, sb), B = _costos(p), _B(p)
    x = np.linspace(0, max(1.6 * sb, 1.25 * B), 400)
    x = np.unique(np.r_[x, fb, sb])
    que = "lo induce" if B >= sb else ("no lo induce, aunque viéndolo sí" if B >= fb else "no lo induce ni viéndolo")
    return {"lineas": {"esfuerzo observable": (x, np.maximum(0, x - fb), config.VERDE), "esfuerzo oculto": (x, np.maximum(0, x - sb), config.AZUL2)},
            "puntos": [(fb, 0.0, "$C^{FB}$"), (sb, 0.0, "$C^{SB}$")] if sb - fb > 1e-9 else [(fb, 0.0, "$C^{FB} = C^{SB}$")],
            "equilibrio": (B, max(0.0, B - sb)),
            "anotacion": f"B = {B:.2f}: el principal {que}\ncosto de agencia = {sb - fb:.3f}"}


def _ecuaciones_calibradas(p):
    (ua, ub), (fb, sb) = _utilidades(p), _costos(p)
    return [f"$u_a = {ua:.3f}, \\quad u_b = {ub:.3f}$",
            f"$C^{{FB}} = {p['psi']:.2f} + {p['r']:.2f}\\cdot {p['psi']:.2f}^2/2 = {fb:.3f}$",
            f"$C^{{SB}} = {fb:.3f} + {sb - fb:.3f} = {sb:.3f} \\quad \\mathrm{{frente\\ a}} \\quad B = {_B(p):.3f}$"]


_P0 = {"dS": 2.0, "pi0": 0.3, "dpi": 0.4, "psi": 0.5, "r": 1.0}


def _v_contrato():
    """El contrato es el más barato: búsqueda en malla de (ū, u̲) que cumplan incentivos y participación."""
    ua, ub = np.meshgrid(np.linspace(-0.5, 1.5, 1001), np.linspace(-0.9, 0.9, 901))
    p1, p0 = _pi1(_P0), _P0["pi0"]
    ic = p1 * ua + (1 - p1) * ub - _P0["psi"] >= p0 * ua + (1 - p0) * ub - 1e-9
    pc = p1 * ua + (1 - p1) * ub - _P0["psi"] >= -1e-9
    costo = np.where(ic & pc, p1 * _h(_P0, ua) + (1 - p1) * _h(_P0, ub), np.inf).min()
    sb = _costos(_P0)[1]
    return 0 <= costo - sb + 1e-12 < 2e-3, f"costo mínimo por malla {costo:.4f}; fórmula (4.41) {sb:.4f}"


def _v_restricciones():
    """Incentivos y participación se cumplen con igualdad, y el costo esperado de los pagos es C^SB, en 300 casos."""
    rng, peor = np.random.default_rng(7), 0.0
    for _ in range(300):
        p = {"dS": 2.0, "pi0": rng.uniform(.05, .4), "dpi": rng.uniform(.3, .55), "psi": rng.uniform(.1, .5), "r": rng.uniform(0, 1.5)}
        ua, ub = _utilidades(p)
        p1 = _pi1(p)
        con, sin = p1 * ua + (1 - p1) * ub - p["psi"], p["pi0"] * ua + (1 - p["pi0"]) * ub
        peor = max(peor, abs(con), abs(con - sin), abs(p1 * _h(p, ua) + (1 - p1) * _h(p, ub) - _costos(p)[1]))
    return peor < 1e-12, f"las dos restricciones activas y E[t] = C^SB (error máximo {peor:.1e})"


def _v_neutral():
    """Con r → 0 el riesgo moral no cuesta: transferencias (4.12) y (4.13) de la obra y C^SB = ψ."""
    p = dict(_P0, r=0.0)
    res = _resultados(p)
    ok = abs(res["pago si la producción es baja"] + p["pi0"] * p["psi"] / p["dpi"]) < 1e-12 and \
        abs(res["pago si la producción es alta"] - (1 - p["pi0"]) * p["psi"] / p["dpi"]) < 1e-12 and abs(res["costo de agencia"]) < 1e-12
    return ok, f"t̄ = {res['pago si la producción es alta']:.3f}, t̲ = {res['pago si la producción es baja']:.3f}, costo de agencia 0"


def _v_utilidad():
    """h es la inversa de u(x) = (−1 + √(1 + 2rx))/r, la utilidad de la obra, en los dos pagos del contrato."""
    u = lambda t: (-1 + np.sqrt(1 + 2 * _P0["r"] * t)) / _P0["r"]
    err = max(abs(u(_h(_P0, v)) - v) for v in (*_utilidades(_P0), _P0["psi"]))
    return err < 1e-12, f"u(h(u)) = u en los tres pagos (error {err:.1e})"


def _v_azar():
    """Monte Carlo: con el contrato, el agente que se esfuerza obtiene en promedio su reserva y el principal paga C^SB."""
    rng, n = np.random.default_rng(8), 200_000
    alta = rng.random(n) < _pi1(_P0)
    ua, ub = _utilidades(_P0)
    util = np.where(alta, ua, ub) - _P0["psi"]
    pago = np.where(alta, _h(_P0, ua), _h(_P0, ub))
    ee = [x.std() / np.sqrt(n) for x in (util, pago)]
    return abs(util.mean()) < 4 * ee[0] and abs(pago.mean() - _costos(_P0)[1]) < 4 * ee[1], \
        f"utilidad media {util.mean():+.4f} (0) y pago medio {pago.mean():.4f} ({_costos(_P0)[1]:.4f}); a menos de 4 errores estándar"


MODELO = Modelo(
    id="u27", nivel=6, nombre="Riesgo moral: contrato óptimo entre principal y agente",
    xlabel="Beneficio de que el agente se esfuerce ($B$)", ylabel="Lo que gana el principal induciendo el esfuerzo",
    parametros=[
        Parametro("dS", _P0["dS"], 0.5, 5, 0.1, "Valor de producir alto y no bajo (ΔS)", grupo="principal", unidad="u. m.",
                  definicion="cuánto más vale para el principal la producción alta que la baja"),
        Parametro("pi0", _P0["pi0"], 0.05, 0.4, 0.05, "Probabilidad de éxito sin esfuerzo (π₀)", grupo="información", unidad="probabilidad",
                  definicion="probabilidad de producción alta si el agente no se esfuerza"),
        Parametro("dpi", _P0["dpi"], 0.3, 0.55, 0.05, "Cuánto sube con esfuerzo (Δπ)", grupo="información", unidad="probabilidad",
                  definicion="aumento de la probabilidad de producción alta por el esfuerzo: cuánto dice el resultado de la conducta"),
        Parametro("psi", _P0["psi"], 0.1, 0.5, 0.05, "Costo del esfuerzo para el agente (ψ)", grupo="agente", unidad="utilidad",
                  definicion="desutilidad de esforzarse"),
        Parametro("r", _P0["r"], 0, 1.5, 0.1, "Aversión al riesgo del agente (r)", grupo="agente",
                  definicion="aversión absoluta al riesgo del agente con pago cero; con 0 es neutral"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el dueño no puede ver cuánto se esfuerza quien trabaja para él, ¿qué pago lo mueve a esforzarse y cuánto le cuesta no verlo?",
        contexto="Cuando quien decide no es quien recibe el resultado, el contrato solo puede apoyarse en lo que se ve. La teoría de los "
                 "incentivos de los años setenta estudió qué contratos hacen que convenga actuar bien.",
        autores="Mirrlees, Holmström, Grossman y Hart; exposición de Laffont y Martimort.",
        supuestos=["Dos niveles de esfuerzo y dos resultados; el esfuerzo no se ve y el resultado sí.",
                   "El principal es neutral al riesgo; el agente, averso.",
                   "Utilidad del agente separable: u(t) − ψ·e, con reserva cero.",
                   "El principal propone y el agente acepta o no; el contrato se cumple."],
        variables=[("t_a, t_b", "pagos según el resultado — endógenos"), ("e", "esfuerzo inducido — endógeno"),
                   ("ΔS, π₀, Δπ", "valor e información del resultado — exógenos"), ("ψ, r", "costo del esfuerzo y aversión al riesgo — exógenos")],
        ecuaciones=[Ecuacion("\\pi_1 u_a + (1-\\pi_1)\\,u_b - \\psi \\geq \\pi_0 u_a + (1-\\pi_0)\\,u_b", "restricción de incentivos",
                             "al agente le conviene esforzarse",
                             Fuente(1618, "158", 173, "which replaces the incentive constraint (4.3), and also"), "(4.24)", relacion="literal", notacion="ū → u_a, si sale bien; u̲ → u_b, si sale mal"),
                    Ecuacion("\\pi_1 u_a + (1-\\pi_1)\\,u_b - \\psi \\geq 0", "restricción de participación",
                             "acepta el contrato",
                             Fuente(1618, "158", 173, "which replaces the participation constraint (4.4)."), "(4.25)", relacion="literal", notacion="ū → u_a; u̲ → u_b"),
                    Ecuacion("t_a = h\\left(\\psi + (1-\\pi_1)\\frac{\\psi}{\\Delta\\pi}\\right), \\quad t_b = h\\left(\\psi - \\pi_1\\frac{\\psi}{\\Delta\\pi}\\right)", "pagos óptimos",
                             "premio si sale bien y castigo si sale mal, los justos para que se esfuerce",
                             Fuente(1618, "160", 175, "over, second-best transfers are given by"), "(4.32)", relacion="literal", notacion="t̄^SB → t_a; t̲^SB → t_b, que es la (4.33)"),
                    Ecuacion("C^{SB} = \\psi + \\frac{r\\psi^2}{2} + \\frac{r\\,\\psi^2\\,\\pi_1(1-\\pi_1)}{2\\,(\\Delta\\pi)^2}", "costo con esfuerzo oculto",
                             "el último término es lo que cuesta no ver el esfuerzo",
                             Fuente(1618, "162", 177, "Gathering everything, we finally have the following expression of"), "(4.41)", relacion="literal"),
                    Ecuacion("C^{FB} = \\psi + \\frac{r\\psi^2}{2}", "costo con esfuerzo observable",
                             "un pago fijo: el agente no corre riesgo",
                             Fuente(1618, "162", 177, "cost of implementing effort with such a utility function would"), "(4.42)", relacion="literal"),
                    Ecuacion("B = \\Delta\\pi\\,\\Delta S \\geq C^{SB}", "cuándo se induce el esfuerzo",
                             "el beneficio esperado alcanza para pagar el contrato",
                             Fuente(1618, "160", 175, "is the optimal choice of the principal whenever"), "(4.36)", relacion="literal")],
        derivacion=["\\pi_1 u_a + (1-\\pi_1)\\,u_b = \\psi, \\qquad \\Delta\\pi\\,(u_a - u_b) = \\psi",
                    "u_a = \\psi + (1-\\pi_1)\\frac{\\psi}{\\Delta\\pi}, \\qquad u_b = \\psi - \\pi_1\\frac{\\psi}{\\Delta\\pi}",
                    "C^{SB} = E\\left[\\tilde{u} + \\frac{r}{2}\\tilde{u}^2\\right] = \\psi + \\frac{r}{2}\\psi^2 + \\frac{r}{2}\\,\\mathrm{var}(\\tilde{u})",
                    "\\mathrm{var}(\\tilde{u}) = \\frac{\\pi_1(1-\\pi_1)\\,\\psi^2}{(\\Delta\\pi)^2}",
                    "AC = C^{SB} - C^{FB} = \\frac{r\\,\\psi^2\\,\\pi_1(1-\\pi_1)}{2\\,(\\Delta\\pi)^2}"],
        intuicion="Un sueldo fijo asegura al agente, pero no lo mueve a esforzarse; un pago según el resultado lo mueve, pero lo carga de "
                  "riesgo, y hay que compensárselo. El costo de agencia es esa compensación: sube con la aversión al riesgo y con lo poco "
                  "que el resultado dice de la conducta.",
        equilibrio="Las dos restricciones se cumplen con igualdad. Si B está entre los dos costos, habría esfuerzo si se viera y no lo hay "
                   "porque no se ve.",
        limitaciones=["Solo dos esfuerzos y dos resultados.",
                      "La utilidad cuadrática inversa vale mientras u no baje de −1/r; los controles respetan ese límite.",
                      "Sin responsabilidad limitada: el agente puede tener que pagar si sale mal.",
                      "La calibración es ilustrativa: la obra no da cifras. No cambia qué efecto tiene cada parámetro."],
        evolucion="Si lo oculto es la calidad y no la conducta, es selección adversa (u24) o señalización (u25). La aversión al riesgo "
                  "y su prima están en u28.",
        fuentes=[Fuente(1618, "160", 175, "When the agent is strictly risk-averse, the optimal con", "proposición 4.4: el contrato óptimo"),
                 Fuente(1618, "161", 176, "between inducing effort and providing insurance to the agent.", "proposición 4.5: incentivos contra seguro"),
                 Fuente(2055, "423", 435, "Second-best level of effort with moral hazard and risk a", "la misma exposición")],
        graficos=[FuenteGrafica("deriva", Fuente(1618, "160", 175, "is the optimal choice of the principal whenever", "B frente a C^SB"),
                                "(4.36)", "B en el horizontal, como en la figura 4.4 de la obra; lo que gana el principal sobre no pedir esfuerzo, en el vertical",
                                "max{0, B − C^FB} y max{0, B − C^SB}; la obra marca los dos umbrales sobre el eje B sin eje vertical",
                                busqueda=[1618, 2055, 1654, 194])],
    ),
    escenarios=[
        Escenario("neutral", "el agente es neutral al riesgo", {"r": 0.0},
                  "A un agente neutral no le pesa el riesgo: el pago según el resultado lo mueve sin compensación alguna y el esfuerzo se logra al mismo "
                  "costo que si se viera.",
                  cadena=["r = 0", "el riesgo no se compensa", "C^SB = C^FB = ψ", "no ver el esfuerzo no cuesta"],
                  fuente=Fuente(1618, "154", 169, "Moral hazard is not an issue with a risk-neutral agent")),
        Escenario("mas_averso", "el agente es más averso al riesgo", {"r": 1.5},
                  "El mismo premio y castigo pesan más y hay que compensarlos: el costo del esfuerzo oculto supera el beneficio y el principal renuncia a "
                  "pedirlo, aunque viéndolo sí lo pediría.",
                  cadena=["↑r", "↑ compensación por el riesgo", "↑ C^SB más que C^FB", "C^FB < B < C^SB", "no se induce el esfuerzo"],
                  fuente=Fuente(1618, "162", 177, "This agency cost increases with r, a measure of the agent’s degree of risk")),
        Escenario("mas_ruido", "el resultado dice menos del esfuerzo (π₁ = 1/2)", {"pi0": 0.1},
                  "Con π₁ en 1/2 el resultado es lo más incierto posible: se castiga o premia más por azar, sube el costo de agencia y deja de "
                  "convenir pedir esfuerzo.",
                  cadena=["π₁ → 1/2", "↑ varianza del resultado", "↑ riesgo que carga el agente", "↑ costo de agencia", "no se induce el esfuerzo"],
                  fuente=Fuente(1618, "162", 177, "is a rather poor indicator of the agent’s effort. Therefore, more noisy measures of")),
    ],
    verificaciones=[
        Verificacion("el contrato es el más barato (malla de contratos)", _v_contrato),
        Verificacion("restricciones activas y costo esperado (300 casos)", _v_restricciones),
        Verificacion("agente neutral: transferencias (4.12) y (4.13)", _v_neutral),
        Verificacion("h es la inversa de la utilidad de la obra", _v_utilidad),
        Verificacion("Monte Carlo del contrato", _v_azar),
    ],
)
