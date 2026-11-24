"""simuladores/micro/modelos/nivel_07/u29_demanda_seguro.py — demanda de seguro con bienes contingentes (sección VII).

Nicholson, 18 (preferencias por el estado): riqueza Wb si no hay siniestro (probabilidad π) y Wm si lo hay (1 − π).
Utilidad V = π·Wb^R/R + (1−π)·Wm^R/R (logaritmo si R = 0). Un dólar de cobertura cuesta ρ: los precios de los bienes
contingentes son pm = ρ y pb = 1 − ρ; con ρ = 1 − π el seguro es actuarialmente justo.
  óptimo     π·U'(Wb)/[(1−π)·U'(Wm)] = pb/pm
  cobertura  q = (Wb* − Wb)/ρ ≥ 0;   precio justo → Wb = Wm (seguro completo)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _u(R, w):
    w = np.asarray(w, float)
    return np.log(w) if abs(R) < 1e-9 else w ** R / R


def _inv(R, u):
    return np.exp(u) if abs(R) < 1e-9 else (R * np.asarray(u, float)) ** (1 / R)


def _rho(p):
    return p["pm"] * (1 + p["lam"])


def _V(p, b, m):
    return (1 - p["pm"]) * _u(p["R"], b) + p["pm"] * _u(p["R"], m)


def _optimo(p):
    """(Wb, Wm, cobertura q)."""
    rho, W, L = _rho(p), p["W"], p["L"]
    k = ((1 - p["pm"]) * rho / (p["pm"] * (1 - rho))) ** (1 / (1 - p["R"]))      # Wb/Wm en el óptimo
    ingreso = (1 - rho) * W + rho * (W - L)
    m = ingreso / ((1 - rho) * k + rho)
    q = (W - k * m) / rho
    if q <= 0:
        return W, W - L, 0.0
    return k * m, m, q


def _resultados(p):
    b, m, q = _optimo(p)
    R, W, L = p["R"], p["W"], p["L"]
    ce = lambda v: float(_inv(R, v))
    return {"cobertura contratada": q, "cobertura como % de la pérdida": 100 * q / L, "prima pagada": _rho(p) * q,
            "riqueza sin siniestro Wb": b, "riqueza con siniestro Wm": m,
            "equivalente cierto sin seguro": ce(_V(p, W, W - L)), "equivalente cierto con seguro": ce(_V(p, b, m)),
            "prima máxima por un seguro completo": W - ce(_V(p, W, W - L)), "prima justa del seguro completo": p["pm"] * L}


def _curvas(p):
    W, L, rho, R, pm = p["W"], p["L"], _rho(p), p["R"], p["pm"]
    b, m, q = _optimo(p)
    lo, hi = W - 1.6 * L, W + 0.5 * L
    x = np.linspace(max(lo, 0.02 * W), hi, 300)

    def recta(r):
        y = (W - L) + (1 - r) / r * (W - x)
        return np.where((y >= lo) & (y <= hi), y, np.nan)
    nivel = (float(_V(p, b, m)) - (1 - pm) * _u(R, x)) / pm
    with np.errstate(all="ignore"):
        y = _inv(R, nivel) if abs(R) < 1e-9 else np.where(R * nivel > 0, np.abs(R * nivel) ** (1 / R), np.nan)
    y = np.where((y >= lo) & (y <= hi), y, np.nan)
    lineas = {"recta de certidumbre": (x, np.where(x >= lo, x, np.nan), config.GRIS), "a precio justo ($I$)": (x, recta(pm), config.VERDE),
              "curva de indiferencia": (x, y, config.AZUL2)}
    if p["lam"] > 1e-9:
        lineas["al precio que se cobra ($I'$)"] = (x, recta(rho), config.ROJO)
    return {"lineas": lineas, "puntos": [(W, W - L, "sin seguro")] if q > 1e-9 else [], "equilibrio": (b, m),
            "anotacion": f"cobertura: {q:.2f} de {L:.0f} ({100 * q / L:.0f} %)\nprima: {rho * q:.2f}; por dólar {rho:.3f} (justo {pm:.3f})"}


def _ecuaciones_calibradas(p):
    b, m, q = _optimo(p)
    rho = _rho(p)
    return [f"$p_b = {1 - rho:.3f}, \\quad p_m = {rho:.3f}$",
            f"${1 - rho:.3f}\\,W_b + {rho:.3f}\\,W_m = {(1 - rho) * p['W'] + rho * (p['W'] - p['L']):.2f}$",
            f"$(W_b, W_m) = ({b:.2f},\\ {m:.2f}), \\quad q = {q:.2f}$"]


# Ejemplo 18.5 de Nicholson, en miles de dólares: riqueza 100, robo de 20 con probabilidad 0,25, utilidad logarítmica, precio justo.
_P0 = {"W": 100.0, "L": 20.0, "pm": 0.25, "lam": 0.0, "R": 0.0}


def _v_nicholson():
    """Las cifras del ejemplo 18.5: 11,45714 sin seguro; 95.000 y 11,46163 con el justo; 11,45953 y 11,46004 con las otras pólizas."""
    f = lambda b, m: float(_V(_P0, b, m))
    b, m, q = _optimo(_P0)
    cifras = [f(100e3, 80e3), f(b * 1e3, m * 1e3), f(94.8e3, 94.8e3), f(95.1e3, 94.1e3)]
    ok = np.allclose(cifras, [11.45714, 11.46163, 11.45953, 11.46004], atol=2e-5) and abs(b - 95) < 1e-9 and abs(m - 95) < 1e-9 and abs(q - 20) < 1e-9
    return ok, "utilidades: " + ", ".join(f"{c:.5f}" for c in cifras)


def _v_malla():
    """La cobertura es la mejor: búsqueda en malla de q en 200 casos, y nunca supera la pérdida."""
    rng, peor, fuera = np.random.default_rng(13), 0.0, 0
    for _ in range(200):
        p = {"W": rng.uniform(60, 150), "L": rng.uniform(5, 50), "pm": rng.uniform(.05, .4), "lam": rng.uniform(0, 1.4), "R": rng.choice([-3.0, -1.0, 0.0, 0.5])}
        b, m, q = _optimo(p)
        g = np.linspace(0, p["L"] * 1.2, 4001)
        rho = _rho(p)
        peor = max(peor, (_V(p, p["W"] - rho * g, p["W"] - p["L"] + (1 - rho) * g).max() - _V(p, b, m)) / abs(_V(p, b, m)))
        fuera += q > p["L"] + 1e-9
    return peor < 1e-12 and fuera == 0, f"ganancia relativa máxima de otra cobertura: {peor:.1e}; coberturas mayores que la pérdida: {fuera}"


def _v_justo():
    """A precio justo el seguro es completo con cualquier aversión; más caro, es parcial (ejercicio 2.24 de Jehle y Reny)."""
    plenos = [_optimo(dict(_P0, R=R, pm=q))[2] for R in (-3.0, -1.0, 0.0, 0.5) for q in (0.1, 0.25, 0.4)]
    parciales = [_optimo(dict(_P0, R=R, lam=0.1))[2] for R in (-3.0, -1.0, 0.0, 0.5)]
    return np.allclose(plenos, 20) and max(parciales) < 20 and np.all(np.diff(parciales) < 0), \
        f"justo: 20 siempre; con 10 % de recargo: {', '.join(f'{v:.1f}' for v in parciales)} de más a menos averso"


def _v_tms():
    """En el óptimo interior la TMS (por diferencias finitas) es igual a pb/pm."""
    p = dict(_P0, lam=0.05, R=-1.0)
    b, m, _q = _optimo(p)
    e = 1e-4
    tms = (_V(p, b + e, m) - _V(p, b - e, m)) / (_V(p, b, m + e) - _V(p, b, m - e))
    return abs(tms - (1 - _rho(p)) / _rho(p)) < 1e-5, f"TMS = {tms:.5f} = pb/pm = {(1 - _rho(p)) / _rho(p):.5f}"


MODELO = Modelo(
    id="u29", nivel=7, nombre="Demanda de seguro: riqueza con siniestro y sin él",
    xlabel="Riqueza si no hay siniestro ($W_b$)", ylabel="Riqueza si hay siniestro ($W_m$)",
    parametros=[
        Parametro("W", _P0["W"], 60, 150, 5, "Riqueza sin siniestro", grupo="riesgo", unidad="miles de $",
                  definicion="lo que se tiene si no pasa nada y no hay seguro"),
        Parametro("L", _P0["L"], 5, 50, 1, "Pérdida si hay siniestro", grupo="riesgo", unidad="miles de $",
                  definicion="cuánto se pierde con el siniestro"),
        Parametro("pm", _P0["pm"], 0.05, 0.4, 0.05, "Probabilidad del siniestro", grupo="riesgo", unidad="probabilidad",
                  definicion="probabilidad de la época mala (1 − π)"),
        Parametro("lam", _P0["lam"], 0, 1.4, 0.02, "Recargo sobre la prima justa", grupo="seguro", unidad="fracción",
                  definicion="cuánto más cara es la prima que la actuarialmente justa; con 0 es justa"),
        Parametro("R", _P0["R"], -3, 0.5, 0.5, "Exponente de la utilidad (R)", grupo="preferencias",
                  definicion="cuanto menor, más averso al riesgo; 0 es el logaritmo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto seguro compra alguien que teme al riesgo, y qué pasa si la prima es más cara que el riesgo que cubre?",
        contexto="Arrow y Debreu trataron la riqueza en cada situación futura como un bien distinto. Así, asegurarse es comprar riqueza "
                 "para cuando las cosas salen mal, y la elección se dibuja con una recta de presupuesto y curvas de indiferencia.",
        autores="Arrow (1953), Debreu (1959); exposición de Nicholson.",
        supuestos=["Dos situaciones: con siniestro y sin él; la probabilidad es conocida e igual para la aseguradora y el asegurado.",
                   "La utilidad no depende de la situación, solo de la riqueza.",
                   "Se puede comprar cualquier cobertura a un precio fijo por dólar, no venderla.",
                   "El asegurado no puede influir en la probabilidad."],
        variables=[("W_b, W_m", "riqueza en cada situación — endógenas"), ("W, L, π", "riqueza, pérdida y probabilidad de que no haya siniestro — exógenas"),
                   ("p_b, p_m", "precios de un dólar en cada situación — exógenos"), ("R", "aversión al riesgo — exógena")],
        ecuaciones=[Ecuacion("V(W_b, W_m) = \\pi\\,\\frac{W_b^R}{R} + (1-\\pi)\\,\\frac{W_m^R}{R}", "utilidad esperada",
                             "la riqueza de cada situación pesa por su probabilidad",
                             Fuente(794, "550", 568, "En este caso, la función de utilidad constante muestra una aversión relativa al riesgo"), "(18.63)", relacion="literal"),
                    Ecuacion("p_b W_b + p_m W_m = p_b W_b^* + p_m W_m^*", "restricción presupuestaria",
                             "se cambia riqueza de una situación por riqueza de la otra",
                             Fuente(794, "549", 567, "ción presupuestaria en términos de los precios del bien contingente"), "(18.57)", relacion="algebra",
                             pasos="la (18.57) imprime p_b donde va p_m y W_m donde va W_b; con cada precio junto a su riqueza, como en la (18.58), que es la misma "
                                   "igualdad con cifras, queda esta"),
                    Ecuacion("\\frac{\\pi\\,U'(W_b)}{(1-\\pi)\\,U'(W_m)} = \\frac{p_b}{p_m}", "elección óptima",
                             "la relación de sustitución es la relación de precios",
                             Fuente(794, "547", 565, "puestaria exige que este individuo haga que la TMS"), "(18.53)", relacion="literal"),
                    Ecuacion("p_b = \\pi, \\; p_m = 1 - \\pi \\;\\Rightarrow\\; W_b = W_m", "precio justo: seguro completo",
                             "si el precio es la probabilidad, se elige la misma riqueza pase lo que pase",
                             Fuente(794, "547", 565, "Dado el supuesto de que los mercados de títulos contingentes son justos"), "(18.54)", relacion="literal"),
                    Ecuacion("\\frac{W_b}{W_m} = \\left(\\frac{\\pi\\,p_m}{(1-\\pi)\\,p_b}\\right)^{1/(1-R)}", "cuánto se expone",
                             "con prima cara, W_b queda por encima de W_m; menos si se es más averso",
                             Fuente(794, "547", 565, "puestaria exige que este individuo haga que la TMS"), "(18.53)", relacion="algebra",
                             pasos="en (18.53) se pone U'(W) = W^{R−1}, de (18.63), y se despeja el cociente W_b/W_m")],
        derivacion=["W_b = W - \\rho\\,q, \\qquad W_m = W - L + (1-\\rho)\\,q",
                    "\\Rightarrow \\; (1-\\rho)\\,W_b + \\rho\\,W_m = (1-\\rho)\\,W + \\rho\\,(W-L) \\quad (p_b = 1-\\rho,\\; p_m = \\rho)",
                    "\\frac{\\pi\\,W_b^{R-1}}{(1-\\pi)\\,W_m^{R-1}} = \\frac{1-\\rho}{\\rho}",
                    "\\rho = 1-\\pi \\;\\Rightarrow\\; W_b = W_m, \\; q = L",
                    "\\rho > 1-\\pi \\;\\Rightarrow\\; W_b > W_m, \\; q < L"],
        intuicion="A precio justo, asegurarse no cuesta nada en promedio y quita todo el riesgo: se compra el seguro completo, cualquiera "
                  "sea la aversión. Si la prima lleva recargo, quitar el último poco de riesgo cuesta más de lo que vale, y se deja una "
                  "parte sin cubrir.",
        equilibrio="El punto donde la curva de indiferencia toca la recta de precios. A precio justo está sobre la recta de certidumbre; con "
                   "recargo, por debajo. Si el recargo es muy alto se queda en la dotación, sin seguro.",
        limitaciones=["Una aseguradora real no ofrece cualquier cobertura: hay deducibles y topes.",
                      "Si el asegurado sabe más que la aseguradora de su riesgo hay selección adversa; si puede influir en él, riesgo moral.",
                      "Aversión relativa constante; la base es la del ejemplo 18.5 de la obra y no son datos."],
        evolucion="La prima que se paga de más es la prima de riesgo (u28). Con riesgos ocultos, selección adversa (u24); con conducta "
                  "oculta, riesgo moral (u27).",
        fuentes=[Fuente(794, "549", 567, "Un contrato de seguro justo per", "ejemplo 18.5: el seguro de automóvil"),
                 Fuente(1654, "122", 139, "of insurance, ρ, exceeds the probability of incurring an accident", "con prima mayor que la probabilidad, seguro parcial")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "548", 566, "La línea I representa la restricción presupuestaria del individuo para los títulos de riqueza", "el mapa de estados"),
                                "FIGURA 18.2", "W_b en el horizontal y W_m en el vertical",
                                "la recta de certidumbre, la recta justa I, la recta I' cuando el seguro es más caro y la curva de indiferencia que toca "
                                "la recta vigente; las dos rectas salen de la dotación sin seguro")],
    ),
    escenarios=[
        Escenario("recargo", "la prima cuesta un 4 % más que la justa (5.200 por 20.000)", {"lam": 0.04},
                  "Con el seguro a 0,26 por dólar ya no se cubre todo: se deja una parte de la pérdida sin asegurar y la riqueza sin siniestro queda por encima.",
                  cadena=["↑ precio del seguro", "I' más tendida que I", "tangencia bajo la recta de certidumbre", "W_b > W_m", "↓ cobertura"],
                  fuente=Fuente(794, "548", 566, "porque asegurar la riqueza en una época mala es sumamente caro")),
        Escenario("recargo_averso", "el mismo recargo, para alguien más averso al riesgo", {"lam": 0.04, "R": -3.0},
                  "Con curvas de indiferencia más cerradas la tangencia queda cerca de la recta de certidumbre: el recargo le quita poca cobertura.",
                  cadena=["R muy negativo", "curvas muy pronunciadas", "tolera poca diferencia entre W_b y W_m", "cobertura casi completa"],
                  fuente=Fuente(794, "550", 568, "Un individuo que siente una gran aversión al riesgo tendrá un valor negativo")),
    ],
    verificaciones=[
        Verificacion("las cifras del ejemplo 18.5 de Nicholson", _v_nicholson),
        Verificacion("la cobertura es la mejor (malla, 200 casos)", _v_malla),
        Verificacion("precio justo: seguro completo; caro: parcial", _v_justo),
        Verificacion("TMS = razón de precios en el óptimo", _v_tms),
    ],
)
