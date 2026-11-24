"""simuladores/micro/modelos/nivel_12/u44_preferencias_sociales.py — aversión a la inequidad: ultimátum y bien público (sección XII).

Bowles, capítulo 3: U_i = π_i − δ·max(π_j − π_i, 0) − α·max(π_i − π_j, 0)  (3.3), la utilidad de Fehr y Schmidt.
  bien público de dos    π_i = Y − c_i + m(c_1 + c_2), m < 1 < 2m, con c = Y (cooperar) o c = 0 (desertar)
  cooperar si el otro coopera   α > (a − b)/(a − d) = 1 − m
  creencia límite               p* = (α − (1 − m))/(α + δ): con p < p* de que el otro deserte, cooperar es lo mejor
  ultimátum                     se rechaza toda oferta menor que δ/(1 + 2δ)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _fs(p, yo, otro):
    return yo - p["delta"] * np.maximum(otro - yo, 0) - p["alfa"] * np.maximum(yo - otro, 0)


def _pagos(p):
    """Pagos materiales del jugador de las filas: a (deserta, el otro coopera), b (cooperan), c (desertan), d (coopera solo)."""
    Y, m = p["Y"], p["m"]
    return Y + m * Y, 2 * m * Y, Y, m * Y


def _utilidades(p):
    a, b, c, d = _pagos(p)
    return a - p["alfa"] * (a - d), b, c, d - p["delta"] * (a - d)


def _limite(p):
    """p*: probabilidad de que el otro deserte hasta la que conviene cooperar (0 si desertar domina)."""
    s = p["alfa"] + p["delta"]
    return max(0.0, (p["alfa"] - (1 - p["m"])) / s) if s > 1e-12 else 0.0


def _umbral(p):
    return p["delta"] / (1 + 2 * p["delta"])


def _oferta(p):
    return 0.5 if p["alfa"] > 0.5 else _umbral(p)


def _resultados(p):
    ua, ub, uc, ud = _utilidades(p)
    return {"creencia límite p*": _limite(p), "α mínimo para cooperar con quien coopera": 1 - p["m"],
            "utilidad si los dos cooperan": ub, "utilidad si los dos desertan": uc, "utilidad de desertar frente a un cooperador": float(ua),
            "utilidad de cooperar frente a un desertor": float(ud), "ultimátum: menor oferta aceptada": _umbral(p), "ultimátum: oferta de quien propone": _oferta(p)}


def _curvas(p):
    x = np.linspace(0, 1, 101)
    a, b, c, d = _pagos(p)
    ua, ub, uc, ud = _utilidades(p)
    ps = _limite(p)
    res = {"lineas": {"cooperar": (x, (1 - x) * ub + x * ud, config.VERDE), "desertar": (x, (1 - x) * ua + x * uc, config.ROJO),
                      "cooperar, solo interés propio": (x, (1 - x) * b + x * d, config.AZUL2), "desertar, solo interés propio": (x, (1 - x) * a + x * c, config.GRIS)},
           "anotacion": (f"cooperar conviene si p < {ps:.3f}" if ps > 0 else "desertar domina: dilema del prisionero") + f"\nultimátum: se rechaza menos de {_umbral(p):.3f}"}
    if ps > 0:
        res["equilibrio"] = (ps, (1 - ps) * ub + ps * ud)
    return res


def _ecuaciones_calibradas(p):
    ua, ub, uc, ud = _utilidades(p)
    return [f"$U_i = \\pi_i - {p['delta']:.2f}\\,\\max(\\pi_j - \\pi_i, 0) - {p['alfa']:.2f}\\,\\max(\\pi_i - \\pi_j, 0)$",
            f"$U(C,C) = {ub:.2f}, \\; U(D,C) = {ua:.2f}, \\; U(D,D) = {uc:.2f}, \\; U(C,D) = {ud:.2f}$",
            f"$p^* = \\frac{{{p['alfa']:.2f} - {1 - p['m']:.2f}}}{{{p['alfa']:.2f} + {p['delta']:.2f}}}, \\quad \\frac{{\\delta}}{{1 + 2\\delta}} = {_umbral(p):.3f}$"]


_P0 = {"alfa": 0.6, "delta": 1.0, "m": 0.6, "Y": 10.0}


def _v_bowles():
    """Cifras de la obra: con δ = 1/2 se rechaza menos de 0,25 y se está justo dispuesto a pagar 0,1 para quitarle 0,3 al otro."""
    p = dict(_P0, delta=0.5)
    pagar = float(_fs(p, 0.3, 0.3) - _fs(p, 0.4, 0.6))
    s = np.linspace(0, 0.5, 50001)
    u = s[np.argmax(_fs(p, s, 1 - s) >= -1e-12)]
    return abs(u - .25) < 1e-4 and abs(pagar) < 1e-12 and abs(_umbral(p) - .25) < 1e-12, f"umbral por malla {u:.4f}; ganancia de pagar 0,1 con δ = 1/2: {pagar:.1e}"


def _v_dilema():
    """La condición α > (a−b)/(a−d) de la obra, con los pagos del bien público, es α > 1 − m; y (a−b)/(a−d) < 1."""
    ok = True
    for m in np.linspace(.51, .99, 49):
        a, b, c, d = _pagos(dict(_P0, m=m))
        ok = ok and a > b > c > d and abs((a - b) / (a - d) - (1 - m)) < 1e-9
    return ok, "a > b > c > d y (a−b)/(a−d) = 1 − m para 49 valores de m"


def _v_limite():
    """p* por comparación directa de utilidades esperadas (pagos del juego metidos en 3.3), en 300 casos."""
    rng, peor = np.random.default_rng(3), 0.0
    for _ in range(300):
        p = {"alfa": rng.uniform(0, 1), "delta": rng.uniform(0, 3), "m": rng.uniform(.51, .95), "Y": rng.uniform(5, 20)}

        def u(yo, otro):
            s = p["m"] * (yo + otro)
            return float(_fs(p, p["Y"] - yo + s, p["Y"] - otro + s))
        Y = p["Y"]
        g = [(u(Y, Y) - u(0, Y)), (u(Y, 0) - u(0, 0))]                    # ventaja de cooperar si el otro coopera y si deserta
        directo = max(0.0, g[0] / (g[0] - g[1]))
        peor = max(peor, abs(directo - _limite(p)))
    return peor < 1e-9, f"error máximo {peor:.1e} en 300 casos"


def _v_signos():
    """Los dos signos que da la obra: p* crece con α y decrece con δ."""
    al = [_limite(dict(_P0, alfa=float(v))) for v in np.linspace(.45, 1, 20)]
    de = [_limite(dict(_P0, delta=float(v))) for v in np.linspace(.6, 3, 20)]
    return bool(np.all(np.diff(al) > 0) and np.all(np.diff(de) < 0)), f"p* sube de {al[0]:.3f} a {al[-1]:.3f} con α y baja de {de[0]:.3f} a {de[-1]:.3f} con δ"


def _v_reparto():
    """El reparto preferido de una unidad: la mitad si α > 1/2 y todo para sí si α < 1/2 (malla)."""
    x = np.linspace(0, 1, 10001)
    r = [float(x[np.argmax(_fs(dict(_P0, alfa=a), x, 1 - x))]) for a in (0.2, 0.45, 0.55, 0.9)]
    return r == [1.0, 1.0, 0.5, 0.5], f"con α = 0,20, 0,45, 0,55 y 0,90 se queda con {r}"


MODELO = Modelo(
    id="u44", nivel=12, nombre="Preferencias sociales: aversión a la inequidad y cooperación",
    xlabel="Probabilidad de que el otro deserte ($p$)", ylabel="Utilidad esperada",
    parametros=[
        Parametro("alfa", _P0["alfa"], 0, 1, 0.05, "Aversión a tener más (α)", grupo="preferencias", unidad="peso",
                  definicion="cuánto molesta cada unidad de diferencia a favor propio; la obra la acota entre 0 y 1 y no mayor que δ"),
        Parametro("delta", _P0["delta"], 0, 3, 0.1, "Aversión a tener menos (δ)", grupo="preferencias", unidad="peso",
                  definicion="cuánto molesta cada unidad de diferencia en contra; puede pasar de 1"),
        Parametro("m", _P0["m"], 0.55, 0.95, 0.05, "Rendimiento del bien público (m)", grupo="juego", unidad="por unidad aportada",
                  definicion="lo que cada persona recibe por cada unidad que aporta cualquiera de las dos"),
        Parametro("Y", _P0["Y"], 5, 20, 1, "Dotación (Y)", grupo="juego", unidad="unidades",
                  definicion="lo que tiene cada persona y puede aportar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué muchas personas rechazan dinero en el ultimátum y cooperan en un dilema donde desertar paga más?",
        contexto="En los experimentos, las ofertas bajas del ultimátum se rechazan y las aportaciones a un bien público empiezan por la mitad de la dotación. Fehr y "
                 "Schmidt (1999) lo explicaron con una utilidad en la que también importan las diferencias.",
        autores="Fehr y Schmidt (1999); exposición de Bowles.",
        supuestos=["A cada persona le importa su pago y la diferencia con el del otro.", "Tener menos molesta al menos tanto como tener más: δ ≥ α.",
                   "Bien público de dos personas que aportan toda su dotación o nada, a la vez y una sola vez.", "Cada una tiene una creencia p sobre si la otra deserta."],
        variables=[("p*", "creencia límite — endógena"), ("menor oferta aceptada", "en el ultimátum — endógena"), ("α, δ", "aversiones a la inequidad — exógenas"),
                   ("m, Y", "rendimiento del bien público y dotación — exógenos")],
        ecuaciones=[Ecuacion("U_i = \\pi_i - \\delta\\,\\max(\\pi_j - \\pi_i, 0) - \\alpha\\,\\max(\\pi_i - \\pi_j, 0)", "utilidad con aversión a la inequidad",
                             "el pago propio, menos lo que molesta quedar por debajo y lo que molesta quedar por encima",
                             Fuente(358, "35", 165, "He aquí una función de utilidad (propuesta por Fehr y Schmidt)"), "(3.3)", relacion="literal", notacion="δᵢ → δ; αᵢ → α"),
                    Ecuacion("\\pi_i = Y - c_i + m\\,(c_1 + c_2), \\quad m < 1 < 2m", "bien público de dos personas", "aportar cuesta más de lo que devuelve a uno, y menos de lo que da a los dos",
                             Fuente(358, "31", 161, "describe un Juego del Bien Público si m <1 <mn"), "s. n.", relacion="algebra", pasos="el juego de la obra con n = 2; la dotación «y» del pago es la misma Y de la elección"),
                    Ecuacion("\\alpha > \\frac{a - b}{a - d} = 1 - m", "cooperar con quien coopera", "la culpa de aprovecharse pesa más que lo que se gana",
                             Fuente(358, "36", 166, "la desigualdad ventajosa sea suficientemente grande"), "s. n.", relacion="algebra",
                             pasos="la condición es la de la obra; con a = Y + mY, b = 2mY y d = mY queda (Y − mY)/Y = 1 − m"),
                    Ecuacion("p^* = \\frac{\\alpha - (1 - m)}{\\alpha + \\delta}", "creencia límite", "si se cree que el otro desertará con menos probabilidad, cooperar es lo mejor",
                             Fuente(358, "36", 166, "su mejor respuesta es cooperar"), "s. n.", relacion="algebra",
                             pasos="de la tabla 3.3: (1−p)b + p[d − δ(a−d)] = (1−p)[a − α(a−d)] + p·c; se despeja p y se ponen a, b, c y d del bien público"),
                    Ecuacion("s - \\delta\\,(1 - 2s) \\geq 0 \\;\\Longleftrightarrow\\; s \\geq \\frac{\\delta}{1 + 2\\delta}", "menor oferta aceptada", "con δ = 1/2 se rechaza menos de 0,25",
                             Fuente(358, "35", 165, "rechazaría una oferta de menos de 0.25"), "s. n.", relacion="algebra",
                             pasos="en (3.3), π_i = s y π_j = 1 − s con s < 1/2; rechazar deja a los dos en cero; con δ = 1/2 da el 0,25 de la obra")],
        derivacion=["U(C,C) = b, \\quad U(D,C) = a - \\alpha(a - d), \\quad U(D,D) = c, \\quad U(C,D) = d - \\delta(a - d)",
                    "U(C,C) > U(D,C) \\;\\Longleftrightarrow\\; \\alpha > \\frac{a-b}{a-d}",
                    "(1-p)\\,[b - a + \\alpha(a-d)] = p\\,[c - d + \\delta(a-d)] \\;\\Rightarrow\\; p^* = \\frac{b - a + \\alpha(a-d)}{b - a + c - d + (\\alpha + \\delta)(a-d)}",
                    "a - d = Y, \\quad a - b = c - d = (1-m)Y \\;\\Rightarrow\\; p^* = \\frac{\\alpha - (1-m)}{\\alpha + \\delta}"],
        intuicion="A quien le molesta aprovecharse le conviene cooperar, pero solo si confía en que el otro también lo hará, porque le molesta aún más que se aprovechen de "
                  "él. El dilema del prisionero se vuelve un juego de confianza, y el mismo rechazo a quedar por debajo explica que se tiren ofertas injustas.",
        equilibrio="Con α > 1 − m hay dos equilibrios: cooperan los dos o desertan los dos, y p* separa las creencias que llevan a cada uno. Con α menor, desertar es la "
                   "mejor respuesta siempre.",
        limitaciones=["Solo importan los resultados, no las intenciones del otro.", "Dos personas iguales y una sola vez; con más personas la comparación es con cada una.",
                      "Las dos aversiones cambian de una situación a otra en los experimentos.",
                      "Si se fija δ menor que α se sale del supuesto de la obra.",
                      "Calibración ilustrativa: α, δ, m e Y no son datos; lo que se enseña (los signos y las condiciones) no depende de ellos."],
        evolucion="Sin aversión a la inequidad queda el juego 2×2 (u21) y el polizón del bien público (u33). Con la posibilidad de contraofertas el reparto es una "
                  "negociación (u22).",
        fuentes=[Fuente(358, "35", 165, "su aversión a la diferencia de pagos, con diferencias desventajosas", "la función de utilidad y sus límites"),
                 Fuente(358, "25", 155, "un cuarto o menores son rechazadas con una", "lo que se observa en el ultimátum"),
                 Fuente(358, "31", 161, "contribuciones promedian alrededor de la mitad de la dotación", "lo que se observa en el bien público")],
        graficos=[FuenteGrafica("deriva", Fuente(358, "36", 166, "Los pagos de utilidad para el jugador", "los pagos de utilidad de la tabla 3.3"),
                                "TABLA 3.3", "probabilidad de que el otro deserte en el horizontal y utilidad esperada en el vertical",
                                "las rectas de utilidad esperada de cooperar y desertar con los pagos de la tabla 3.3, con aversión y sin ella; son las rectas de ganancia esperada de la figura 1.4 de la misma obra",
                                busqueda=[358, 263, 8533, 637, 613])],
    ),
    escenarios=[
        Escenario("interes_propio", "solo importa el pago propio (α = δ = 0)", {"alfa": 0.0, "delta": 0.0},
                  "Desertar paga más haga lo que haga el otro y cualquier oferta se acepta: es la predicción que los experimentos contradicen.",
                  cadena=["α = δ = 0", "U = pago propio", "desertar domina", "p* = 0", "se acepta cualquier oferta"],
                  fuente=Fuente(358, "31", 161, "La predicción del axioma del interés propio")),
        Escenario("mas_culpa", "molesta más tener ventaja (α = 0,9)", {"alfa": 0.9},
                  "Aprovecharse de quien coopera da menos utilidad: la creencia límite sube y hacen falta menos garantías para cooperar.",
                  cadena=["↑α", "↓ utilidad de desertar frente a un cooperador", "↑p*", "la cooperación aguanta más desconfianza"],
                  fuente=Fuente(358, "36", 166, "desutilidad de la inequidad ventajosa aumenta la cuenca de atracción del equilibrio de")),
        Escenario("mas_envidia", "molesta más tener desventaja (δ = 2,5)", {"delta": 2.5},
                  "Que se aprovechen de uno duele más: la creencia límite baja y se coopera solo con mucha confianza. En el ultimátum se rechazan ofertas más altas.",
                  cadena=["↑δ", "↓ utilidad de cooperar frente a un desertor", "↓p*", "↑ menor oferta aceptada"],
                  fuente=Fuente(358, "36", 166, "mientras que incrementar la inutilidad desigual desventajosa")),
    ],
    verificaciones=[
        Verificacion("las cifras de Bowles: 0,25 y pagar 0,1", _v_bowles),
        Verificacion("la condición de la obra con los pagos del bien público", _v_dilema),
        Verificacion("la creencia límite por comparación directa", _v_limite),
        Verificacion("los signos de p* respecto de α y δ", _v_signos),
        Verificacion("el reparto preferido (malla)", _v_reparto),
    ],
)
