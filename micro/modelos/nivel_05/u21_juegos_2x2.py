"""simuladores/micro/modelos/nivel_05/u21_juegos_2x2.py — juegos de dos jugadores y dos estrategias (sección V).

Pagos del jugador 1 (Arriba/Abajo) con la notación de Gibbons, figura 1.3.8: x, y arriba; z, w abajo. Los del jugador 2
(Izquierda/Derecha): a, b arriba; c, d abajo. r = prob. de Arriba, q = prob. de Izquierda.
  r*(q):  Arriba si q·x + (1−q)·y > q·z + (1−q)·w   →   corte q' = (w − y)/(x − z + w − y)
  q*(r):  Izquierda si r·a + (1−r)·c > r·b + (1−r)·d   →   corte r' = (d − c)/(a − b + d − c)
Un equilibrio de Nash es un cruce de las dos correspondencias. Reúne estrategia dominante, Nash en puras y mixtas, dilema
del prisionero, coordinación y suma cero.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_EPS = 1e-12


def _corte(gana1, gana0):
    """(tipo, corte) de la mejor respuesta de quien gana `gana1` con su primera estrategia si la otra prob. es 1 y
    `gana0` si es 0: «siempre», «nunca», «sube» (caso iii), «baja» (caso iv) o «igual» (indiferente siempre)."""
    if abs(gana1) < _EPS and abs(gana0) < _EPS:
        return "igual", 0.5
    if gana1 > _EPS and gana0 > _EPS:
        return "siempre", 0.0
    if gana1 < -_EPS and gana0 < -_EPS:
        return "nunca", 1.0
    corte = gana0 / (gana0 - gana1)
    return ("sube" if gana1 > gana0 else "baja"), min(1.0, max(0.0, corte))


def _cortes(p):
    return _corte(p["x"] - p["z"], p["y"] - p["w"]), _corte(p["a"] - p["b"], p["c"] - p["d"])


def _puras(p):
    """[(q, r)] de los equilibrios de Nash en estrategias puras."""
    salida = []
    for r in (1, 0):
        for q in (1, 0):
            u1 = (p["x"] if r else p["z"]) if q else (p["y"] if r else p["w"])
            o1 = (p["z"] if r else p["x"]) if q else (p["w"] if r else p["y"])
            u2 = (p["a"] if q else p["b"]) if r else (p["c"] if q else p["d"])
            o2 = (p["b"] if q else p["a"]) if r else (p["d"] if q else p["c"])
            if u1 >= o1 - _EPS and u2 >= o2 - _EPS:
                salida.append((float(q), float(r)))
    return salida


def _mixto(p):
    """(q', r') si hay un equilibrio en que los dos mezclan; None si no."""
    (t1, q), (t2, r) = _cortes(p)
    if t1 in ("sube", "baja") and t2 in ("sube", "baja") and _EPS < q < 1 - _EPS and _EPS < r < 1 - _EPS:
        return q, r
    return None


def _pagos(p, q, r):
    v1 = r * (q * p["x"] + (1 - q) * p["y"]) + (1 - r) * (q * p["z"] + (1 - q) * p["w"])
    v2 = q * (r * p["a"] + (1 - r) * p["c"]) + (1 - q) * (r * p["b"] + (1 - r) * p["d"])
    return v1, v2


def _marcado(p):
    """El equilibrio que se marca: el mixto si lo hay; si no, el primero en puras (existe siempre uno de los dos)."""
    return _mixto(p) or _puras(p)[0]


def _resultados(p):
    q, r = _marcado(p)
    v1, v2 = _pagos(p, q, r)
    celdas = [(p["x"], p["a"]), (p["y"], p["b"]), (p["z"], p["c"]), (p["w"], p["d"])]
    (t1, _), (t2, _) = _cortes(p)
    return {"equilibrios en estrategias puras": float(len(_puras(p))), "equilibrios en que los dos mezclan": float(_mixto(p) is not None),
            "q del equilibrio marcado (prob. de Izquierda)": q, "r del equilibrio marcado (prob. de Arriba)": r,
            "pago esperado del jugador 1": v1, "pago esperado del jugador 2": v2,
            "jugadores con estrategia estrictamente dominante": float((t1 in ("siempre", "nunca")) + (t2 in ("siempre", "nunca"))),
            "mejora que otra celda daría a los dos a la vez": max(0.0, max(min(u - v1, v - v2) for u, v in celdas))}


def _trazo(tipo, corte):
    """(prob. ajena, prob. propia) de la correspondencia de mejor respuesta, como una línea quebrada."""
    if tipo == "siempre":
        return [0, 1], [1, 1]
    if tipo == "nunca":
        return [0, 1], [0, 0]
    if tipo == "igual":                                  # cualquier mezcla es óptima: el borde del cuadrado entero
        return [0, 1, 1, 0, 0], [0, 0, 1, 1, 0]
    return ([0, corte, corte, 1], [0, 0, 1, 1]) if tipo == "sube" else ([0, corte, corte, 1], [1, 1, 0, 0])


def _curvas(p):
    (t1, qc), (t2, rc) = _cortes(p)
    x1, y1 = _trazo(t1, qc)
    x2, y2 = _trazo(t2, rc)
    mix, puras = _mixto(p), _puras(p)
    q, r = _marcado(p)
    v1, v2 = _pagos(p, q, r)
    nombres = {(1, 1): "(Arriba, Izquierda)", (0, 1): "(Arriba, Derecha)", (1, 0): "(Abajo, Izquierda)", (0, 0): "(Abajo, Derecha)"}
    que = f"{len(puras)} en puras" + (" y 1 mixto" if mix else "")
    return {"lineas": {"$r^*(q)$: mejor respuesta del jugador 1": (np.array(x1, float), np.array(y1, float), config.AZUL2),
                       "$q^*(r)$: mejor respuesta del jugador 2": (np.array(y2, float), np.array(x2, float), config.ROJO)},
            "puntos": [(a, b, nombres[(int(a), int(b))]) for a, b in puras[:3] if (a, b) != (q, r)],
            "equilibrio": (q, r),
            "anotacion": f"equilibrios de Nash: {que}\npagos en el marcado: {v1:.2f} y {v2:.2f}"}


def _ecuaciones_calibradas(p):
    (t1, qc), (t2, rc) = _cortes(p)
    f = lambda v: f"({v:.0f})" if v < 0 else f"{v:.0f}"
    q, r = _marcado(p)
    return [f"$E_1(\\mathrm{{Arriba}}) = {f(p['x'])}\\,q + {f(p['y'])}\\,(1-q), \\quad E_1(\\mathrm{{Abajo}}) = {f(p['z'])}\\,q + {f(p['w'])}\\,(1-q)$",
            f"$E_2(\\mathrm{{Izq}}) = {f(p['a'])}\\,r + {f(p['c'])}\\,(1-r), \\quad E_2(\\mathrm{{Der}}) = {f(p['b'])}\\,r + {f(p['d'])}\\,(1-r)$",
            f"$(q, r) = ({q:.3f},\\ {r:.3f})$"]


_P0 = {"x": 2.0, "y": 0.0, "z": 0.0, "w": 1.0, "a": 1.0, "b": 0.0, "c": 0.0, "d": 2.0}
_PRISIONERO = {"x": -1.0, "y": -9.0, "z": 0.0, "w": -6.0, "a": -1.0, "b": 0.0, "c": -9.0, "d": -6.0}
_MONEDAS = {"x": -1.0, "y": 1.0, "z": 1.0, "w": -1.0, "a": 1.0, "b": -1.0, "c": -1.0, "d": 1.0}


def _v_sexos():
    """El ejemplo resuelto de Gibbons: (q, r) = (1/3, 2/3) y los dos equilibrios en puras."""
    q, r = _mixto(_P0)
    ok = abs(q - 1 / 3) < 1e-12 and abs(r - 2 / 3) < 1e-12 and set(_puras(_P0)) == {(1.0, 1.0), (0.0, 0.0)}
    return ok, f"mixto en q = {q:.4f}, r = {r:.4f}; puras: {_puras(_P0)}"


def _v_prisionero():
    res = _resultados(_PRISIONERO)
    ok = _puras(_PRISIONERO) == [(0.0, 0.0)] and res["jugadores con estrategia estrictamente dominante"] == 2 \
        and res["pago esperado del jugador 1"] == -6 and res["mejora que otra celda daría a los dos a la vez"] == 5
    return ok, "único equilibrio (confesar, confesar) con −6 cada uno; callar los dos les daría 5 más"


def _v_suma_cero():
    """En pares y nones, el máximo del mínimo y el mínimo del máximo, por malla, coinciden con el pago del equilibrio."""
    m = np.linspace(0, 1, 1001)
    Q, R = np.meshgrid(m, m)
    V, W = _pagos(_MONEDAS, Q, R)
    maximin, minimax = V.min(axis=1).max(), V.max(axis=0).min()
    q, r = _mixto(_MONEDAS)
    ok = np.abs(V + W).max() < 1e-12 and abs(maximin - minimax) < 1e-9 and abs(maximin - _pagos(_MONEDAS, q, r)[0]) < 1e-9 \
        and (q, r) == (0.5, 0.5) and not _puras(_MONEDAS)
    return ok, f"maximin = {maximin:.4f}, minimax = {minimax:.4f}, equilibrio ({q}, {r})"


def _v_nash():
    """En 400 juegos al azar, ninguna mezcla de una malla mejora el pago de nadie en ninguno de los equilibrios hallados."""
    rng, peor, n = np.random.default_rng(1), 0.0, 0
    m = np.linspace(0, 1, 201)
    for _ in range(400):
        p = dict(zip("xyzwabcd", rng.integers(-9, 10, 8).astype(float)))
        for q, r in _puras(p) + ([_mixto(p)] if _mixto(p) else []):
            v1, v2 = _pagos(p, q, r)
            peor, n = max(peor, (_pagos(p, q, m)[0] - v1).max(), (_pagos(p, m, r)[1] - v2).max()), n + 1
    return peor < 1e-9, f"{n} equilibrios en 400 juegos: ganancia máxima de desviarse {peor:.1e}"


def _v_existencia():
    """Siempre hay equilibrio y, sin empates, los tres casos de Gibbons: 1 en puras, 1 mixto o 2 en puras y 1 mixto."""
    rng, casos = np.random.default_rng(2), set()
    for _ in range(2000):
        p = dict(zip("xyzwabcd", rng.uniform(-9, 9, 8)))
        casos.add((len(_puras(p)), int(_mixto(p) is not None)))
    return casos == {(1, 0), (0, 1), (2, 1)}, f"(puras, mixtos) hallados en 2000 juegos sin empates: {sorted(casos)}"


_G, _V = "pagos del jugador 1", "pagos del jugador 2"
MODELO = Modelo(
    id="u21", nivel=5, nombre="Juegos de dos por dos: dominancia y equilibrio de Nash en estrategias puras y mixtas",
    xlabel="Probabilidad de que el jugador 2 juegue Izquierda ($q$)", ylabel="Probabilidad de que el jugador 1 juegue Arriba ($r$)",
    parametros=[
        Parametro("x", _P0["x"], -9, 9, 1, "x: pago de 1 en (Arriba, Izquierda)", grupo=_G, unidad="utilidad",
                  definicion="lo que gana el jugador 1 si juega Arriba y el otro Izquierda"),
        Parametro("y", _P0["y"], -9, 9, 1, "y: pago de 1 en (Arriba, Derecha)", grupo=_G, unidad="utilidad",
                  definicion="lo que gana el jugador 1 si juega Arriba y el otro Derecha"),
        Parametro("z", _P0["z"], -9, 9, 1, "z: pago de 1 en (Abajo, Izquierda)", grupo=_G, unidad="utilidad",
                  definicion="lo que gana el jugador 1 si juega Abajo y el otro Izquierda"),
        Parametro("w", _P0["w"], -9, 9, 1, "w: pago de 1 en (Abajo, Derecha)", grupo=_G, unidad="utilidad",
                  definicion="lo que gana el jugador 1 si juega Abajo y el otro Derecha"),
        Parametro("a", _P0["a"], -9, 9, 1, "a: pago de 2 en (Arriba, Izquierda)", grupo=_V, unidad="utilidad",
                  definicion="lo que gana el jugador 2 si juega Izquierda y el otro Arriba"),
        Parametro("b", _P0["b"], -9, 9, 1, "b: pago de 2 en (Arriba, Derecha)", grupo=_V, unidad="utilidad",
                  definicion="lo que gana el jugador 2 si juega Derecha y el otro Arriba"),
        Parametro("c", _P0["c"], -9, 9, 1, "c: pago de 2 en (Abajo, Izquierda)", grupo=_V, unidad="utilidad",
                  definicion="lo que gana el jugador 2 si juega Izquierda y el otro Abajo"),
        Parametro("d", _P0["d"], -9, 9, 1, "d: pago de 2 en (Abajo, Derecha)", grupo=_V, unidad="utilidad",
                  definicion="lo que gana el jugador 2 si juega Derecha y el otro Abajo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si cada quien elige sin ver lo que elige el otro, ¿qué jugadas no da motivo a nadie para cambiar, y por "
                 "qué a veces todos acabarían mejor en otra?",
        contexto="Nash (1950) demostró que todo juego finito tiene al menos un equilibrio, quizá en estrategias mixtas. Con "
                 "dos jugadores y dos estrategias se puede ver: cada jugador es una línea y el equilibrio es donde se cruzan.",
        autores="Nash (1950); exposición de Gibbons (1992).",
        supuestos=["Dos jugadores y dos estrategias cada uno; se juega una vez y a la vez.",
                   "Los pagos son conocidos por los dos.",
                   "Cada uno maximiza su pago esperado.",
                   "Una estrategia mixta expresa la duda del rival sobre lo que el otro hará."],
        variables=[("q, r", "probabilidades con que 2 juega Izquierda y 1 juega Arriba — endógenas"),
                   ("x, y, z, w", "pagos del jugador 1 — exógenos"), ("a, b, c, d", "pagos del jugador 2 — exógenos")],
        ecuaciones=[Ecuacion("E_1 = r\\,[q\\,x + (1-q)\\,y] + (1-r)\\,[q\\,z + (1-q)\\,w]", "pago esperado del jugador 1",
                             "cada celda pesa por la probabilidad de que salga",
                             Fuente(500, "34", 24, "payoff from playing (r, 1 - r) when 2 plays (q, 1 - q) is"), "(1.3.1)", relacion="algebra",
                             pasos="en (1.3.1) se escriben los pagos generales x, y, z, w de la figura 1.3.8 (p. 41) en lugar de −1, 1, 1, −1, y se saca factor común r y 1 − r"),
                    Ecuacion("u_i(s_i^*, s_j^*) \\geq u_i(s_i, s_j^*) \\quad \\forall\\, s_i", "equilibrio de Nash",
                             "lo que hace cada uno es lo mejor que puede hacer dado lo que hace el otro",
                             Fuente(500, "29", 21, "By this definition, there is no Nash"), "(NE)", relacion="algebra",
                             pasos="la condición (NE) para n = 2 jugadores: las estrategias ajenas se reducen a la del único rival j"),
                    Ecuacion("q' = \\frac{w - y}{x - z + w - y}", "corte del jugador 1",
                             "la mezcla del rival que le deja igual jugar Arriba que Abajo; a un lado y otro prefiere una de las dos",
                             Fuente(500, "42", 28, "cases (iii) and (iv), neither Up nor Down is strictly domi"), "s. n.", relacion="literal"),
                    Ecuacion("r' = \\frac{d - c}{a - b + d - c}", "corte del jugador 2",
                             "la mezcla de 1 que deja indiferente a 2 entre Izquierda y Derecha",
                             Fuente(500, "43", 28, "Adding arbitrary payoffs for player 2 to Figure 1.3.8 and per"), "s. n.", relacion="algebra",
                             pasos="el mismo cálculo de q' con los pagos del jugador 2: r·a + (1−r)·c = r·b + (1−r)·d, y se despeja r")],
        derivacion=["q\\,x + (1-q)\\,y = q\\,z + (1-q)\\,w",
                    "q\\,(x - z) = (1-q)\\,(w - y)",
                    "q' = \\frac{w-y}{x - z + w - y}",
                    "x > z,\\; y > w \\;\\Rightarrow\\; r^*(q) = 1 \\;\\; \\forall\\, q \\quad (\\mathrm{Arriba\\ domina})",
                    "x > z,\\; y < w \\;\\Rightarrow\\; r^*(q) = 1 \\;\\mathrm{si}\\; q > q', \\quad r^*(q) = 0 \\;\\mathrm{si}\\; q < q'"],
        intuicion="Quien mezcla lo hace porque le da igual: sus dos estrategias rinden lo mismo. Y lo que lo deja indiferente "
                  "es la mezcla del rival, así que en el equilibrio mixto cada uno juega con las probabilidades que fijan los "
                  "pagos del otro.",
        equilibrio="Todo cruce de las dos correspondencias es un equilibrio de Nash. Hay tres resultados posibles sin empates: "
                   "uno en puras, uno mixto, o dos en puras y uno mixto. El que se marca es el mixto cuando existe.",
        limitaciones=["Si hay varios equilibrios, el modelo no dice cuál se jugará.",
                      "No hay tiempo ni repetición: la cooperación sostenida por el futuro no cabe en un juego de una vez.",
                      "Con un empate exacto entre pagos puede haber infinitos equilibrios; se muestran los de las esquinas.",
                      "Los pagos de la base son los de la batalla de los sexos que resuelve la obra; moverlos es otro juego."],
        evolucion="Con un continuo de estrategias es Cournot (u17) o Bertrand (u18); si uno mueve antes, Stackelberg (u19); "
                  "si el juego se repite, la colusión (u20).",
        fuentes=[Fuente(500, "40", 27, "consider the Battle of the Sexes from Section 1.1.C.", "la batalla de los sexos, resuelta"),
                 Fuente(500, "42", 28, "In case (i) Up strictly dominates Down for player 1, and in", "los cuatro casos de la mejor respuesta")],
        graficos=[FuenteGrafica("reproduce", Fuente(500, "41", 27, "As shown in Figure 1.3.7, the mixed strategies", "las dos correspondencias y sus tres cruces"),
                                "Figure 1.3.7", "q en el horizontal y r en el vertical, entre 0 y 1",
                                "r*(q) y q*(r) como líneas quebradas y sus cruces; en la obra Opera es Arriba e Izquierda, y Fight, Abajo y Derecha")],
    ),
    escenarios=[
        Escenario("prisionero", "el dilema del prisionero: callar o confesar", dict(_PRISIONERO),
                  "Confesar (Abajo, Derecha) es mejor haga lo que haga el otro: las dos respuestas son rectas planas, se cruzan en una esquina "
                  "y los dos acaban peor que si hubieran callado.",
                  cadena=["z > x y w > y", "Abajo domina a Arriba", "lo mismo para 2", "único cruce en (0, 0)", "−6 cada uno en vez de −1"],
                  fuente=Fuente(500, "4", 9, "Mum is less than the payoff to i from playing Fink.")),
        Escenario("monedas", "pares y nones: lo que gana uno lo pierde el otro", dict(_MONEDAS),
                  "No hay equilibrio en puras: siempre hay uno que querría cambiar. El único cruce es que cada cual juegue cara con probabilidad "
                  "1/2, y el pago esperado es cero para los dos.",
                  cadena=["pagos opuestos", "1 quiere que no coincidan y 2 que coincidan", "ninguna esquina es estable", "cruce en (1/2, 1/2)"],
                  fuente=Fuente(500, "39", 26, "dences r*{q) and q*{r) yields the (mixed-strategy) Nash equilib")),
        Escenario("coordinacion", "Mozart o Mahler: los dos prefieren lo mismo", {"x": 2.0, "y": 0.0, "z": 0.0, "w": 1.0, "a": 2.0, "b": 0.0, "c": 0.0, "d": 1.0},
                  "Los dos quieren ir juntos y prefieren Mozart, pero ir los dos a Mahler también es un equilibrio: cada uno iría solo si cambiara. "
                  "El modelo no descarta el equilibrio peor.",
                  cadena=["intereses comunes", "dos esquinas estables", "(Arriba, Izquierda) es mejor para los dos", "nadie se mueve solo de la otra"],
                  fuente=Fuente(601, "16", 32, "the notion of Nash equilibrium does not rule out a steady state in which")),
    ],
    verificaciones=[
        Verificacion("batalla de los sexos: los tres equilibrios de Gibbons", _v_sexos),
        Verificacion("dilema del prisionero: dominancia y equilibrio peor para los dos", _v_prisionero),
        Verificacion("suma cero: maximin = minimax = pago del equilibrio", _v_suma_cero),
        Verificacion("nadie gana desviándose (400 juegos, por malla)", _v_nash),
        Verificacion("existencia y los tres casos de Gibbons (2000 juegos)", _v_existencia),
    ],
)
