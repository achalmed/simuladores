"""simuladores/micro/modelos/nivel_01/u02_mercado_intervencion.py — mercado competitivo e intervención (sección I).

Demanda y oferta lineales que pasan por el equilibrio (P0, Q0) con elasticidades Ed < 0 y Es > 0 en ese punto:
  Q_D = Q0·[1 + Ed·(Pc/P0 − 1)],   Q_S = Q0·[1 + Es·(Pv/P0 − 1)],   Pc − Pv = t   (t > 0 impuesto, t < 0 subsidio)
  traslación a los compradores = Es/(Es − Ed)
`g` fija el precio del comprador g % por debajo (precio máximo) o por encima (precio mínimo) del que vaciaría el
mercado: se vende lo que quiera el lado corto. Reúne equilibrio, excedentes, incidencia, precios máximo y mínimo y
pérdida irrecuperable de eficiencia.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p, P):
    return np.maximum(0.0, p["Q0"] * (1 - p["Ed"] * (np.asarray(P, float) / p["P0"] - 1)))


def _oferta(p, P):
    return np.maximum(0.0, p["Q0"] * (1 + p["Es"] * (np.asarray(P, float) / p["P0"] - 1)))


def _inv_demanda(p, q):
    return p["P0"] * (1 + (1 - np.asarray(q, float) / p["Q0"]) / p["Ed"])


def _inv_oferta(p, q):
    """Costo marginal de la unidad q (nunca negativo: si la oferta corta el eje de cantidades, ahí es cero)."""
    return np.maximum(0.0, p["P0"] * (1 + (np.asarray(q, float) / p["Q0"] - 1) / p["Es"]))


def _equilibrio(p):
    """(Pc, Pv, Q, escasez): escasez > 0 es exceso de demanda y < 0 exceso de oferta."""
    pc0 = p["P0"] + p["t"] * p["Es"] / (p["Es"] + p["Ed"])            # Q_D(Pc) = Q_S(Pc − t)
    pc = pc0 * (1 + p["g"] / 100)
    pv = pc - p["t"]
    qd, qs = float(_demanda(p, pc)), float(_oferta(p, max(pv, 0.0)))
    return pc, pv, min(qd, qs), (qd - qs if abs(qd - qs) > 1e-9 else 0.0)


def _excedentes(p, pc, pv, Q):
    """(consumidor, productor): áreas exactas bajo la demanda y sobre el costo marginal hasta Q."""
    ec = (float(_inv_demanda(p, 0)) + float(_inv_demanda(p, Q))) / 2 * Q - pc * Q
    q0 = max(0.0, p["Q0"] * (1 - p["Es"]))                            # hasta aquí el costo marginal es cero
    tramo = max(0.0, Q - q0)
    base = float(_inv_oferta(p, 0)) if q0 == 0 else 0.0
    return ec, pv * Q - tramo * (base + float(_inv_oferta(p, Q))) / 2


def _resultados(p):
    pc, pv, Q, esc = _equilibrio(p)
    ec, ep = _excedentes(p, pc, pv, Q)
    ec0, ep0 = _excedentes(p, p["P0"], p["P0"], p["Q0"])
    return {"precio del comprador": pc, "precio del vendedor": pv, "cantidad vendida": Q,
            "escasez (+) o excedente (−)": esc, "excedente del consumidor": ec, "excedente del productor": ep,
            "recaudación (o gasto, −)": p["t"] * Q,
            "pérdida irrecuperable de eficiencia": ec0 + ep0 - ec - ep - p["t"] * Q,
            "parte del impuesto que paga el comprador": p["Es"] / (p["Es"] + p["Ed"])}


def _curvas(p):
    pc, pv, Q, esc = _equilibrio(p)
    q = np.linspace(0, 1.45 * p["Q0"], 240)
    alto = 2.2 * p["P0"]
    d, s = _inv_demanda(p, q), np.where(q >= p["Q0"] * (1 - p["Es"]), _inv_oferta(p, q), np.nan)
    d, s = np.where((d >= 0) & (d <= alto), d, np.nan), np.where(s <= alto, s, np.nan)
    lineas = {"demanda": (q, d, config.AZUL2), "oferta": (q, s, config.ROJO)}
    puntos = []
    if abs(p["t"]) > 1e-9:
        lineas["cuña entre los dos precios"] = (np.full(2, Q), np.array([pv, pc]), config.MORADO)
        puntos.append((Q, pv, "recibe el vendedor"))
    if abs(p["g"]) > 1e-9:
        lineas["precio controlado"] = (np.array([0.0, 1.45 * p["Q0"]]), np.array([pc, pc]), config.VERDE)
    if abs(p["t"]) + abs(p["g"]) > 1e-9:
        puntos.append((p["Q0"], p["P0"], "sin intervención"))
    r = _resultados(p)
    texto = "escasez" if esc > 1e-9 else "sobra"
    return {"lineas": lineas, "equilibrio": (Q, pc), "puntos": puntos,
            "anotacion": (f"$P_c = {pc:.2f}$,  $P_v = {pv:.2f}$,  $Q = {Q:.1f}$\n"
                          f"pérdida de eficiencia: {r['pérdida irrecuperable de eficiencia']:.2f}\n"
                          + (f"{texto}: {abs(esc):.1f}" if abs(esc) > 1e-6 else
                             f"el comprador soporta {100 * p['Es'] / (p['Es'] + p['Ed']):.0f} % del impuesto"))}


def _ecuaciones_calibradas(p):
    a, b = p["Q0"] * (1 + p["Ed"]), p["Q0"] * p["Ed"] / p["P0"]
    c, d = p["Q0"] * (1 - p["Es"]), p["Q0"] * p["Es"] / p["P0"]
    pc, pv, Q, _ = _equilibrio(p)
    return [f"$Q_D = {a:.1f} - {b:.2f}\\,P_c$", f"$Q_S = {c:.1f} + {d:.2f}\\,P_v$",
            f"$P_c - P_v = {p['t']:.2f}, \\quad E_S/(E_S - E_D) = {p['Es'] / (p['Es'] + p['Ed']):.2f}$", f"$P_c = {pc:.3f}, \\quad P_v = {pv:.3f}, \\quad Q = {Q:.2f}$"]


_P0 = {"P0": 2.0, "Q0": 100.0, "Ed": 0.5, "Es": 0.4, "t": 1.0, "g": 0.0}


def _v_gasolina():
    """Ejemplo 9.6 de Pindyck y Rubinfeld: Q_D = 150 − 25P, Q_S = 60 + 20P y un impuesto de 1 dólar."""
    pc, pv, Q, _ = _equilibrio(_P0)
    d, s = float(_demanda(_P0, 3.0)), float(_oferta(_P0, 3.0))
    ok = abs(pv - 65 / 45) < 1e-12 and abs(pc - 110 / 45) < 1e-12 and abs(Q - (150 - 25 * 110 / 45)) < 1e-9
    return ok and abs(d - 75) < 1e-9 and abs(s - 120) < 1e-9, f"Pv = {pv:.2f}, Pc = {pc:.2f}, Q = {Q:.0f} (libro: 1,44; 2,44; 89)"


def _v_precio():
    """El precio de la fórmula frente a la bisección del exceso de demanda, en 60 mercados al azar."""
    rng, peor = np.random.default_rng(2), 0.0
    for _ in range(60):
        p = dict(_P0, Ed=rng.uniform(.2, 2), Es=rng.uniform(.2, 2), t=rng.uniform(-.8, .8))
        lo, hi = 0.0, 10.0
        for _ in range(100):
            m = (lo + hi) / 2
            exceso = float(_demanda(p, m)) - float(_oferta(p, m - p["t"]))
            lo, hi = (m, hi) if exceso > 0 else (lo, m)
        peor = max(peor, abs(_equilibrio(p)[0] - lo))
    return peor < 1e-9, f"error máximo del precio: {peor:.1e}"


def _v_areas():
    """Excedentes por área de triángulos frente a la integral numérica de las curvas (con y sin control de precio)."""
    peor = 0.0
    for cambios in ({}, {"t": -0.6}, {"t": 0.0, "g": -15.0}, {"t": 0.0, "g": 15.0}, {"Es": 1.6, "Ed": 1.2}):
        p = dict(_P0, **cambios)
        pc, pv, Q, _ = _equilibrio(p)
        q = (np.arange(200000) + 0.5) * Q / 200000
        ec, ep = np.sum(_inv_demanda(p, q) - pc) * Q / 200000, np.sum(pv - _inv_oferta(p, q)) * Q / 200000
        a, b = _excedentes(p, pc, pv, Q)
        peor = max(peor, abs(a - ec), abs(b - ep))
    return peor < 1e-4, f"diferencia máxima {peor:.1e}"


def _v_harberger():
    """La pérdida es el triángulo ½·t·(Q0 − Q) y crece con el cuadrado del impuesto (demanda y oferta lineales)."""
    f = lambda t: _resultados(dict(_P0, t=t))
    r = f(1.0)
    k = r["pérdida irrecuperable de eficiencia"]
    razon = k / f(0.5)["pérdida irrecuperable de eficiencia"]
    ok = abs(k - 0.5 * 1.0 * (100 - r["cantidad vendida"])) < 1e-9 and abs(razon - 4) < 1e-9
    return ok, f"pérdida {k:.3f} = ½·t·ΔQ; al duplicar el impuesto se multiplica por {razon:.2f}"


def _v_optimo():
    """Sin impuesto ni control el excedente total es máximo: ninguna intervención del rango lo mejora."""
    peor = min(_resultados(dict(_P0, t=t, g=g))["pérdida irrecuperable de eficiencia"]
               for t in np.linspace(-1, 1.4, 13) for g in np.linspace(-25, 25, 11))
    return peor > -1e-9, f"la menor pérdida en 143 intervenciones es {peor:.1e}"


def _v_lineas():
    """Las curvas dibujadas son Q_D = 150 − 25P y Q_S = 60 + 20P, y el precio vigente está en la demanda (figura 9.17)."""
    c = _curvas(_P0)
    qd, pd, _ = c["lineas"]["demanda"]
    qs, ps, _ = c["lineas"]["oferta"]
    d, s = np.isfinite(pd), np.isfinite(ps)
    e = max(np.max(np.abs(150 - 25 * pd[d] - qd[d])), np.max(np.abs(60 + 20 * ps[s] - qs[s])))
    Q, P = c["equilibrio"]
    cuña = c["lineas"]["cuña entre los dos precios"][1]
    return max(e, abs(Q - 150 + 25 * P), abs(cuña[1] - cuña[0] - 1)) < 1e-9, f"error máximo {e:.1e}; la cuña mide {cuña[1] - cuña[0]:.2f}"


MODELO = Modelo(
    id="u02", nivel=1, nombre="Mercado competitivo: excedentes, impuestos, subsidios y precios controlados",
    xlabel="Cantidad ($Q$)", ylabel="Precio ($P$)",
    parametros=[
        Parametro("t", _P0["t"], -1.0, 1.4, 0.1, "Impuesto por unidad t", grupo="intervención", unidad="dólares por unidad",
                  definicion="cuña entre lo que paga el comprador y lo que recibe el vendedor; negativa es un subsidio"),
        Parametro("g", _P0["g"], -25, 25, 1, "Precio controlado frente al de mercado", grupo="intervención", unidad="%",
                  definicion="por debajo de 0 es un precio máximo; por encima, un precio mínimo; 0 es precio libre"),
        Parametro("Ed", _P0["Ed"], 0.2, 2.0, 0.1, "Elasticidad de la demanda |Ed|", grupo="curvas",
                  definicion="caída porcentual de la cantidad demandada por cada 1 % más de precio, en el equilibrio"),
        Parametro("Es", _P0["Es"], 0.2, 2.0, 0.1, "Elasticidad de la oferta Es", grupo="curvas",
                  definicion="aumento porcentual de la cantidad ofrecida por cada 1 % más de precio, en el equilibrio"),
        Parametro("P0", _P0["P0"], 1.5, 4.0, 0.1, "Precio de equilibrio sin intervención", grupo="curvas", unidad="dólares",
                  definicion="precio al que las dos curvas se cortan antes de intervenir"),
        Parametro("Q0", _P0["Q0"], 50, 200, 10, "Cantidad de equilibrio sin intervención", grupo="curvas",
                  unidad="miles de millones de galones", definicion="cantidad que se vende antes de intervenir"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando el Estado pone un impuesto, un subsidio o un precio tope, ¿quién lo paga de verdad y cuánto se pierde?",
        contexto="Marshall (1890) mostró que la oferta y la demanda determinan el precio a la vez, como las dos hojas de unas "
                 "tijeras. El caso es el de Pindyck y Rubinfeld: un impuesto de un dólar por galón en el mercado de la gasolina de "
                 "2005-2007.",
        autores="Marshall (1890), según Nicholson; los datos y el análisis, del ejemplo 9.6 de Pindyck y Rubinfeld.",
        supuestos=["Muchos compradores y vendedores: nadie influye en el precio.",
                   "Curvas lineales; E_D y E_S valen solo en el punto de equilibrio inicial.",
                   "Con precio controlado compran quienes más valoran el bien (racionamiento eficiente).",
                   "Sin externalidades: los excedentes miden todo el bienestar."],
        variables=[("P_c, P_v, Q", "precio del comprador, del vendedor y cantidad — endógenas"),
                   ("t, g", "impuesto (o subsidio) y control de precio — política"),
                   ("E_D, E_S, P_0, Q_0", "elasticidades y equilibrio de partida — exógenas")],
        ecuaciones=[
            Ecuacion("Q = a - b\\,P", "demanda lineal", "cuánto se compra a cada precio",
                     Fuente(727, "55", 91, "Estas curvas pueden expresarse algebraicamente de la manera siguiente"), "(2.5a)", relacion="literal"),
            Ecuacion("Q = c + d\\,P", "oferta lineal", "cuánto se vende a cada precio",
                     Fuente(727, "55", 91, "Comencemos con las curvas lineales que mostramos en la Figura 2.19"), "(2.5b)", relacion="literal"),
            Ecuacion("E_D = -b\\,(P^*/Q^*)", "elasticidad y pendiente",
                     "de la elasticidad en el equilibrio sale b; igual para d con E_S",
                     Fuente(727, "56", 92, "Sustituyendo ahora ΔQ/ΔP por estos valores en la fórmula de la elasticidad"), "(2.6a)", relacion="literal",
                     notacion="P*, Q* → P0, Q0; el deslizador da |E_D|; la (2.6b) es E_S = d(P*/Q*)"),
            Ecuacion("Q^D = Q^S", "el mercado se vacía",
                     "lo que se compra al precio del comprador es lo que se vende al del vendedor",
                     Fuente(727, "383", 419, "Estas condiciones pueden resumirse por medio de las cuatro ecuaciones siguientes"), "(9.1c)", relacion="literal",
                     notacion="Q^D se lee en la demanda al precio Pc (9.1a) y Q^S en la oferta al precio Pv (9.1b)"),
            Ecuacion("P_c - P_v = t", "cuña del impuesto",
                     "la diferencia se la queda el Estado; con t < 0 es la subvención (9.2d)",
                     Fuente(727, "383", 419, "La diferencia entre el precio que paga el comprador y el que percibe el vendedor"), "(9.1d)", relacion="literal"),
            Ecuacion("\\frac{E_S}{E_S - E_D}", "traslación",
                     "parte del impuesto que pasa al comprador: recae en el lado menos elástico",
                     Fuente(727, "384", 420, "calcular el porcentaje del impuesto que recae en los compradores"), "s. n.", relacion="literal")],
        derivacion=["a = Q_0 + b\\,P_0, \\quad c = Q_0 - d\\,P_0",
                    "Q_0\\,(1 + E_D\\,\\frac{P_c - P_0}{P_0}) = Q_0\\,(1 + E_S\\,\\frac{P_c - t - P_0}{P_0})",
                    "E_D\\,(P_c - P_0) = E_S\\,(P_c - P_0) - E_S\\,t",
                    "P_c - P_0 = \\frac{E_S}{E_S - E_D}\\,t",
                    "Q_0 - Q_1 = -E_D\\,\\frac{Q_0}{P_0}\\,\\frac{E_S}{E_S - E_D}\\,t",
                    "\\frac{1}{2}\\,t\\,(Q_0 - Q_1) \\propto t^2"],
        intuicion="Un impuesto lo paga quien menos puede escapar. Da igual a quién se le cobre por ley: el precio se mueve "
                  "hasta que el lado menos elástico carga con más. La pérdida no es lo recaudado, que solo cambia de "
                  "manos, sino las compras que ya no se hacen.",
        equilibrio="El cruce de las curvas, separado por la cuña t. Con precio controlado no hay cruce: se vende lo que quiera "
                   "el lado corto y aparece escasez (precio máximo) o sobrante (precio mínimo).",
        limitaciones=["Si con escasez el bien no llega a quienes más lo valoran, la pérdida es mayor que la que se mide aquí.",
                      "Con externalidades un impuesto puede aumentar el bienestar (sección IX).",
                      "Los cambios grandes salen del entorno donde valen las elasticidades: la parte numérica es ilustrativa."],
        evolucion="u04 abre el mercado al comercio; u06 mide el bienestar con la variación compensatoria en vez del excedente; "
                  "u13 deduce la oferta y u07 la demanda; u14 cambia la competencia por el monopolio.",
        fuentes=[Fuente(727, "384", 420, "calcular el porcentaje del impuesto que recae en los compradores utilizando la siguiente fórmula",
                        "la fórmula de traslación Es/(Es − Ed)"),
                 Fuente(727, "387", 423, "Pc = 2,44. Finalmente, podemos hallar la cantidad total", "el ejemplo 9.6 resuelto"),
                 Fuente(727, "352", 388, "al reducir la producción y aumentar la cantidad demandada, provoca escasez",
                        "precio máximo: escasez y pérdida de eficiencia"),
                 Fuente(1053, "158", 190, "muestra la reducción del excedente total y es la pérdida de peso muerto",
                        "las áreas del excedente con impuesto")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "382", 418, "Pc es el precio (incluido el impuesto) que pagan los compradores"), "FIGURA 9.17",
                                ejes="cantidad en el horizontal y precio en el vertical",
                                como="S, D, la cuña t entre Pc y Pv y el punto sin impuesto; con t < 0 es la figura 9.19"),
                  FuenteGrafica("reproduce", Fuente(727, "352", 388, "El precio de un bien se ha regulado para que no sea superior a Pmax"), "FIGURA 9.2",
                                ejes="los mismos", como="S, D y el precio máximo con su escasez, cuando g < 0"),
                  FuenteGrafica("reproduce", Fuente(727, "363", 399, "El precio se regula para que no sea inferior a Pmin"), "FIGURA 9.7",
                                ejes="los mismos", como="S, D y el precio mínimo, cuando g > 0")],
    ),
    escenarios=[
        Escenario("subsidio", "subsidio de 1 por unidad en vez de impuesto", {"t": -1.0},
                  "La cantidad supera la de equilibrio y los dos lados ganan frente al mercado libre, pero el Estado gasta más de lo que ellos ganan: se "
                  "producen unidades que valen menos de lo que cuestan.",
                  cadena=["t < 0", "↓P_c y ↑P_v", "↑Q por encima de Q₀", "gasto público", "pérdida de eficiencia"],
                  fuente=Fuente(727, "385", 421, "es exactamente la contraria a la de un impuesto: la cantidad aumenta")),
        Escenario("demanda_inelastica", "la demanda apenas responde (|Ed| = 0,2)", {"Ed": 0.2},
                  "Los compradores no pueden escapar: el precio que pagan sube dos tercios del impuesto y la pérdida de "
                  "eficiencia se reduce, porque la cantidad casi no cambia.",
                  cadena=["↓|E_d|", "↑ traslación Es/(Es + |Ed|)", "↑P_c", "ΔQ menor", "↓ pérdida de eficiencia"],
                  fuente=Fuente(727, "384", 420, "Si la demanda es muy inelástica en relación con la oferta, la carga del impuesto")),
        Escenario("precio_maximo", "sin impuesto y con un precio máximo 20 % por debajo", {"t": 0.0, "g": -20.0},
                  "Frente al mercado libre, los vendedores ofrecen menos y los compradores piden más: hay escasez. Quien consigue el bien gana, pero se "
                  "pierden los intercambios que cabían entre la cantidad ofrecida y la de equilibrio.",
                  cadena=["precio por debajo del equilibrio", "↓Q ofrecida", "↑Q demandada", "escasez", "pérdida de eficiencia"],
                  fuente=Fuente(727, "352", 388, "al reducir la producción y aumentar la cantidad demandada, provoca escasez")),
        Escenario("precio_minimo", "sin impuesto y con un precio mínimo 20 % por encima", {"t": 0.0, "g": 20.0},
                  "Se vende solo lo que quieren comprar a ese precio: los productores querrían vender más. Frente al mercado libre, el "
                  "excedente del consumidor baja de 200 a 162.",
                  cadena=["precio por encima del equilibrio", "↓Q demandada", "↑Q ofrecida", "exceso de oferta", "↓ excedente del consumidor frente al mercado libre"],
                  fuente=Fuente(727, "362", 398, "que solo pueden vender una cantidad menor, Q3, la pérdida neta")),
    ],
    verificaciones=[
        Verificacion("el impuesto a la gasolina de Pindyck y Rubinfeld (ejemplo 9.6)", _v_gasolina),
        Verificacion("precio con impuesto = raíz del exceso de demanda", _v_precio),
        Verificacion("excedentes = integrales de las curvas", _v_areas),
        Verificacion("la pérdida es ½·t·ΔQ y crece con t²", _v_harberger),
        Verificacion("ninguna intervención supera al mercado libre", _v_optimo),
        Verificacion("las líneas dibujadas son las del ejemplo", _v_lineas),
    ],
)
