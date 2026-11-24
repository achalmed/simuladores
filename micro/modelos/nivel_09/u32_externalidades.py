"""simuladores/micro/modelos/nivel_09/u32_externalidades.py — externalidad negativa: Pigou, permisos y Coase (sección IX).

Pindyck y Rubinfeld, 18.1 y ejercicio 18.7: demanda P = a − Q, costo marginal privado CM = c + d·Q, costo externo marginal
CEM = e·Q; costo social marginal CSM = CM + CEM.
  mercado     a − Q = c + d·Q       →  Q1 = (a − c)/(1 + d)
  eficiente   a − Q = c + (d+e)·Q   →  Q* = (a − c)/(1 + d + e)
  impuesto de Pigou  t* = CEM(Q*) = e·Q*;   permisos por Q*: su precio es t*;   monopolio: a − 2Q = CM
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _eficiente(p):
    return (p["a"] - p["c"]) / (1 + p["d"] + p["e"])


def _libre(p):
    """Cantidad sin el límite de los permisos (con el impuesto, si lo hay)."""
    pend = 2 + p["d"] if p["mono"] >= 0.5 else 1 + p["d"]
    return max(0.0, (p["a"] - p["c"] - p["t"]) / pend)


def _cantidad(p):
    return min(_libre(p), p["tope"])


def _precio_permiso(p):
    Q = _cantidad(p)
    if Q >= _libre(p):
        return 0.0
    ingreso = p["a"] - (2 if p["mono"] >= 0.5 else 1) * Q
    return ingreso - p["c"] - p["d"] * Q - p["t"]


def _perdida(p):
    return (1 + p["d"] + p["e"]) * (_cantidad(p) - _eficiente(p)) ** 2 / 2


def _resultados(p):
    Q, Qe = _cantidad(p), _eficiente(p)
    evitado = max(0.0, p["e"] * (Q ** 2 - Qe ** 2) / 2)
    return {"cantidad Q": Q, "precio P": p["a"] - Q, "cantidad eficiente Q*": Qe, "impuesto de Pigou t*": p["e"] * Qe,
            "precio del permiso": _precio_permiso(p), "daño externo total": p["e"] * Q ** 2 / 2,
            "pérdida de eficiencia": _perdida(p),
            "lo más que pagarían los perjudicados por bajar a Q*": evitado,
            "lo menos que pediría el mercado por bajar a Q*": max(0.0, evitado - _perdida(p)) if Q > Qe else 0.0}


def _curvas(p):
    Q, Qe = _cantidad(p), _eficiente(p)
    a, c, d, e = p["a"], p["c"], p["d"], p["e"]
    fin = max(1.15 * (a - c) / (1 + d), 1.1 * Q, 1.0)
    x = np.linspace(0, min(fin, a), 200)
    csm = c + (d + e) * x
    tope = 1.05 * a
    igual = abs(Q - Qe) < 1e-9
    politica = []
    if p["t"] > 0:
        politica.append(f"impuesto {p['t']:.0f}")
    if p["tope"] < _libre(p) - 1e-9:
        politica.append(f"permisos por {p['tope']:.0f} (valen {_precio_permiso(p):.1f})")
    if p["mono"] >= 0.5:
        politica.append("monopolio")
    return {"lineas": {"demanda $D$": (x, a - x, config.AZUL2), "oferta $S = CM$": (x, np.where(c + d * x <= tope, c + d * x, np.nan), config.VERDE),
                       "costo social $CSM$": (x, np.where(csm <= tope, csm, np.nan), config.ROJO),
                       "costo externo $CEM$": (x, np.where(e * x <= tope, e * x, np.nan), config.DORADO)},
            "puntos": [] if igual else [(Qe, a - Qe, "eficiente $Q^*$")], "equilibrio": (Q, a - Q),
            "anotacion": (", ".join(politica) or "competencia sin regular") +
            f"\npérdida de eficiencia = {_perdida(p):.1f};  t* = {e * Qe:.1f}"}


def _ecuaciones_calibradas(p):
    Qe = _eficiente(p)
    Q1 = _libre(dict(p, t=0.0, mono=0.0))
    return [f"${p['a']:.0f} - Q = {p['c']:.0f} + {p['d']:.2f}\\,Q \\;\\Rightarrow\\; Q_1 = {Q1:.2f}$",
            f"${p['a']:.0f} - Q = {p['c']:.0f} + {p['d'] + p['e']:.2f}\\,Q \\;\\Rightarrow\\; Q^* = {Qe:.2f}$",
            f"$t^* = {p['e']:.2f}\\cdot {Qe:.2f} = {p['e'] * Qe:.2f}$"]


_P0 = {"a": 100.0, "c": 10.0, "d": 1.0, "e": 1.0, "t": 0.0, "tope": 150.0, "mono": 0.0}


def _v_ejercicio():
    """El ejercicio 18.7 por resolución directa: cruces buscados en una malla fina."""
    q = np.linspace(0, 90, 900001)
    cruce = lambda f: q[np.argmin(np.abs(f))]
    q1, qe, qm = cruce(100 - q - (10 + q)), cruce(100 - q - (10 + 2 * q)), cruce(100 - 2 * q - (10 + q))
    ok = abs(q1 - _cantidad(_P0)) < 1e-3 and abs(qe - _eficiente(_P0)) < 1e-3 and abs(qm - _cantidad(dict(_P0, mono=1.0))) < 1e-3
    return ok and abs(q1 - 45) < 1e-3 and abs(qe - 30) < 1e-3, f"mercado {q1:.2f}, eficiente {qe:.2f}, monopolio {qm:.2f}"


def _v_bienestar():
    """Q* maximiza el bienestar: área bajo la demanda menos costo privado y daño, integrados numéricamente."""
    q = np.linspace(0, 80, 80001)
    paso = q[1] - q[0]
    m = 100 - q - (10 + q) - q
    W = np.concatenate([[0], np.cumsum((m[1:] + m[:-1]) / 2) * paso])
    qe = q[W.argmax()]
    perdida = W.max() - np.interp(45.0, q, W)
    return abs(qe - 30) < 2e-3 and abs(perdida - _perdida(_P0)) < 1e-6, f"máximo en {qe:.3f}; se pierden {perdida:.2f} en 45 (fórmula {_perdida(_P0):.2f})"


def _v_instrumentos():
    """Impuesto de Pigou y permisos por Q* dan la misma cantidad y el permiso vale t*, en 200 mercados al azar."""
    rng, peor = np.random.default_rng(14), 0.0
    for _ in range(200):
        p = dict(_P0, a=rng.uniform(60, 150), c=rng.uniform(0, 40), d=rng.uniform(.2, 3), e=rng.uniform(.1, 3))
        Qe = _eficiente(p)
        imp, per = dict(p, t=p["e"] * Qe), dict(p, tope=Qe)
        peor = max(peor, abs(_cantidad(imp) - Qe), abs(_cantidad(per) - Qe), abs(_precio_permiso(per) - p["e"] * Qe), _perdida(imp))
    return peor < 1e-9, f"diferencia máxima entre impuesto, permisos y óptimo: {peor:.1e}"


def _v_coase():
    """Coase: lo que pagarían los perjudicados supera lo que pide el mercado, y lo que queda es la pérdida de eficiencia."""
    r = _resultados(_P0)
    dif = r["lo más que pagarían los perjudicados por bajar a Q*"] - r["lo menos que pediría el mercado por bajar a Q*"]
    # excedente que pierde el mercado entre 30 y 45, integrado
    q = np.linspace(30, 45, 15001)
    m = 100 - q - (10 + q)
    pide = float(((m[1:] + m[:-1]) / 2).sum() * (q[1] - q[0]))
    return abs(dif - r["pérdida de eficiencia"]) < 1e-9 and abs(pide - r["lo menos que pediría el mercado por bajar a Q*"]) < 1e-6, \
        f"pagarían {r['lo más que pagarían los perjudicados por bajar a Q*']:.1f}, piden {pide:.1f}: quedan {dif:.1f} para repartir"


_D, _C, _PO = "demanda y costos", "daño", "política y mercado"
MODELO = Modelo(
    id="u32", nivel=9, nombre="Externalidad negativa: impuesto de Pigou, permisos y negociación",
    xlabel="Producción de la industria $Q$", ylabel="Precio y costo marginal $P$",
    parametros=[
        Parametro("a", _P0["a"], 60, 150, 5, "Precio máximo de la demanda (a)", grupo=_D, unidad="$",
                  definicion="ordenada de la demanda inversa P = a − Q"),
        Parametro("c", _P0["c"], 0, 40, 5, "Costo marginal de la primera unidad (c)", grupo=_D, unidad="$",
                  definicion="ordenada del costo marginal privado"),
        Parametro("d", _P0["d"], 0.2, 3, 0.1, "Pendiente del costo marginal privado (d)", grupo=_D, unidad="$ por unidad",
                  definicion="cuánto sube el costo marginal de producir con cada unidad"),
        Parametro("e", _P0["e"], 0, 3, 0.1, "Pendiente del costo externo marginal (e)", grupo=_C, unidad="$ por unidad",
                  definicion="cuánto sube el daño a terceros con cada unidad producida"),
        Parametro("t", _P0["t"], 0, 60, 1, "Impuesto por unidad (t)", grupo=_PO, unidad="$",
                  definicion="impuesto que paga el productor por cada unidad"),
        Parametro("tope", _P0["tope"], 5, 150, 5, "Permisos repartidos (unidades)", grupo=_PO, unidad="unidades",
                  definicion="cuántas unidades autorizan los permisos, que se compran y venden; si sobran, no obligan"),
        Parametro("mono", _P0["mono"], 0, 1, 1, "¿Monopolio? (0 competencia, 1 monopolio)", grupo=_PO, unidad="sí/no",
                  definicion="1 si vende una sola empresa"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si producir daña a otros que no pagan ni cobran por ello, ¿cuánto se produce de más y con qué se corrige?",
        contexto="Pigou (1920) propuso gravar la actividad que daña por el valor del daño. Coase (1960) respondió que, con derechos de "
                 "propiedad claros y sin costos de negociar, las partes llegan solas a lo eficiente. Los permisos transferibles crean el mercado que faltaba.",
        autores="Pigou (1920), Coase (1960); exposición de Pindyck y Rubinfeld.",
        supuestos=["El daño depende solo de cuánto se produce: no hay otra forma de contaminar menos.",
                   "Demanda y costos marginales lineales.",
                   "El costo externo marginal sube con la producción.",
                   "El Estado conoce las curvas; negociar no cuesta."],
        variables=[("Q, P", "producción y precio — endógenas"), ("a, c, d, e", "demanda, costo privado y costo externo — exógenas"),
                   ("t, permisos", "instrumentos del Estado — exógenos")],
        ecuaciones=[Ecuacion("CSM = CM + CEM", "costo social marginal",
                             "lo que cuesta producir más lo que cuesta a los demás",
                             Fuente(727, "749", 785, "rrespondiente a cada nivel de producción (es decir, CSM = CM + CEM)"), "s. n.", relacion="literal"),
                    Ecuacion("P = a - Q, \\quad CM = c + d\\,Q, \\quad CEM = e\\,Q", "demanda y costos",
                             "el daño de una unidad más crece con lo que ya se produce",
                             Fuente(727, "792", 828, "empresas de limpieza en seco consideradas en su con"), "s. n.", relacion="algebra",
                             pasos="la obra las trae con cifras, P = 100 − Q, CM = 10 + Q y CEM = Q; se escriben a y c en el lugar de 100 y 10, y d y e en el lugar "
                                   "de las pendientes de CM y CEM, que allí son 1"),
                    Ecuacion("a - Q_1 = c + d\\,Q_1 \\;\\Rightarrow\\; Q_1 = \\frac{a-c}{1+d}", "mercado sin regular",
                             "nadie cuenta el daño",
                             Fuente(727, "748", 784, "Sin embargo, el nivel de producción eficiente Q* es menor y se encuentra en el"), "s. n.", relacion="algebra",
                             pasos="en el cruce de la oferta CM y la demanda se ponen las dos rectas y se despeja Q"),
                    Ecuacion("a - Q^* = c + (d+e)\\,Q^* \\;\\Rightarrow\\; Q^* = \\frac{a-c}{1+d+e}", "producción eficiente",
                             "el beneficio de la última unidad es su costo social",
                             Fuente(727, "748", 784, "punto de intersección de la demanda y el coste social marginal"), "s. n.", relacion="algebra",
                             pasos="en el cruce de la demanda y CSM = CM + CEM se ponen las tres rectas y se despeja Q"),
                    Ecuacion("t^* = CEM(Q^*) = e\\,Q^*", "impuesto de Pigou",
                             "el daño de la última unidad eficiente, no el de la última que hoy se produce",
                             Fuente(794, "593", 611, "nótese que el impuesto se debe fijar en el mismo nivel de"), "s. n.", relacion="algebra",
                             pasos="el impuesto es la distancia entre el costo social y el privado en el óptimo, CSM − CM = CEM, con CEM = e·Q")],
        derivacion=["\\mathrm{mercado:}\\; a - Q = c + d\\,Q + t",
                    "\\mathrm{eficiente:}\\; a - Q = c + d\\,Q + e\\,Q",
                    "\\mathrm{coinciden\\ si}\\; t = e\\,Q^*",
                    "\\mathrm{perdida} = \\int_{Q^*}^{Q_1} (CSM - D)\\,dQ = \\frac{(1+d+e)\\,(Q_1 - Q^*)^2}{2}"],
        intuicion="El productor compara el precio con su costo y no con el de todos. Cada unidad entre Q* y Q₁ vale menos para quien la compra "
                  "de lo que cuesta a la sociedad. Un impuesto igual al daño, permisos por la cantidad eficiente o un acuerdo entre las partes "
                  "hacen que alguien tenga en cuenta ese costo.",
        equilibrio="Con el impuesto de Pigou o con permisos por Q* se llega al mismo punto y el permiso vale lo mismo que el impuesto. Un "
                   "monopolio produce menos por otra razón y puede quedar cerca de lo eficiente.",
        limitaciones=["Con información incompleta, impuesto y permisos dejan de ser equivalentes.",
                      "Si hubiera otra forma de contaminar menos, lo que habría que gravar es la contaminación y no el producto.",
                      "Negociar con muchos afectados es caro: la solución de Coase supone que no cuesta.",
                      "Las cifras de la base son las de un ejercicio de la obra; no son datos."],
        evolucion="El caso contrario, en que lo que uno hace beneficia a todos, es el bien público (u33). Cuando el daño es agotar un recurso "
                  "de todos, la pesquería (u34). El impuesto sobre el mercado sin daño está en u02.",
        fuentes=[Fuente(727, "749", 785, "Desde el punto de vista social, la empresa produce demasiado.", "externalidad e ineficiencia"),
                 Fuente(727, "777", 813, "coste alguno y en beneficio mutuo, el resultado es eficiente, independientemente de cómo", "teorema de Coase"),
                 Fuente(794, "592", 610, "La curva de demanda del bien x está dada por DD.", "el mismo análisis, con el impuesto de Pigou")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "748", 784, "Cuando hay externalidades negativas, el coste social marginal CSM es mayor que el coste", "panel (b), la industria"),
                                "FIGURA 18.1", "producción de la industria en el horizontal y precio en el vertical",
                                "la demanda D, la oferta S = CM, el costo social CSM y el costo externo CEM, con Q1 y Q*")],
    ),
    escenarios=[
        Escenario("pigou", "un impuesto igual al daño de la última unidad eficiente (30)", {"t": 30.0},
                  "El impuesto hace que la oferta cuente el daño: la producción baja de 45 a 30, que es la eficiente, y la pérdida desaparece.",
                  cadena=["t = CEM(Q*)", "el productor paga el daño", "↓Q hasta Q*", "↑P", "pérdida cero"],
                  fuente=Fuente(794, "593", 611, "óptimo aparece como t. Aplicar este impuesto sirve para reducir la producción a")),
        Escenario("impuesto_excesivo", "el impuesto se fija en el daño de hoy (45)", {"t": 45.0},
                  "Gravar el daño de la última unidad que hoy se produce es demasiado: se produce menos de lo eficiente y vuelve a haber pérdida.",
                  cadena=["t = CEM(Q₁)", "impuesto mayor que el daño en Q*", "Q < Q*", "se dejan de hacer unidades que valían su costo social"],
                  fuente=Fuente(794, "593", 611, "nótese que el impuesto se debe fijar en el mismo nivel de")),
        Escenario("permisos", "se reparten permisos por la cantidad eficiente (30)", {"tope": 30.0},
                  "Los permisos fijan la cantidad y el mercado pone su precio, que resulta igual al impuesto de Pigou.",
                  cadena=["permisos por Q*", "escasean", "su precio sube hasta 30", "↓Q hasta Q*", "↑P"],
                  fuente=Fuente(727, "761", 797, "Los permisos transferibles crean un mercado de externalidades.")),
        Escenario("monopolio", "vende una sola empresa", {"mono": 1.0},
                  "El monopolista restringe la producción para subir el precio. Con estas curvas produce 30: justo la cantidad eficiente, sin impuesto.",
                  cadena=["el ingreso marginal está bajo la demanda", "↓Q", "compensa el exceso por el daño", "Q = Q*"],
                  fuente=Fuente(727, "792", 828, "ción, ¿qué estructura del mercado gene")),
    ],
    verificaciones=[
        Verificacion("el ejercicio 18.7 por cruces en malla", _v_ejercicio),
        Verificacion("Q* maximiza el bienestar (integral numérica)", _v_bienestar),
        Verificacion("impuesto y permisos, el mismo resultado (200 mercados)", _v_instrumentos),
        Verificacion("Coase: lo que queda para repartir es la pérdida", _v_coase),
    ],
)
