"""simuladores/micro/modelos/nivel_06/u24_limones.py — selección adversa: el mercado de «cacharros» de Akerlof (sección VI).

Exposición de Varian, 37.1 y 37.2: una proporción q de automóviles son gangas y el resto cacharros. El comprador no los
distingue y paga a lo sumo el valor esperado; el dueño de cada tipo pide al menos lo que vale para él.
  disposición a pagar     v(q) = q·vH + (1−q)·vL
  se venden los dos tipos si v(q) ≥ rH, es decir, si q ≥ q* = (rH − vL)/(vH − vL); si no, las gangas se retiran y queda
  solo el cacharro (si vL ≥ rL). Con los paraguas de la obra (rH = rL = 115) es la figura 37.1.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N = 100                                                       # los cien automóviles del ejemplo


def _valores(p):
    """(vH, vL, rH, rL)"""
    return p["vL"] + p["dv"], p["vL"], p["rL"] + p["dr"], p["rL"]


def _wtp(p, q=None):
    vH, vL, _rH, _rL = _valores(p)
    q = p["q"] if q is None else q
    return q * vH + (1 - q) * vL


def _mercado(p):
    """(fracción de gangas vendidas, fracción de cacharros vendidos) en el equilibrio en que más se vende."""
    vH, vL, rH, rL = _valores(p)
    if p["info"] >= 0.5:
        return float(vH >= rH), float(vL >= rL)
    if _wtp(p) >= rH:
        return 1.0, 1.0
    return 0.0, float(vL >= rL)


def _ganancias(p):
    """(realizada, posible) — disposición a pagar menos lo que se pide, sumado sobre los automóviles."""
    vH, vL, rH, rL = _valores(p)
    g, c = _mercado(p)
    return (_N * (p["q"] * g * (vH - rH) + (1 - p["q"]) * c * (vL - rL)),
            _N * (p["q"] * max(0.0, vH - rH) + (1 - p["q"]) * max(0.0, vL - rL)))


def _umbral(p):
    _vH, vL, rH, _rL = _valores(p)
    return (rH - vL) / p["dv"]


def _resultados(p):
    g, c = _mercado(p)
    hecha, posible = _ganancias(p)
    return {"disposición a pagar sin distinguir la calidad": _wtp(p), "proporción de buenos que haría falta q*": max(0.0, _umbral(p)),
            "buenos vendidos (de cada 100 unidades)": _N * p["q"] * g, "malos vendidos (de cada 100 unidades)": _N * (1 - p["q"]) * c,
            "ganancia del comercio realizada": hecha, "ganancia del comercio perdida": posible - hecha}


def _curvas(p):
    vH, vL, rH, rL = _valores(p)
    q = np.linspace(0, 1, 101)
    s = q[q >= _umbral(p)]
    s = np.r_[max(0.0, _umbral(p)), s] if len(s) else np.array([])
    lineas = {"disposición a pagar por uno cualquiera": (q, _wtp(p, q), config.AZUL2),
              "lo que pide el dueño de uno bueno": (np.array([0, 1.0]), np.full(2, rH), config.ROJO),
              "lo que pide el dueño de uno malo": (np.array([0, 1.0]), np.full(2, rL), config.GRIS)}
    if len(s):
        lineas["proporciones en que se venden los dos"] = (s, np.full(len(s), rH), config.VERDE)
    g, c = _mercado(p)
    if p["info"] >= 0.5:
        que = "la calidad se comprueba: cada tipo tiene su precio"
    elif g:
        que = f"se venden los dos, a un precio entre {rH:.0f} y {_wtp(p):.0f}"
    elif c:
        que = f"solo se venden los malos, entre {rL:.0f} y {vL:.0f}"
    else:
        que = "no se vende ninguno"
    hecha, posible = _ganancias(p)
    return {"lineas": lineas, "puntos": [(p["q"], _wtp(p), f"q = {p['q']:.2f}: pagan {_wtp(p):.0f}")],
            "anotacion": f"{que}\nganancia del comercio perdida: {posible - hecha:.0f}"}


def _ecuaciones_calibradas(p):
    vH, vL, rH, rL = _valores(p)
    return [f"$v(q) = {vH:.0f}\\,q + {vL:.0f}\\,(1-q)$", f"$v({p['q']:.3f}) = {_wtp(p):.0f} \\quad \\mathrm{{frente\\ a}} \\quad r_H = {rH:.0f}$",
            f"$q^* = \\frac{{{rH:.0f} - {vL:.0f}}}{{{vH:.0f} - {vL:.0f}}} = {_umbral(p):.3f}$"]


_P0 = {"q": 0.5, "vL": 1020.0, "dv": 1020.0, "rL": 1000.0, "dr": 1000.0, "info": 0.0}
_PARAGUAS = {"vL": 80.0, "dv": 60.0, "rL": 115.0, "dr": 0.0}


def _v_varian():
    """Las cifras de la obra: 1.530; solo cacharros; y con la calidad a la vista, todo se vende y nada se pierde."""
    a, b = _resultados(_P0), _resultados(dict(_P0, info=1.0))
    ok = a["disposición a pagar sin distinguir la calidad"] == 1530 and a["buenos vendidos (de cada 100 unidades)"] == 0 \
        and a["malos vendidos (de cada 100 unidades)"] == 50 and b["buenos vendidos (de cada 100 unidades)"] == 50 \
        and b["ganancia del comercio perdida"] == 0 and a["ganancia del comercio perdida"] == 50 * 40
    return ok, "pagan 1530 y no sale ninguna ganga; se pierden 50 ventas que valían 40 cada una"


def _v_paraguas():
    """7/12 es la menor proporción con la que se venden paraguas a 115 (se busca en una malla de doceavos)."""
    venden = [k for k in range(13) if _mercado(dict(_P0, **_PARAGUAS, q=k / 12))[0] == 1]
    sin = _resultados(dict(_P0, **_PARAGUAS, q=0.5))
    ok = min(venden) == 7 and sin["buenos vendidos (de cada 100 unidades)"] == 0 and sin["malos vendidos (de cada 100 unidades)"] == 0
    return ok, f"la primera proporción que vende es {min(venden)}/12; con la mitad de buenos no se vende nada"


def _v_nash():
    """Nadie se equivoca en el equilibrio hallado: con los tipos que salen a vender, el comprador espera lo que paga o más."""
    rng, malos = np.random.default_rng(4), 0
    for _ in range(3000):
        p = {"q": rng.uniform(0.02, 0.98), "vL": rng.uniform(50, 2000), "dv": rng.uniform(20, 1500), "rL": rng.uniform(50, 2000),
             "dr": rng.uniform(0, 1500), "info": 0.0}
        vH, vL, rH, rL = _valores(p)
        # se prueban todos los precios: venden los tipos con reserva ≤ precio y el comprador debe esperar al menos ese valor
        mejor = 0.0
        for pr in np.r_[rL, rH, np.linspace(1, 3500, 120)]:
            h, l = pr >= rH, pr >= rL
            peso = p["q"] * h + (1 - p["q"]) * l
            if peso and (p["q"] * h * vH + (1 - p["q"]) * l * vL) / peso >= pr:
                mejor = max(mejor, peso)
        g, c = _mercado(p)
        malos += abs(mejor - (p["q"] * g + (1 - p["q"]) * c)) > 1e-12
    return malos == 0, f"el volumen vendido coincide con la búsqueda por todos los precios en 3000 mercados ({malos} diferencias)"


def _v_akerlof():
    """Con información oculta nunca se realiza más ganancia que con la calidad a la vista."""
    rng, peor = np.random.default_rng(5), -1e9
    for _ in range(2000):
        p = {"q": rng.uniform(0, 1), "vL": rng.uniform(50, 2000), "dv": rng.uniform(20, 1500), "rL": rng.uniform(50, 2000),
             "dr": rng.uniform(0, 1500), "info": 0.0}
        peor = max(peor, _ganancias(p)[0] - _ganancias(dict(p, info=1.0))[0])
    return peor < 1e-9, f"diferencia máxima a favor de la información oculta: {peor:.1e}"


MODELO = Modelo(
    id="u24", nivel=6, nombre="Selección adversa: el mercado de «cacharros» de Akerlof",
    xlabel="Proporción de unidades de buena calidad ($q$)", ylabel="Precio ($p$)",
    parametros=[
        Parametro("q", _P0["q"], 0.02, 0.98, 0.01, "Proporción de buenos q", grupo="mercado", unidad="fracción",
                  definicion="parte de las unidades que es de buena calidad (gangas)"),
        Parametro("vL", _P0["vL"], 50, 2000, 10, "Lo que paga el comprador por uno malo", grupo="compradores", unidad="euros",
                  definicion="valor para el comprador de una unidad de mala calidad (cacharro)"),
        Parametro("dv", _P0["dv"], 20, 1500, 10, "Cuánto más paga por uno bueno", grupo="compradores", unidad="euros",
                  definicion="diferencia entre lo que vale para el comprador uno bueno y uno malo"),
        Parametro("rL", _P0["rL"], 50, 2000, 5, "Lo que pide el dueño de uno malo", grupo="vendedores", unidad="euros",
                  definicion="precio mínimo al que se desprende de una unidad mala"),
        Parametro("dr", _P0["dr"], 0, 1500, 10, "Cuánto más pide el dueño de uno bueno", grupo="vendedores", unidad="euros",
                  definicion="diferencia entre lo que pide el dueño de uno bueno y el de uno malo"),
        Parametro("info", _P0["info"], 0, 1, 1, "¿Se puede comprobar la calidad? (0 no, 1 sí)", grupo="mercado", unidad="sí/no",
                  definicion="1 si el comprador distingue la calidad antes de comprar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el comprador no puede distinguir un buen automóvil usado de un cacharro, ¿por qué dejan de venderse los buenos "
                 "aunque haya quien pagaría por ellos más de lo que piden?",
        contexto="Akerlof (1970) mostró que una diferencia de información entre vendedores y compradores basta para que un mercado "
                 "deje de funcionar. Por este trabajo recibió el Nobel de Economía en 2001.",
        autores="Akerlof (1970); exposición de Varian.",
        supuestos=["Los vendedores conocen la calidad; los compradores, solo la proporción de cada tipo.",
                   "El comprador paga a lo sumo el valor esperado de una unidad.",
                   "Hay compradores para todas las unidades y todas se venden al mismo precio si no se distinguen.",
                   "No hay garantías, señales ni reputación."],
        variables=[("p, unidades vendidas", "precio y ventas de cada tipo — endógenas"),
                   ("q", "proporción de buenos — exógena"), ("v_H, v_L, r_H, r_L", "lo que pagan y lo que piden por cada tipo — exógenas")],
        ecuaciones=[Ecuacion("v(q) = v_H\\, q + v_L\\, (1-q)", "disposición a pagar",
                             "el valor esperado de una unidad escogida al azar",
                             Fuente(263, "755", 781, "sumidor estará dispuesto a pagar p = 140q + 80(1 – q) por paraguas"), "s. n.", relacion="algebra",
                             pasos="se escriben los valores generales v_H y v_L en el lugar de 140 y 80; con q = 1/2, 2.040 y 1.020 son los 1.530 euros de los automóviles (p. 754)"),
                    Ecuacion("v_H\\, q + v_L\\, (1-q) \\geq r_H", "condición para que se vendan los dos tipos",
                             "lo que pagan por uno cualquiera alcanza para lo que pide el dueño de uno bueno",
                             Fuente(263, "756", 782, "de 115 como mínimo, lo que significa que"), "s. n.", relacion="algebra",
                             pasos="140q + 80(1 − q) ≥ 115 con v_H, v_L y r_H en el lugar de 140, 80 y 115"),
                    Ecuacion("q^* = \\frac{r_H - v_L}{v_H - v_L}", "proporción mínima de buenos",
                             "por debajo de ella, los buenos se retiran del mercado",
                             Fuente(263, "756", 782, "El valor más bajo de q que satisface esta desigualdad es"), "s. n.", relacion="algebra",
                             pasos="la condición anterior con igualdad, despejando q; con las cifras de la obra da 7/12")],
        derivacion=["v(q) = v_H\\, q + v_L\\, (1-q)",
                    "v(q) \\geq r_H \\;\\Longleftrightarrow\\; v_L + q\\,(v_H - v_L) \\geq r_H",
                    "q \\geq q^* = \\frac{r_H - v_L}{v_H - v_L}",
                    "q < q^* \\;\\Rightarrow\\; \\mathrm{solo\\ salen\\ los\\ malos}: \\quad r_L \\leq p \\leq v_L"],
        intuicion="Cada cacharro que sale a la venta baja lo que el comprador espera y, con ello, lo que paga por los buenos. Cuando "
                  "ese precio ya no les alcanza, los dueños de los buenos se retiran, el promedio empeora otra vez y al final solo "
                  "quedan los malos. Es una externalidad de los vendedores de malos sobre los de buenos.",
        equilibrio="Con q ≥ q* hay un equilibrio en que se venden los dos tipos. Con q < q* solo se venden los malos, a un precio entre lo "
                   "que piden y lo que valen, o no se vende ninguno si ni para ellos alcanza.",
        limitaciones=["Si hay un equilibrio con los dos tipos puede haber también otro con solo los malos; se muestra el de más ventas.",
                      "Dos calidades fijas: quien vende no elige la calidad.",
                      "No recoge lo que hacen los mercados para defenderse: garantías, señales, inspecciones.",
                      "Las cifras son las del ejemplo de la obra; no son datos."],
        evolucion="Si los buenos pueden hacer algo costoso que los malos no imitan, hay señalización (u25); si lo oculto es la conducta "
                  "y no la calidad, riesgo moral (u27).",
        fuentes=[Fuente(263, "754", 780, "En este mercado, nunca se", "el ejemplo de los cien automóviles"),
                 Fuente(263, "758", 784, "El fenómeno descrito en el apartado anterior constituye un ejemplo de selección ad", "el nombre del fenómeno"),
                 Fuente(727, "716", 752, "bienes de baja calidad pueden expulsar del mercado a los bienes de buena", "el problema de los cacharros")],
        graficos=[FuenteGrafica("reproduce", Fuente(263, "756", 782, "La línea horizontal de trazo", "la calidad de equilibrio"),
                                "Figura 37.1", "proporción de buena calidad en el horizontal y precio en el vertical",
                                "la recta de disposición a pagar, la horizontal de lo que piden los vendedores y el tramo de proporciones en que se "
                                "venden las dos calidades; con automóviles, cada tipo pide una cantidad distinta y hay dos horizontales")],
    ),
    escenarios=[
        Escenario("calidad_visible", "es fácil comprobar la calidad de cada automóvil", {"info": 1.0},
                  "Cada tipo tiene su precio: los cacharros entre 1.000 y 1.020, las gangas entre 2.000 y 2.040. Se venden los cien y no se pierde nada.",
                  cadena=["la calidad se ve", "dos mercados separados", "cada comprador paga lo que vale lo que compra", "se venden también las gangas"],
                  fuente=Fuente(263, "754", 780, "Los cacharros se venderán a un precio situado entre 1.000 y 1.020 euros")),
        Escenario("paraguas", "paraguas: las dos calidades cuestan 115 y 7 de cada 12 son buenos", dict(_PARAGUAS, q=7 / 12),
                  "El paraguas medio vale justo 115 euros para el consumidor: es la menor proporción de buenos con la que el mercado existe.",
                  cadena=["q = 7/12", "disposición a pagar = 115", "cubre lo que cuesta cualquiera de los dos", "se venden los dos"],
                  fuente=Fuente(263, "756", 782, "si 7/12 de los oferentes son de buena calidad, los consumidores estarán dispuestos")),
        Escenario("paraguas_malos", "paraguas: casi todos los fabricantes son de mala calidad", dict(_PARAGUAS, q=0.02),
                  "Por un paraguas medio los consumidores pagan poco más de 80 euros y producirlo cuesta 115: no se vende ninguno, ni bueno ni malo.",
                  cadena=["q casi cero", "disposición a pagar ≈ 80", "menos que los 115 que cuesta", "el mercado desaparece"],
                  fuente=Fuente(263, "755", 781, "Sólo producen los fabricantes de mala calidad. En este caso, los consumidores estarán dis")),
    ],
    verificaciones=[
        Verificacion("las cifras de Varian: 1.530 y ninguna ganga", _v_varian),
        Verificacion("los paraguas de la figura 37.1: 7/12", _v_paraguas),
        Verificacion("equilibrio por búsqueda en todos los precios", _v_nash),
        Verificacion("ocultar la calidad nunca aumenta lo que se gana comerciando", _v_akerlof),
    ],
)
