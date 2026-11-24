"""simuladores/macro/modelos/nivel_11/m91_gasto_publico.py — aumento masivo del gasto público (nivel 11).

El balance de un estímulo con ecuaciones publicadas: hoy, ΔY = mult·ΔG; después, la parte productiva deja un producto
mayor, retorno·(productiva)·ΔG (la productividad marginal del capital); la deuda nueva es ΔB = (1 − t·mult)·ΔG, porque
parte vuelve en impuestos, y sostenerla cuesta (r − g)·ΔB al año ([21.6] de Blanchard). El saldo fiscal permanente es
t·(retorno·productiva·ΔG) − (r − g)·ΔB.

Procedencia: las obras citadas en la ficha; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config




def _balance(p):
    impulso_Y = p["dG"] * p["multiplicador"]                              # de una vez, el año del gasto
    efecto_potencial = p["dG"] * p["productivo"] / 100 * p["retorno"]     # cada año
    deuda_nueva = p["dG"] - p["t"] * impulso_Y                            # lo que no vuelve en impuestos
    servicio = deuda_nueva * (p["r"] - p["g"]) / 100                      # superávit anual que la sostiene
    neto = p["t"] * efecto_potencial - servicio
    return dict(impulso_Y=impulso_Y, efecto_potencial=efecto_potencial,
                deuda_nueva=deuda_nueva, servicio=servicio, neto=neto)


def _curvas(p):
    b = _balance(p)
    cats = ["producto extra\npermanente", "recaudación\nextra $t\\,\\Delta Y$", "carga anual\n$(r-g)\\Delta B$",
            "saldo fiscal\npermanente"]
    vals = [b["efecto_potencial"], p["t"] * b["efecto_potencial"], -b["servicio"], b["neto"]]
    cols = [config.VERDE, config.AZUL2, config.ROJO, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"hoy: $\\Delta Y = {p['multiplicador']:.2f}\\times{p['dG']:.0f} = {b['impulso_Y']:.1f}$, deuda nueva {b['deuda_nueva']:.1f}\n"
                          f"{p['productivo']:.0f}% productivo, $r-g = {p['r'] - p['g']:+.1f}$ pp\n"
                          f"saldo fiscal por año: {b['neto']:+.2f} "
                          f"({'se paga solo' if b['neto'] >= 0 else 'pide más impuestos'})")}


def _resultados(p):
    b = _balance(p)
    return {"impulso de corto plazo (m60)": b["impulso_Y"],
            "producto extra permanente (m106)": b["efecto_potencial"],
            "deuda nueva ΔB": b["deuda_nueva"],
            "carga anual (r−g)·ΔB": b["servicio"],
            "saldo fiscal permanente": b["neto"]}


def _ecuaciones_calibradas(p):
    b = _balance(p)
    return [f"$\\Delta Y = {p['multiplicador']:.2f}\\times{p['dG']:.0f} = {b['impulso_Y']:.1f}$",
            f"$\\Delta Y^{{perm}} = {p['retorno']:.2f}\\times{p['productivo'] / 100:.2f}\\times{p['dG']:.0f} = {b['efecto_potencial']:.2f}$",
            f"$\\Delta B = {p['dG']:.0f} - {p['t']:.2f}\\times{b['impulso_Y']:.1f} = {b['deuda_nueva']:.1f}$",
            f"$saldo = {p['t']:.2f}\\times{b['efecto_potencial']:.2f} - ({(p['r'] - p['g']) / 100:.3f})\\times{b['deuda_nueva']:.1f} "
            f"= {b['neto']:+.2f}$"]


_P0 = {"dG": 10.0, "multiplicador": 1.0, "productivo": 50.0, "retorno": 0.3,
       "r": 4.0, "g": 3.0, "t": 0.2}


def _v_zlb_amplifica():
    b_normal = _balance(dict(_P0, multiplicador=0.7))
    b_zlb = _balance(dict(_P0, multiplicador=1.8))
    return b_zlb["impulso_Y"] > b_normal["impulso_Y"], \
        (f"en el ZLB el multiplicador es mayor (impulso {b_normal['impulso_Y']:.1f}→"
         f"{b_zlb['impulso_Y']:.1f}): rinde más cuando la tasa no lo compensa (m60, m95)")


def _v_productivo_mejor():
    b_prod = _balance(dict(_P0, productivo=90.0))
    b_consumo = _balance(dict(_P0, productivo=10.0))
    return b_prod["neto"] > b_consumo["neto"], \
        (f"el saldo pasa de {b_consumo['neto']:.2f} con 10% productivo a {b_prod['neto']:.2f} con 90%: "
         "la inversión ayuda a pagar su propia deuda (m106)")


def _v_rg_favorable_abarata():
    b_favorable = _balance(dict(_P0, r=2.0, g=4.0))       # r<g
    b_adverso = _balance(dict(_P0, r=6.0, g=2.0))         # r>g
    return b_favorable["neto"] > b_adverso["neto"], \
        (f"con r − g = −2 la carga es {b_favorable['servicio']:.2f} y el saldo {b_favorable['neto']:+.2f}; "
         f"con r − g = +4, {b_adverso['servicio']:.2f} y {b_adverso['neto']:+.2f} (m64)")


def _v_sin_espacio_contraproducente():
    b = _balance(dict(_P0, r=8.0, g=1.0, productivo=10.0, multiplicador=0.5))
    return b["neto"] < 0, \
        (f"con r = 8, g = 1, 10% productivo y multiplicador 0.5 el saldo es {b['neto']:+.2f}: "
         "pide más impuestos (m65)")


MODELO = Modelo(
    id="m91", nivel=11,
    nombre="Aumento masivo del gasto público",
    xlabel="", ylabel="Efectos del estímulo (u.m.)",
    parametros=[
        Parametro("dG", _P0["dG"], 2, 25, 1, "Magnitud del estímulo ΔG", grupo="estímulo", unidad="u.m.",
                  definicion="aumento del gasto público"),
        Parametro("multiplicador", _P0["multiplicador"], 0.3, 2, 0.1, "Multiplicador (régimen, m60)",
                  grupo="corto plazo", definicion="producto de hoy por cada unidad de gasto: alto en el límite inferior (m95), bajo con regla activa"),
        Parametro("productivo", _P0["productivo"], 0, 100, 10, "Fracción productiva (%)",
                  grupo="calidad", definicion="parte del gasto que es inversión (m106); el resto no deja capital", unidad="%"),
        Parametro("r", _P0["r"], 1, 9, 0.5, "Tasa r (%)", grupo="largo plazo", unidad="%",
                  definicion="tasa real de la deuda"),
        Parametro("g", _P0["g"], 0, 6, 0.5, "Crecimiento g (%)", grupo="largo plazo",
                  definicion="r−g decide el costo de servir la deuda (m64)", unidad="%"),
        Parametro("t", _P0["t"], 0.0, 0.4, 0.05, "Presión tributaria t", grupo="largo plazo",
                  definicion="parte del ingreso que se recauda"),
        Parametro("retorno", _P0["retorno"], 0.1, 0.6, 0.05, "Retorno social de la inversión",
                  grupo="calidad",
                  definicion="producto permanente por cada unidad de gasto productivo"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuándo un estímulo fiscal se paga solo, y cuándo pide más impuestos?",
        variables=[
            ("ΔY = mult·ΔG", "el impulso de una vez (multiplicador, m60)"),
            ("ΔY^perm = retorno·productiva·ΔG", "lo que deja cada año la parte productiva"),
            ("ΔB = ΔG − t·ΔY", "la deuda nueva, descontado lo que vuelve en impuestos"),
            ("(r − g)·ΔB", "la carga anual de sostenerla (m64)"),
            ("saldo = t·ΔY^perm − (r − g)·ΔB", "si es positivo, se paga solo"),
        ],
        derivacion=[
            "\\Delta Y = mult\\cdot\\Delta G",
            "\\Delta B = \\Delta G - t\\,\\Delta Y, \\quad carga = (r-g)\\,\\Delta B \\quad [21.6]",
            "saldo = t\\,(retorno\\cdot productiva\\cdot\\Delta G) - (r-g)\\,\\Delta B",
        ],
        contexto=("El modelo junta dos mitades que el currículo vio por separado. La de corto plazo es el "
         "multiplicador: cuánto producto da hoy cada sol de gasto. Depende del momento, y "
         "Blanchard cuenta el debate que hubo sobre su tamaño; con la tasa en el límite inferior "
         "el gasto puede tener un efecto grande (Christiano, Eichenbaum y Rebelo; m95). La de "
         "largo plazo es la restricción del presupuesto: la deuda nueva crece a la tasa r − g, y "
         "sostenerla cuesta eso cada año ([21.6] de Blanchard, Amighini y Giavazzi). Entre las dos"
         " está la calidad del gasto: la parte que es inversión deja capital, y el capital rinde "
         "su productividad marginal todos los años. Lo que el producto extra recauda puede cubrir "
         "o no la carga de la deuda. Dancourt (2016) señala que en el Perú la construcción de "
         "infraestructura tiene un alto efecto multiplicador."),
        autores=("Mankiw (el multiplicador), De Gregorio (la productividad marginal del capital) y "
         "Blanchard, Amighini y Giavazzi (la deuda). El multiplicador según el régimen es m60; la "
         "deuda, m63-m64."),
        supuestos=[
            "El multiplicador es dado: resume el régimen (m60).",
            "El gasto productivo deja capital que rinde siempre un retorno dado; el resto no deja nada.",
            "r y g no cambian con el estímulo (la prima que sube con la deuda es m76).",
            ("Parte del gasto vuelve el mismo año en impuestos, t·ΔY; la recaudación extra de después "
             "es t·ΔY^perm."),
        ],
        ecuaciones=[
            Ecuacion("\\Delta Y = mult\\cdot\\Delta G",
                     "el impulso",
                     "lo que rinde hoy cada sol: depende del régimen (m60, m70).",
                     fuente=Fuente(1052, "441", 442, "Esta expresión del multiplicador es un ejemplo de progresión geométrica de infinitos",
                                   "ΔY/ΔG = multiplicador"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\Delta Y^{perm} = PMK\\cdot\\Delta K",
                     "lo que deja la inversión",
                     "la parte productiva es capital nuevo: rinde su productividad marginal todos los "
                     "años.",
                     fuente=Fuente(182, "111", 132, "capital. La variable Z es la producción de esta unidad adicional (marginal) de capital",
                                   "Z: lo que produce una unidad más de capital"), numero="s. n.",
                     relacion="algebra",
                     notacion="Z → retorno; ΔK → productiva·ΔG",
                     pasos="Z es lo que produce una unidad más de capital: por ΔK unidades, ΔY = Z·ΔK"),
            Ecuacion("\\frac{B_t}{Y_t} - \\frac{B_{t-1}}{Y_{t-1}} = (r-g)\\frac{B_{t-1}}{Y_{t-1}} + \\frac{G_t-T_t}{Y_t}",
                     "la carga de la deuda",
                     "sostener la deuda nueva cuesta cada año r − g por ella; si r < g, no cuesta.",
                     fuente=Fuente(1093, "489", 522, "Finalmente, trasladando",
                                   "[21.6]"), numero="[21.6]",
                     relacion="literal"),
            Ecuacion("saldo = t\\,\\Delta Y^{perm} - (r-g)\\,\\Delta B, \\quad \\Delta B = \\Delta G - t\\,\\Delta Y",
                     "¿se paga solo?",
                     "si lo que recauda el producto extra cubre la carga de la deuda nueva, el estímulo no "
                     "pide más impuestos.",
                     fuente=Fuente(1093, "489", 522, "Finalmente, trasladando",
                                   "[21.6]"), numero="[21.6]",
                     relacion="algebra",
                     pasos="en [21.6] con el cociente constante, el superávit que sostiene ΔB es (r − g)ΔB; la "
                           "recaudación extra, con T = tY, es t·ΔY; la deuda nueva es el gasto menos lo que "
                           "vuelve en impuestos"),
        ],
        intuicion=("La pregunta de corto plazo (¿estimula?) y la de largo (¿se paga?) son distintas. En la "
         "base, gastar 10 sube el producto 10 hoy y deja una deuda de 8. Si la mitad es productiva"
         " y rinde 0.3, el producto es 1.5 más alto cada año y recauda 0.30; sostener la deuda con"
         " r − g = 1 % cuesta 0.08. Sobra 0.22: se paga solo. Con r − g = 7 % y solo el 30 % "
         "productivo, la recaudación extra es 0.18 y la carga 0.56: faltan 0.38 cada año. Con r < "
         "g la deuda se licúa sola y la carga es negativa."),
        equilibrio=("El estímulo se paga solo si t·ΔY^perm ≥ (r − g)·ΔB (comprobado). El multiplicador entra "
         "dos veces: en el impulso de hoy y en la deuda nueva, que es menor cuanto más vuelve en "
         "impuestos."),
        limitaciones=[
            "Multiplicador y r exógenos: un estímulo grande puede subir la tasa (m76).",
            "El retorno de la inversión pública es incierto: aquí es un parámetro.",
            "Compara el saldo de un año cualquiera: no hay senda de deuda (m64).",
            "Calibración ilustrativa.",
        ],
        evolucion=("Integra el multiplicador (m60) con la deuda (m63-m64). Contrasta con la austeridad (m69)"
         " y prepara m106 (inversión pública y crecimiento) y m107 (gasto y multiplicador con "
         "datos del Perú)."),
        fuentes=[Fuente(9910, "343", 367, "El debate terminó conociéndose como el debate sobre los multiplicadores fiscales",
                        "que el multiplicador depende del momento"),
                 Fuente(1093, "491", 524, "crecerá a una tasa igual al tipo de interés real menos la tasa de",
                        "el costo neto de la deuda, r − g")],
        graficos=[FuenteGrafica("deriva", Fuente(1093, "490", 523, "Este término se refiere a los pagos de intereses en térmi",
                                       "(r − g) por la deuda"),
                                "[21.6]",
                                ejes="concepto en abscisas; valor en ordenadas",
                                como="Barras del producto permanente, de lo que recauda, de la carga (r − g) de la deuda "
                                     "nueva y del saldo fiscal.",
                                busqueda=[1093, 9910, 4349, 11067])],
        referencias=[],
    ),
    escenarios=[
        Escenario("estimulo_ideal", "multiplicador alto + inversión productiva + r < g",
                  {"multiplicador": 1.8, "productivo": 90.0, "r": 2.0, "g": 4.0},
                  ("el impulso es 18, el producto permanente sube 2.7 y la carga es negativa (−0.13): sobra "
                   "0.67 cada año."),
                  cadena=["tasa en el límite inferior: multiplicador 1.8 (m95)",
                          "ΔY = 18",
                          "90% productivo: +2.7 cada año",
                          "r < g: carga −0.13 (m64)",
                          "saldo +0.67"],
                  fuente=Fuente(4349, "20", 8, "Government spending can have a big, welfare",
                                "en el piso el gasto rinde más")),
        Escenario("estimulo_desperdiciado", "multiplicador bajo + consumo + r > g",
                  {"multiplicador": 0.5, "productivo": 10.0, "r": 7.0, "g": 2.0},
                  ("el impulso es 5, el producto permanente sube 0.3 y la carga es 0.45: faltan 0.39 cada "
                   "año."),
                  cadena=["multiplicador 0.5",
                          "ΔY = 5: la deuda nueva es 9",
                          "10% productivo: +0.3 cada año",
                          "r − g = 5%: carga 0.45",
                          "saldo −0.39"],
                  fuente=Fuente(1093, "491", 524, "crecerá a una tasa igual al tipo de interés real menos la tasa de",
                                "r > g: la deuda crece")),
        Escenario("inversion_publica", "gasto 90% productivo con retorno de 0.5",
                  {"productivo": 90.0, "retorno": 0.5},
                  ("el producto permanente sube 4.5 y recauda 0.90, once veces la carga de la deuda (0.08): "
                   "saldo de +0.82."),
                  cadena=["ΔG = 10, 90% es inversión",
                          "el capital rinde 0.5 cada año",
                          "producto +4.5 permanente",
                          "recaudación +0.90",
                          "carga 0.08: saldo +0.82"],
                  fuente=Fuente(1145, "4", 9, "lo que tiene en la economía peruana un alto efecto",
                                "la construcción de infraestructura tiene alto multiplicador")),
        Escenario("sin_espacio", "r = 8, g = 1 y 30% productivo",
                  {"r": 8.0, "g": 1.0, "productivo": 30.0},
                  ("la carga de la deuda (0.56) triplica la recaudación extra (0.18): el impulso de hoy es "
                   "el mismo que en la base, pero faltan 0.38 cada año (m65)."),
                  cadena=["r − g = 7%",
                          "deuda nueva 8",
                          "carga 0.56 al año",
                          "30% productivo: recauda 0.18",
                          "saldo −0.38"],
                  fuente=Fuente(1093, "491", 524, "crecerá a una tasa igual al tipo de interés real menos la tasa de",
                                "r − g alta: servicio caro")),
    ],
    verificaciones=[
        Verificacion("el ZLB amplifica el multiplicador (m60)", _v_zlb_amplifica),
        Verificacion("el gasto productivo mejora el saldo (m106)", _v_productivo_mejor),
        Verificacion("r<g abarata el estímulo (m64)", _v_rg_favorable_abarata),
        Verificacion("con todo en contra, no se paga solo (m65)", _v_sin_espacio_contraproducente),
    ],
    notas="Se paga solo si lo que recauda el producto permanente cubre (r − g) por la deuda nueva.",
)
