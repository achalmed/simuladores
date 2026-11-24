"""simuladores/macro/modelos/nivel_02/m08_mercado_dinero.py — mercado monetario: preferencia por la liquidez (nivel 2).

Demanda de saldos reales:  L(Y, r) = k·Y − h·r   (Y dado aquí)
Oferta real de dinero:     M/P  (exógena, la fija el banco central)
Equilibrio:  M/P = k·Y − h·r   →   r* = (k·Y − M/P) / h

Gráfico en el plano (saldos reales, r): demanda decreciente en r, oferta
vertical. Es el modelo gemelo de m06: allí r era exógena y salía Y*; aquí Y
es exógeno y sale r*.

Procedencia: la preferencia por la liquidez en la versión lineal de Dornbusch, Fischer y Startz
(Calibre 746) y Mankiw (1052); las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _r_eq(p):
    return (p["k"] * p["Y"] - p["MP"]) / p["h"]


def _curvas(p):
    r = np.linspace(0, 12, 200)
    L = np.maximum(0.0, p["k"] * p["Y"] - p["h"] * r)          # saldos demandados a cada tasa
    r_star = _r_eq(p)
    r_oferta = np.linspace(0, 12, 2)
    return {"lineas": {"demanda $L(Y,r) = kY - hr$": (L, r, config.AZUL2),
                       "oferta $M/P$ (banco central)": (np.full(2, p["MP"]), r_oferta, config.ROJO)},
            "equilibrio": (p["MP"], r_star),
            "anotacion": (f"$r^* = (kY - M/P)/h = {r_star:.2f}\\%$\n"
                          f"demanda por transacciones $kY = {p['k'] * p['Y']:,.1f}$")}


def _resultados(p):
    r_star = _r_eq(p)
    return {"r* (tasa de equilibrio)": r_star,
            "demanda transaccional kY": p["k"] * p["Y"],
            "L en r* (= M/P)": p["k"] * p["Y"] - p["h"] * r_star,
            "dr*/d(M/P) = −1/h": -1 / p["h"],
            "dr*/dY = k/h": p["k"] / p["h"]}


def _ecuaciones_calibradas(p):
    return [f"$L = {p['k']:.2f} \\times {p['Y']:.0f} - {p['h']:.0f}\\,r = {p['k'] * p['Y']:,.1f} - {p['h']:.0f}\\,r$",
            f"$M/P = {p['MP']:.0f}$",
            f"$r^* = ({p['k'] * p['Y']:,.1f} - {p['MP']:.0f})/{p['h']:.0f} = {_r_eq(p):.2f}$"]


_P0 = {"Y": 700.0, "k": 0.5, "h": 10.0, "MP": 300.0}


def _v_vaciado():
    r_star = _r_eq(_P0)
    L = _P0["k"] * _P0["Y"] - _P0["h"] * r_star
    return abs(L - _P0["MP"]) < 1e-9, f"en r* la demanda iguala a la oferta ({L:,.1f} = M/P)"


def _v_mas_dinero_baja_r():
    d = _r_eq(dict(_P0, MP=_P0["MP"] + 10)) - _r_eq(_P0)
    return abs(d + 10 / _P0["h"]) < 1e-12, f"dr/dMP = −1/h exacto ({d:+.2f} por +10 de dinero)"


def _v_mas_actividad_sube_r():
    d = _r_eq(dict(_P0, Y=_P0["Y"] + 10)) - _r_eq(_P0)
    return abs(d - 10 * _P0["k"] / _P0["h"]) < 1e-12, (f"dr/dY = k/h exacto ({d:+.2f} por +10 de Y): "
                                                       "la semilla de la pendiente de la LM")


MODELO = Modelo(
    id="m08", nivel=2,
    nombre="Mercado monetario (preferencia por la liquidez)",
    xlabel="Saldos reales ($M/P$, $L$)", ylabel="Tasa de interés ($r$)",
    parametros=[
        Parametro("MP", _P0["MP"], 100, 600, 10, "Oferta real de dinero M/P",
                  grupo="mercado de dinero", unidad="u.m.",
                  definicion="saldos reales que ofrece el banco central; desplaza la LM"),
        Parametro("Y", _P0["Y"], 300, 1100, 25, "Ingreso Y (exógeno aquí)", grupo="actividad", unidad="u.m.",
                  definicion="ingreso dado; aquí no se determina"),
        Parametro("k", _P0["k"], 0.1, 1.0, 0.05, "Sensibilidad de L a Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 2, 30, 1, "Sensibilidad de L a r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué determina la tasa de interés cuando el banco central fija la cantidad de dinero?",
        contexto=("¿Por qué alguien guardaría dinero, que no rinde, en vez de bonos, que "
                  "pagan r? Keynes respondió con la preferencia por la liquidez: se "
                  "demanda dinero para transar (crece con Y) y se sacrifica liquidez solo "
                  "si el premio r compensa (cae con r). Con ello la tasa de interés dejó "
                  "de ser el precio que equilibra ahorro e inversión (visión clásica de "
                  "fondos prestables) y pasó a ser el precio de la LIQUIDEZ."),
        autores=("Keynes, Teoría General (1936), por Mankiw (Calibre 1052, p. 450); forma lineal "
                 "de Dornbusch, Fischer y Startz (746); refinamiento posterior: la demanda "
                 "para transacciones de Baumol y Tobin (746, p. 391)."),
        supuestos=[
            "Dos activos: dinero (líquido, rinde 0) y bonos (rinden r) — equilibrar el dinero equilibra los bonos (ley de Walras).",
            "Y exógeno: el mercado de bienes está 'congelado' mientras se analiza el del dinero.",
            "Oferta monetaria exógena: el banco central controla M y el nivel de precios P está fijo.",
            "Demanda lineal L = kY − hr (aproximación didáctica).",
        ],
        ecuaciones=[
            Ecuacion("L(Y,r) = k\\,Y - h\\,r", "demanda de saldos reales",
                     "kY: dinero para transar, proporcional a la actividad; −hr: costo de oportunidad — con r alta "
                     "se economiza liquidez y se prefieren bonos.",
                     fuente=Fuente(746, "234", 262, "la demanda de saldos reales aumenta con el nivel del in",
                                   "L = kY − hi"), numero="(6)",
                     relacion="literal",
                     notacion="i → r"),
            Ecuacion("\\frac{M}{P} = k\\,Y - h\\,r", "equilibrio del mercado",
                     "la oferta real (vertical: no depende de r) debe ser absorbida por la demanda.",
                     fuente=Fuente(746, "235", 263, "la demanda tiene que ser igual a la oferta",
                                   "M/P = kY − hi"), numero="(7)",
                     relacion="literal",
                     notacion="i → r"),
            Ecuacion("r^* = \\frac{k\\,Y - M/P}{h}", "tasa de equilibrio",
                     "dado Y: más dinero baja r (sobra liquidez → se compran bonos → sube su precio → cae su "
                     "rendimiento); más actividad sube r (falta liquidez).",
                     fuente=Fuente(746, "235", 263, "Si se despeja la tasa de interés",
                                   "i = (1/h)(kY − M/P)"), numero="(7a)",
                     relacion="literal",
                     notacion="i → r"),
        ],
        intuicion=("El ajuste ocurre por el precio de los bonos: si hay exceso de dinero, "
                   "los agentes compran bonos, su precio sube y su rendimiento (r) cae "
                   "hasta que alguien esté dispuesto a retener todo el dinero emitido. "
                   "La tasa de interés es el precio que convence al público de mantener "
                   "exactamente la liquidez que existe."),
        equilibrio=("r* único y estable dado Y: con r > r* sobra dinero (se compran bonos, "
                    "r baja); con r < r* falta (se venden bonos, r sube)."),
        limitaciones=[
            "Y no es exógeno en la realidad: la tasa que aquí 'sale' afecta la inversión y por tanto Y — exige resolver ambos mercados a la vez (m10).",
            "El banco central también puede fijar la propia r y dejar que M se acomode (m39, m51).",
            "Sin inflación esperada: no distingue la tasa nominal de la real.",
            "La dicotomía dinero/bonos es extrema: sin depósitos remunerados, crédito bancario ni riesgo.",
        ],
        evolucion=("m09 barre este modelo sobre Y para trazar la curva LM (igual que m07 "
                   "barrió m06 sobre r). Cuando el instrumento pasa de M a la tasa, la regla "
                   "de política reemplaza a la LM: esa es la ruta a IS-MP (m51)."),
        variables=[
            ("r", "tasa de interés — endógena"),
            ("L", "saldos reales demandados — endógena"),
            ("M/P", "oferta real de dinero — exógena (banco central)"),
            ("Y", "ingreso — exógeno en este modelo"),
        ],
        derivacion=[
            "\\frac{M}{P} = L(Y,r) = k\\,Y - h\\,r",
            "h\\,r = k\\,Y - \\frac{M}{P}",
            "r^* = \\frac{k\\,Y - M/P}{h}",
            "\\frac{dr^*}{d(M/P)} = -\\frac{1}{h}, \\quad \\frac{dr^*}{dY} = \\frac{k}{h}",
        ],
        fuentes=[Fuente(1052, "190", 191, "la demanda de liquidez de los saldos monetarios reales es una función de la renta",
                        "la demanda de saldos reales L(i, Y)"),
                 Fuente(1052, "498", 499, "El parámetro e mide la sensibilidad de la demanda de dinero a la renta",
                        "la versión lineal L = eY − fr")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "451", 452, "La teoría de la preferencia por la liquidez",
                                       "la oferta vertical y la demanda decreciente"),
                                "Figura 11.9",
                                ejes="saldos reales M/P en abscisas; tipo de interés r en ordenadas",
                                como="La oferta vertical M/P y la demanda L(r) decreciente; su cruce es r*.")],
    ),
    escenarios=[
        Escenario("inyeccion_liquidez", "el banco central sube M/P de 300 a 330",
                  {"MP": 330.0},
                  "sobra liquidez → se compran bonos → r* cae de 5% a 2%: el canal de "
                  "la política monetaria expansiva.",
                  cadena=["↑M/P", "exceso de liquidez al r vigente", "compra de bonos",
                          "↑ precio de los bonos", "↓r*"],
                  fuente=Fuente(182, "517", 538, "El aumento del dinero genera un exceso de oferta del mismo, con un exceso",
                                "exceso de dinero, demanda de bonos, baja la tasa")),
        Escenario("contraccion", "venta de bonos del banco central (M/P: 300→250)",
                  {"MP": 250.0},
                  "falta liquidez → r* salta a 10%: el costo del dinero como freno.",
                  cadena=["↓M/P", "escasez de liquidez", "venta de bonos",
                          "↓ precio de los bonos", "↑r*"],
                  fuente=Fuente(182, "512", 533, "Si esta autoridad decide reducir la oferta de dinero",
                                "la oferta real cae y la tasa de equilibrio aumenta")),
        Escenario("auge_de_actividad", "el ingreso sube de 700 a 800 con M fija",
                  {"Y": 800.0},
                  "más transacciones demandan más liquidez y, con oferta fija, r* sube a "
                  "10%: por esto la curva LM tendrá pendiente positiva (m09).",
                  cadena=["↑Y", "↑ demanda transaccional kY", "M/P fija: falta liquidez",
                          "↑r* — la semilla de la LM"],
                  fuente=Fuente(182, "511", 532, "desplaza la curva de la demanda por dinero hacia la derecha",
                                "más ingreso, más demanda de dinero, tasa mayor")),
    ],
    verificaciones=[
        Verificacion("vaciado del mercado: L(r*) = M/P", _v_vaciado),
        Verificacion("más dinero baja r (dr/dMP = −1/h)", _v_mas_dinero_baja_r),
        Verificacion("más actividad sube r (dr/dY = k/h)", _v_mas_actividad_sube_r),
    ],
    notas="Modelo gemelo de m06: allí r exógena → Y*; aquí Y exógeno → r*. m10 resuelve ambos a la vez.",
)
