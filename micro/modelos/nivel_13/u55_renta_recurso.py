"""simuladores/micro/modelos/nivel_13/u55_renta_recurso.py — reparto de la renta de un recurso natural (sección XIII).

Un proyecto extractivo estilizado: inversión I en el año 0 y, durante 15 años, 10 unidades anuales que se venden a p y
cuestan c. Su renta es el valor actual neto antes de impuestos. El régimen fiscal la reparte con cuatro instrumentos:
  regalía ad valorem ρ          sobre el ingreso bruto, haya o no utilidad
  impuesto a la renta τ         sobre la utilidad contable (depreciación lineal en 5 años, pérdidas arrastrables)
  impuesto a la renta del recurso ψ   sobre el flujo de caja, con las pérdidas arrastradas a la tasa de descuento
  participación estatal s       el Estado pone s de la inversión y recibe s de los flujos netos
La tasa efectiva media (AETR) es la parte de la renta que recibe el Estado; el precio mínimo viable es el menor precio
al que el inversionista recupera su capital con el retorno exigido. Es una simulación: no estima ningún proyecto real.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_Q, _N, _I, _DEP = 10.0, 15, 1650.0, 5            # producción anual, vida, inversión y años de depreciación


def _flujos(p, precio=None):
    """(antes, fisco, inversionista): flujos de caja de los años 0 a 15, antes de impuestos y de cada parte."""
    precio = p["p"] if precio is None else precio
    rho, tau, psi, s, r = p["rho"] / 100, p["tau"] / 100, p["psi"] / 100, p["s"] / 100, p["r"] / 100
    antes, fisco = np.zeros(_N + 1), np.zeros(_N + 1)
    antes[0] = -_I
    saldo, perdida = -_I, 0.0                       # saldo del impuesto a la renta del recurso; pérdida contable arrastrada
    for t in range(1, _N + 1):
        ingreso, costo = precio * _Q, p["c"] * _Q
        regalia = rho * ingreso
        caja = ingreso - costo - regalia
        saldo = saldo * (1 + r) + caja if saldo < 0 else caja
        irr = psi * max(saldo, 0.0)
        saldo = min(saldo, 0.0)
        base = ingreso - costo - regalia - irr - (_I / _DEP if t <= _DEP else 0.0) + perdida
        renta, perdida = tau * max(base, 0.0), min(base, 0.0)
        antes[t], fisco[t] = ingreso - costo, regalia + irr + renta
    neto = antes - fisco                             # flujo después de impuestos, que se reparte con el Estado socio
    return antes, fisco + s * neto, (1 - s) * neto


def _van(flujo, r):
    return float(np.sum(flujo / (1 + r) ** np.arange(len(flujo))))


def _tir(flujo):
    a, b = -0.99, 5.0
    if _van(flujo, a) <= 0:
        return a
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if _van(flujo, m) > 0 else (a, m)
    return (a + b) / 2


def _precio_minimo(p):
    """El menor precio al que el VAN del inversionista no es negativo, por bisección."""
    r = p["r"] / 100
    a, b = p["c"], 2000.0
    for _ in range(200):
        m = (a + b) / 2
        a, b = (a, m) if _van(_flujos(p, m)[2], r) >= 0 else (m, b)
    return b


def _anualidad(r):
    return (1 - (1 + r) ** -_N) / r


def _resultados(p):
    r = p["r"] / 100
    antes, fisco, inv = _flujos(p)
    renta, vf, vi = _van(antes, r), _van(fisco, r), _van(inv, r)
    libre = p["c"] + _I / (_Q * _anualidad(r))
    minimo = _precio_minimo(p)
    tir = _tir(inv)
    return {"renta del proyecto (VAN antes de impuestos)": renta, "VAN del Estado": vf, "VAN del inversionista": vi,
            "tasa efectiva media, AETR (%)": 100 * vf / renta if renta > 1e-9 else 0.0,        # sin renta no hay reparto que medir
            "TIR del inversionista (%)": 100 * tir, "TIR antes de impuestos (%)": 100 * _tir(antes),
            "precio mínimo viable sin impuestos": libre, "precio mínimo viable con el régimen": minimo,
            "alza del precio mínimo viable (%)": 100 * (minimo / libre - 1),
            "ingreso fiscal del primer año": float(fisco[1])}


def _aetr(p, precio):
    r = p["r"] / 100
    antes, fisco, _inv = _flujos(p, precio)
    renta = _van(antes, r)
    return 100 * _van(fisco, r) / renta if renta > 1e-9 else 0.0


def _curvas(p):
    res = _resultados(p)
    libre = res["precio mínimo viable sin impuestos"]
    x = np.linspace(1.08 * libre, max(2.6 * libre, 1.1 * p["p"]), 140)
    y = np.clip([_aetr(p, v) for v in x], 0, 150)
    solo_regalia = dict(p, tau=0.0, psi=0.0, s=0.0, rho=max(p["rho"], 1.0))
    lineas = {"régimen elegido": (x, y, config.AZUL2),
              f"solo la regalía de {solo_regalia['rho']:.0f} %": (x, np.clip([_aetr(solo_regalia, v) for v in x], 0, 150), config.GRIS)}
    puntos = [(p["p"], float(np.clip(res["tasa efectiva media, AETR (%)"], 0, 150)), "precio")] if p["p"] > 1.08 * libre else []
    return {"lineas": lineas, "puntos": puntos,
            "anotacion": (f"renta: {res['renta del proyecto (VAN antes de impuestos)']:.0f};  Estado: {res['VAN del Estado']:.0f};  "
                          f"inversionista: {res['VAN del inversionista']:.0f}\n"
                          f"AETR $= {res['tasa efectiva media, AETR (%)']:.1f}\\%$;  TIR del inversionista: {res['TIR del inversionista (%)']:.1f} %\n"
                          f"precio mínimo viable: {libre:.1f} sin impuestos, {res['precio mínimo viable con el régimen']:.1f} con el régimen")}


def _ecuaciones_calibradas(p):
    res = _resultados(p)
    return [f"renta $= -{_I:.0f} + \\sum_{{t=1}}^{{{_N}}} \\frac{{({p['p']:.0f} - {p['c']:.0f}) \\cdot {_Q:.0f}}}{{(1 + {p['r'] / 100:.2f})^t}} = {res['renta del proyecto (VAN antes de impuestos)']:.0f}$",
            f"régimen: regalía ${p['rho']:.0f}\\%$, renta ${p['tau']:.0f}\\%$, renta del recurso ${p['psi']:.0f}\\%$, Estado socio ${p['s']:.0f}\\%$",
            f"AETR $= {res['VAN del Estado']:.0f} / {res['renta del proyecto (VAN antes de impuestos)']:.0f} = {res['tasa efectiva media, AETR (%)']:.1f}\\%$",
            f"precio mínimo viable: ${res['precio mínimo viable sin impuestos']:.1f} \\rightarrow {res['precio mínimo viable con el régimen']:.1f}$"]


_P0 = {"p": 100.0, "c": 50.0, "r": 10.0, "rho": 3.0, "tau": 30.0, "psi": 0.0, "s": 0.0}
_SIN = {"rho": 0.0, "tau": 0.0, "psi": 0.0, "s": 0.0}


def _azar(rng):
    return {"p": rng.uniform(90, 200), "c": rng.uniform(30, 55), "r": rng.uniform(5, 15), "rho": rng.uniform(0, 15),
            "tau": rng.uniform(0, 45), "psi": rng.uniform(0, 50), "s": rng.uniform(0, 50)}


def _v_reparto():
    """Con el proyecto dado, lo que recibe el Estado más lo que queda al inversionista es la renta, en 300 regímenes."""
    rng, peor = np.random.default_rng(55), 0.0
    for _ in range(300):
        r = MODELO.calcular(**_azar(rng))
        peor = max(peor, abs(r["VAN del Estado"] + r["VAN del inversionista"] - r["renta del proyecto (VAN antes de impuestos)"]))
    return peor < 1e-8, f"diferencia máxima {peor:.1e}"


def _v_neutral():
    """Participación estatal plena e impuesto a la renta del recurso: AETR igual a la tasa a todo precio, y el mismo precio mínimo."""
    peor, peor_p = 0.0, 0.0
    for clave, tasa in (("s", 30.0), ("s", 55.0), ("psi", 25.0), ("psi", 50.0)):
        for precio in (95.0, 110.0, 140.0, 190.0):
            r = MODELO.calcular(**dict(_SIN, p=precio, **{clave: tasa}))
            peor = max(peor, abs(r["tasa efectiva media, AETR (%)"] - tasa))
            peor_p = max(peor_p, abs(r["alza del precio mínimo viable (%)"]))
    return peor < 1e-8 and peor_p < 1e-8, f"AETR − tasa: {peor:.1e}; alza del precio mínimo: {peor_p:.1e} %, en 16 casos"


def _v_regalia():
    """La regalía sube el precio mínimo viable a p₀/(1 − ρ), y su AETR cae cuando el precio sube."""
    peor, regresiva = 0.0, True
    for rho in (2.0, 5.0, 10.0, 18.0):
        base = dict(_SIN, rho=rho)
        r = MODELO.calcular(**base)
        peor = max(peor, abs(r["precio mínimo viable con el régimen"] - r["precio mínimo viable sin impuestos"] / (1 - rho / 100)))
        a = [_aetr(dict(_P0, **base), v) for v in (100.0, 130.0, 160.0, 200.0)]
        regresiva = regresiva and all(x > y for x, y in zip(a, a[1:]))
    return peor < 1e-6 and regresiva, f"error del precio mínimo: {peor:.1e}; AETR decreciente en el precio en los cuatro casos"


def _v_renta_comun():
    """El impuesto a la renta solo grava también el retorno normal: su AETR supera la tasa, y con descuento cero la iguala."""
    r1 = MODELO.calcular(**dict(_SIN, tau=30.0))
    r0 = _aetr(dict(_P0, **dict(_SIN, tau=30.0), r=1e-9), 100.0)
    ok = r1["tasa efectiva media, AETR (%)"] > 30 and abs(r0 - 30) < 1e-4 and r1["alza del precio mínimo viable (%)"] > 0
    return ok, (f"AETR de {r1['tasa efectiva media, AETR (%)']:.1f} % con descuento de 10 % y de {r0:.2f} % con descuento cero; "
                f"sube el precio mínimo viable {r1['alza del precio mínimo viable (%)']:.1f} %")


def _v_precio_libre():
    """El precio mínimo sin impuestos, por bisección, frente a su fórmula c + I/(q·a), y la renta con la fórmula de la anualidad."""
    rng, peor = np.random.default_rng(56), 0.0
    for _ in range(100):
        p = dict(_azar(rng), **_SIN)
        r = MODELO.calcular(**p)
        a = _anualidad(p["r"] / 100)
        peor = max(peor, abs(r["precio mínimo viable con el régimen"] - (p["c"] + _I / (_Q * a))),
                   abs(r["renta del proyecto (VAN antes de impuestos)"] - (-_I + (p["p"] - p["c"]) * _Q * a)))
    return peor < 1e-6, f"diferencia máxima {peor:.1e} en 100 proyectos"


_FMI = 11504
_F = lambda folio, pasaje, afirma="": Fuente(_FMI, str(folio), folio, pasaje, afirma)      # noqa: E731

MODELO = Modelo(
    id="u55", nivel=13, nombre="Renta de un recurso natural: regalía, impuesto a la renta, renta del recurso y participación estatal",
    xlabel="Precio del recurso", ylabel="Parte de la renta que recibe el Estado, AETR (%)",
    parametros=[
        Parametro("p", _P0["p"], 60, 250, 5, "Precio del recurso", grupo="proyecto", unidad="por unidad",
                  definicion="precio de venta, constante durante los 15 años"),
        Parametro("c", _P0["c"], 20, 80, 2, "Costo unitario de operación", grupo="proyecto", unidad="por unidad",
                  definicion="costo de extraer y vender una unidad, sin contar la inversión"),
        Parametro("r", _P0["r"], 5, 15, 0.5, "Tasa de descuento", grupo="proyecto", unidad="% anual",
                  definicion="retorno que exige el inversionista; con ella se mide la renta y se arrastran las pérdidas del impuesto a la renta del recurso"),
        Parametro("rho", _P0["rho"], 0, 20, 1, "Regalía ad valorem", grupo="régimen fiscal", unidad="% del ingreso bruto",
                  definicion="pago sobre el valor de la producción, deducible de los demás impuestos"),
        Parametro("tau", _P0["tau"], 0, 50, 1, "Impuesto a la renta", grupo="régimen fiscal", unidad="% de la utilidad",
                  definicion="tasa sobre la utilidad contable, con depreciación lineal en cinco años y pérdidas arrastrables"),
        Parametro("psi", _P0["psi"], 0, 60, 1, "Impuesto a la renta del recurso", grupo="régimen fiscal", unidad="% del flujo de caja",
                  definicion="tasa sobre el flujo de caja una vez recuperada la inversión con el retorno exigido"),
        Parametro("s", _P0["s"], 0, 60, 1, "Participación estatal", grupo="régimen fiscal", unidad="% del proyecto",
                  definicion="parte del proyecto que es del Estado: pone esa parte de la inversión y recibe esa parte del flujo neto"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="De la renta que deja una mina, ¿cuánto recibe el Estado con cada instrumento, y qué proyectos dejan de ser viables?",
        contexto="La renta de un recurso es lo que queda después de pagar todos los costos, incluido el retorno que exige el "
                 "capital. Brown (1948) mostró que gravar el flujo de caja no altera la decisión de invertir; Garnaut y Clunies "
                 "Ross (1975) lo llevaron a la minería como impuesto a la renta del recurso. El FMI resumió en 2012 la práctica "
                 "de los regímenes fiscales de las industrias extractivas.",
        autores="Brown (1948); Garnaut y Clunies Ross (1975); Boadway y Keen (2010); FMI (2012).",
        supuestos=["Proyecto estilizado: inversión de 1650 en el año 0 y 10 unidades anuales durante 15 años, a precio y costo constantes.",
                   "Sin riesgo de exploración ni incertidumbre de precios: el reparto del riesgo entre el Estado y el inversionista no se mide.",
                   "La producción no responde al régimen: lo único que el impuesto puede cambiar es si el proyecto se hace.",
                   "Impuesto a la renta con depreciación lineal en cinco años y arrastre ilimitado de pérdidas, sin interés.",
                   "Impuesto a la renta del recurso con las pérdidas arrastradas a la tasa de descuento del inversionista.",
                   "Participación estatal plena: el Estado paga su parte de la inversión; no hay acciones gratuitas ni préstamo del socio."],
        variables=[("AETR, VAN del Estado y del inversionista, precio mínimo viable", "reparto de la renta y viabilidad — endógenos"),
                   ("p, c, r", "precio, costo unitario y tasa de descuento — exógenos"),
                   ("ρ, τ, ψ, s", "regalía, impuesto a la renta, impuesto a la renta del recurso y participación estatal — exógenos")],
        ecuaciones=[
            Ecuacion(r"AETR = \frac{VAN(\text{ingresos del Estado})}{VAN(\text{flujos antes de impuestos})}", "tasa efectiva media",
                     "la parte de la renta del proyecto que recibe el Estado, con numerador y denominador descontados a la misma tasa",
                     _F(26, "the government’s share of pre-tax net present"), "s. n.", relacion="algebra",
                     pasos="la definición de la obra escrita como cociente"),
            Ecuacion(r"B_t = R_t - C_t", "base del impuesto sobre el flujo de caja",
                     "todo lo cobrado menos todo lo pagado en el año, inversión incluida, sin depreciación ni intereses",
                     _F(20, "has as its base all current receipts less all current"), "s. n.", relacion="algebra",
                     pasos="la definición de la obra escrita con símbolos: R son los cobros y C los pagos del año"),
            Ecuacion(r"S_t = S_{t-1}(1 + u) + B_t \;\; (S_{t-1} < 0)", "arrastre de pérdidas con recargo",
                     "lo no recuperado se lleva al año siguiente aumentado en el retorno exigido; se paga cuando el saldo es positivo",
                     _F(20, "receiving an annual uplift on accumulated losses until these are recovered"), "s. n.", relacion="algebra",
                     pasos="la regla de la obra escrita como recurrencia; aquí el recargo u es la tasa de descuento r, como en el diseño original"),
        ],
        derivacion=[r"VAN_0 = -I + (p - c)\,q\,a_r, \quad a_r = \frac{1 - (1+r)^{-n}}{r}",
                    r"p_0 = c + \frac{I}{q\,a_r}",
                    r"\text{regalía: } -I + ((1-\rho)\,p - c)\,q\,a_r = 0 \;\Rightarrow\; p_\rho = \frac{p_0}{1-\rho}",
                    r"\text{renta del recurso con } u = r: \quad VAN(\psi\,S^+) = \psi\,VAN_0 \;\Rightarrow\; AETR = \psi",
                    r"\text{Estado socio: } VAN_E = s\,VAN_0 \;\Rightarrow\; AETR = s"],
        intuicion="La regalía se cobra desde la primera tonelada y por eso es segura para el fisco, pero es un costo más: deja "
                  "fuera a los yacimientos caros y pesa menos justo cuando el precio sube. El impuesto a la renta del recurso "
                  "hace lo contrario: no cobra nada hasta que el proyecto recupera su inversión con su retorno, y desde ahí se "
                  "lleva una parte fija de lo que sobra. El impuesto a la renta común queda en medio, porque grava también el "
                  "retorno normal del capital.",
        equilibrio="No hay equilibrio: es el reparto de una renta dada. El régimen se juzga con dos números a la vez, cuánto de "
                   "la renta recibe el Estado y cuánto sube el precio mínimo al que el proyecto se hace.",
        limitaciones=["Sin riesgo: no muestra que con la regalía el riesgo de precios lo carga el inversionista y con el impuesto a la renta del recurso lo comparte el Estado.",
                      "Sin planificación tributaria: no hay precios de transferencia, endeudamiento con vinculadas ni compensación entre proyectos, que reducen lo que el Estado cobra.",
                      "Sin capacidad administrativa: la regalía se fiscaliza con el precio y la cantidad; los impuestos sobre utilidades exigen auditar costos.",
                      "Sin contratos de estabilidad: el régimen se aplica desde el año 0 a un proyecto nuevo.",
                      "Proyecto y tasas ilustrativos: no representan el régimen del Perú ni el de ningún país."],
        evolucion="La senda de extracción que maximiza la renta está en u46 (Hotelling); la evaluación del proyecto desde la "
                  "sociedad, en u53; el uso de la recaudación, en x29. El paso siguiente es añadir incertidumbre de precios "
                  "para medir cómo cada instrumento reparte el riesgo.",
        fuentes=[_F(19, "Rent taxes aim to preserve that surplus, and to transfer a substantial part of it",
                    "qué busca un impuesto a la renta del recurso"),
                 _F(18, "have the attraction of providing government revenue from the start of production",
                    "por qué se usan las regalías"),
                 _F(19, "Since it taxes the full return to investors, including the required return to equity holders",
                    "por qué el impuesto a la renta común no es neutral"),
                 _F(52, "Government participates in all negative and positive cash flows alongside private investor",
                    "la participación estatal plena")],
        graficos=[FuenteGrafica("deriva", _F(26, "the government’s share of pre-tax net present", "la tasa efectiva media"),
                                "s. n.", ejes="precio del recurso en el horizontal y parte de la renta que recibe el Estado en el vertical",
                                como="el cociente de los dos valores actuales calculado a cada precio; la obra da la tasa efectiva "
                                     "media de regímenes reales en barras (Figure 4), no como función del precio",
                                busqueda=[11504, 9271, 2310, 2312, 8549])],
    ),
    escenarios=[
        Escenario("solo_regalia", "una regalía de 12 % como único instrumento", {"rho": 12.0, "tau": 0.0},
                  "El Estado recibe casi la misma parte de la renta que con el régimen base y cobra más desde el primer año, "
                  "pero el precio mínimo viable sube cerca de 14 %: los yacimientos de costo alto dejan de explotarse.",
                  cadena=["regalía sobre el ingreso bruto", "↑ costo por unidad", "↑ precio mínimo viable", "↑ ingreso fiscal del año 1",
                          "AETR parecida a la del régimen base"],
                  fuente=_F(18, "have the attraction of providing government revenue from the start of production")),
        Escenario("regalia_precio_bajo", "la misma regalía de 12 % con el precio en 80", {"rho": 12.0, "tau": 0.0, "p": 80.0},
                  "El proyecto todavía deja renta, pero la regalía se lleva más que toda ella: el VAN del inversionista es "
                  "negativo y el proyecto no se haría. Sin proyecto, el Estado no cobra nada.",
                  cadena=["↓ precio", "↓ renta", "la regalía no baja con la utilidad", "AETR > 100 %", "VAN del inversionista < 0"],
                  fuente=_F(18, "they can make the extraction of some resource deposits unviable")),
        Escenario("renta_del_recurso", "sin regalía, con impuesto a la renta de 30 % e impuesto a la renta del recurso de 30 %",
                  {"rho": 0.0, "psi": 30.0},
                  "El Estado recibe cerca de 57 % de la renta, frente a 43 % del régimen base, y el precio mínimo viable sube "
                  "menos. El costo es un ingreso fiscal menor en los primeros años, mientras el proyecto recupera su inversión.",
                  cadena=["impuesto sobre el flujo de caja", "no se paga hasta recuperar la inversión", "↑ AETR", "↓ alza del precio mínimo",
                          "↓ ingreso fiscal del año 1"],
                  fuente=_F(19, "Rent taxes aim to preserve that surplus, and to transfer a substantial part of it")),
        Escenario("combinacion", "regalía de 3 %, impuesto a la renta de 30 % e impuesto a la renta del recurso de 20 %", {"psi": 20.0},
                  "La regalía modesta asegura un ingreso desde el primer año, el impuesto a la renta grava como en los demás "
                  "sectores y el impuesto a la renta del recurso se lleva parte de lo que sobra. Es la combinación que la obra "
                  "considera atractiva para países de ingreso bajo.",
                  cadena=["regalía modesta", "ingreso fiscal desde el año 1", "+ impuesto a la renta del recurso", "↑ AETR",
                          "alza moderada del precio mínimo viable"],
                  fuente=_F(26, "combining a modest ad valorem royalty")),
        Escenario("estado_socio", "el Estado es dueño de 30 % del proyecto, además del régimen base", {"s": 30.0},
                  "El Estado recibe cerca de 60 % de la renta, pero pone 30 % de la inversión y carga con su parte de las "
                  "pérdidas si el proyecto sale mal. El precio mínimo viable es el del régimen base.",
                  cadena=["Estado socio con 30 %", "paga 30 % de la inversión", "recibe 30 % del flujo neto", "↑ AETR", "precio mínimo sin cambio"],
                  fuente=_F(52, "Government participates in all negative and positive cash flows alongside private investor")),
        Escenario("precio_alto", "el precio sube de 100 a 160 con el régimen base", {"p": 160.0},
                  "La renta se triplica y la parte del Estado cae de 43 % a 36 %: con regalía e impuesto a la renta común, "
                  "el régimen recoge proporcionalmente menos cuando el proyecto es más rentable.",
                  cadena=["↑ precio", "↑ renta más que proporcional", "regalía e impuesto crecen menos que la renta", "↓ AETR",
                          "↑ TIR del inversionista"],
                  fuente=_F(19, "A high CIT rate, for instance, can discourage investment by increasing the")),
    ],
    verificaciones=[
        Verificacion("Estado + inversionista = renta del proyecto", _v_reparto),
        Verificacion("participación plena e impuesto a la renta del recurso son neutrales", _v_neutral),
        Verificacion("la regalía sube el precio mínimo a p₀/(1 − ρ) y es regresiva", _v_regalia),
        Verificacion("el impuesto a la renta común grava el retorno normal", _v_renta_comun),
        Verificacion("precio mínimo y renta sin impuestos por su fórmula", _v_precio_libre),
    ],
)
