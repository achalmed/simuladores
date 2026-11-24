"""simuladores/macro/modelos/nivel_10/m75_sudden_stop.py — sudden stop: el freno súbito de capitales (nivel 10).

Calvo (1998): cuando el financiamiento externo se corta de golpe, la cuenta
corriente debe cerrarse por la fuerza. Si un país recibía flujos CF y
absorbía  A = Y + CF  (gasto > producto, déficit corriente = CF), un corte
a CF' obliga a  A' = Y + CF':
  ajuste forzado del gasto:  ΔA = CF' − CF < 0
  solo el recorte de gasto en transables cierra la CC; si a los precios de
  antes el gasto cae en la misma proporción en los dos sectores, sobran
  no transables por (1−α_t)/α_t·(CF−CF') → depreciación real y recesión.
El ajuste de la cuenta corriente = −ΔCF: brutal, involuntario, inmediato.

Procedencia: Krugman y Obstfeld (200, p. 521), De Gregorio (182, pp. 42, 250 y 573, que remite a Calvo, 1998), en la
biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _ajuste(p):
    absorcion0 = p["Y"] + p["CF"]                     # gasto = producto + financiamiento
    absorcion1 = p["Y"] + p["CF1"]
    dA = absorcion1 - absorcion0                       # < 0 si CF cae
    cc0, cc1 = -p["CF"], -p["CF1"]                     # CC = −CF (flotación, m43)
    ajuste_cc = cc1 - cc0                              # = −ΔCF > 0 (mejora forzada)
    # los transables (α_t del gasto) deben caer −ΔA; con la misma proporción, los no transables caen (1−α_t)/α_t·(−ΔA)
    caida_nt = -dA * (1 - p["alpha_t"]) / p["alpha_t"]
    return dict(absorcion0=absorcion0, absorcion1=absorcion1, dA=dA,
                cc0=cc0, cc1=cc1, ajuste_cc=ajuste_cc, caida_nt=caida_nt)


def _curvas(p):
    a = _ajuste(p)
    cats = ["absorción\nantes", "absorción\ndespués", "ajuste CC\n$(-\\Delta CF)$",
            "golpe a no\ntransables"]
    vals = [a["absorcion0"], a["absorcion1"], a["ajuste_cc"], -a["caida_nt"]]
    cols = [config.AZUL2, config.DORADO, config.VERDE, config.ROJO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"financiamiento: {p['CF']:.0f} → {p['CF1']:.0f} (freno súbito)\n"
                          f"la CC salta {a['ajuste_cc']:+.0f} de golpe (= $-\\Delta CF$)\n"
                          f"el gasto cae {-a['dA']:.0f}: sobran no transables, depreciación real")}


def _resultados(p):
    a = _ajuste(p)
    return {"absorción antes (Y+CF)": a["absorcion0"],
            "absorción después (Y+CF')": a["absorcion1"],
            "ajuste forzado del gasto ΔA": a["dA"],
            "cuenta corriente antes (−CF)": a["cc0"],
            "cuenta corriente después": a["cc1"],
            "ajuste de la CC (= −ΔCF)": a["ajuste_cc"],
            "caída de no transables": a["caida_nt"]}


def _ecuaciones_calibradas(p):
    a = _ajuste(p)
    return [f"$A = Y + CF = {p['Y']:.0f} + {p['CF']:.0f} = {a['absorcion0']:.0f}$",
            f"$\\Delta A = CF' - CF = {p['CF1']:.0f} - {p['CF']:.0f} = {a['dA']:.0f}$",
            f"$\\Delta CC = -\\Delta CF = {a['ajuste_cc']:+.0f}$"]


_P0 = {"Y": 100.0, "CF": 30.0, "CF1": -10.0, "alpha_t": 0.4}


def _v_ajuste_cc():
    a = _ajuste(_P0)
    return abs(a["ajuste_cc"] - (-(_P0["CF1"] - _P0["CF"]))) < 1e-9, \
        (f"la CC mejora exactamente −ΔCF = {a['ajuste_cc']:+.0f}: el freno de capitales "
         "FUERZA el superávit — el ajuste no se elige, se sufre (Calvo)")


def _v_gasto_colapsa():
    a = _ajuste(_P0)
    return a["dA"] < 0 and abs(a["dA"] - (_P0["CF1"] - _P0["CF"])) < 1e-9, \
        (f"el gasto cae exactamente ΔCF = {a['dA']:.0f}: lo que financiaba el exterior "
         "hay que dejar de gastarlo de un día para otro")


def _v_no_transables_sufren():
    a, abierta = _ajuste(_P0), _ajuste(dict(_P0, alpha_t=0.6))
    pct_t = -a["dA"] / (_P0["alpha_t"] * a["absorcion0"])                 # caída proporcional de los transables
    pct_nt = a["caida_nt"] / ((1 - _P0["alpha_t"]) * a["absorcion0"])
    ok = a["caida_nt"] > -a["dA"] and abs(pct_t - pct_nt) < 1e-12 and abierta["caida_nt"] < a["caida_nt"]
    return ok, (f"los no transables ceden {a['caida_nt']:.0f} > recorte de transables {-a['dA']:.0f} (los dos, "
                f"{100 * pct_t:.0f}% de su gasto); con α_t = 0.6 ceden solo {abierta['caida_nt']:.0f}")


def _v_reversion_es_peor():
    a1 = _ajuste(_P0)["dA"]
    a2 = _ajuste(dict(_P0, CF1=-30.0))["dA"]
    return a2 < a1, \
        (f"si el flujo se REVIERTE (de +30 a −30), el ajuste crece ({a1:.0f}→{a2:.0f}): "
         "no es que deje de entrar capital — es que además hay que devolverlo")


MODELO = Modelo(
    id="m75", nivel=10,
    nombre="Sudden stop (freno de capitales)",
    xlabel="", ylabel="Flujos y ajustes (u.m.)",
    parametros=[
        Parametro("CF", _P0["CF"], 0, 60, 5, "Financiamiento externo previo CF", grupo="antes",
                  definicion="el déficit corriente que el capital financiaba", unidad="u.m."),
        Parametro("CF1", _P0["CF1"], -40, 30, 5, "Financiamiento tras el freno CF'", grupo="freno",
                  definicion="negativo = reversión: el capital HUYE, no solo deja de entrar", unidad="u.m."),
        Parametro("Y", _P0["Y"], 60, 150, 10, "Producto Y", grupo="estructura", unidad="u.m.",
                  definicion="producto"),
        Parametro("alpha_t", _P0["alpha_t"], 0.2, 0.7, 0.05, "Peso de transables α_t", grupo="estructura",
                  definicion="menor peso transable = golpe más concentrado en lo doméstico"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué le pasa a un país cuando el mundo deja de prestarle de un día para otro?",
        variables=[("A = Y + CF", "absorción — cuánto gasta un país sobre lo que produce"),
                   ("ΔCC = −ΔCF", "el ajuste forzado — no se elige, se sufre"),
                   ("golpe_NT", "los no transables que sobran a los precios de antes")],
        derivacion=["CC + CF = 0, \\quad CC = Y - A \\;\\Rightarrow\\; A = Y + CF",
                    "\\Delta CC = -\\Delta CF, \\qquad \\Delta A = CF' - CF \\;\\;(Y\\;dado)",
                    "\\Delta C_T = \\Delta A, \\quad \\Delta C_N = \\frac{1-\\alpha_t}{\\alpha_t}\\,\\Delta C_T "
                    "\\;\\Rightarrow\\; golpe_{NT} = \\frac{1-\\alpha_t}{\\alpha_t}\\,(-\\Delta A)"],
        contexto=("Calvo (1998) popularizó el sudden stop, la idea de que los "
                  "flujos de capital pueden frenarse de repente por decisión de "
                  "los inversionistas (De Gregorio, 182, p. 573). La aritmética es "
                  "implacable: un país que gastaba más de lo que producía "
                  "(absorción = Y + CF, con déficit corriente financiado por "
                  "capital) debe, de golpe, gastar solo lo que produce — y si el "
                  "flujo se REVIERTE (hay que devolver), gastar menos aún. Como el "
                  "gasto cae en los dos sectores y solo los transables sobrantes se "
                  "pueden vender afuera, los no transables quedan sin comprador: "
                  "hace falta una depreciación real grande y, con fragilidad "
                  "financiera, la crisis es muy costosa. Krugman y Obstfeld (200, "
                  "p. 649) describen así la Argentina de 2001."),
        autores=("Calvo (1998, por De Gregorio); Krugman y Obstfeld, el manual que define el freno; De "
                 "Gregorio, el reparto entre transables y no transables."),
        supuestos=[
            "Flotación: la CC iguala a −CF (m43); con paridad fija, el ajuste pasa por reservas y colapso (m74).",
            "A los precios de antes, el gasto cae en la misma proporción en transables y no transables; solo el recorte de transables mejora la CC.",
            "Corte exógeno y producto Y dado: el modelo mide el ajuste del gasto, no la caída del producto.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta CC = -\\Delta CF", "el ajuste que no se elige",
                     "la identidad de m43 con dientes: si el capital deja de financiar el "
                     "déficit, el déficit DEBE desaparecer — por las buenas o por las malas.",
                     fuente=Fuente(182, "42", 63, "Si contamos los gastos e ingresos en una cuenta, y en otra todo el financia",
                                   "CC + CF = 0"), numero="s. n.",
                     notacion="sin reservas: ΔCC = −ΔCF",
                     relacion="algebra",
                     pasos="de la balanza de pagos sin reservas, CC + CF = 0 (p. 42): ΔCC = −ΔCF"),
            Ecuacion("golpe_{NT} = \\frac{1 - \\alpha_t}{\\alpha_t}\\,(-\\Delta A)", "la carga sobre lo doméstico",
                     "cerrar la CC exige recortar −ΔA de transables, que son la fracción α_t del gasto; en "
                     "la misma proporción sobran no transables: cuanto más cerrada la economía, mayor la "
                     "depreciación real que hace falta.",
                     fuente=Fuente(182, "250", 271, "Esto significa que el gasto en transables es mayor a su producción",
                                   "CT = YT + B, con CN y CT en proporción fija por (9.22) al precio inicial"), numero="(9.24)",
                     notacion="φ → αt; ΔB = ΔCF; p = 1 al empezar",
                     relacion="algebra",
                     pasos="de (9.22), φ·CN/[(1 − φ)CT] = p, con p dado: ΔCN = p·(1 − φ)/φ·ΔCT; de (9.24), CT = "
                           "YT + B, con YT dado: ΔCT = ΔB = ΔCF = ΔA; p = 1"),
        ],
        intuicion=("El sudden stop es un desalojo financiero: el país vivía en una "
                   "casa que pagaba a crédito, el crédito se acaba, y hay que mudarse "
                   "a lo que uno REALMENTE puede pagar — de inmediato, sin "
                   "transición. Cuanto más grande es el déficit de partida, mayor y "
                   "más dolorosa es la caída del gasto (Krugman y Obstfeld, p. 521). "
                   "Un país con buenas políticas también puede sufrirlo, aunque la "
                   "gravedad suele venir de sus fragilidades (De Gregorio, p. 574)."),
        equilibrio=("Contabilidad de un ajuste forzado (verificado exacto): el "
                    "'equilibrio' post-stop tiene la CC en el nuevo −CF', con el "
                    "peso del ajuste medido sobre los no transables que sobran a los "
                    "precios de antes; la dinámica posterior no está en el modelo."),
        limitaciones=[
            "Estático: no dice cuánto dura el ajuste ni cuánto cae el producto si los precios de los no transables son rígidos.",
            "Sin balances en dólares: si la deuda es en dólares, la depreciación del ajuste QUIEBRA a los deudores (tercera generación, m71+m74) — el círculo mortal.",
            "Corte exógeno: qué lo dispara (contagio, tasas externas) queda fuera (m80, m86).",
        ],
        evolucion=("Es la crisis cambiaria (m74) por el lado de la cuenta de "
                   "capitales, y el detonante externo de la recesión financiera "
                   "(m79). Junto con m71 (balances en dólares) forma la tercera "
                   "generación. En el nivel 11, la salida de capitales de un "
                   "emergente (m87) y el alza de la FED (m86) son sudden stops "
                   "aplicados; para Perú, el shock externo es m110."),
        fuentes=[Fuente(200, "521", 553, "como una interrupción repentina («sudden stop») de los préstamos exteriores",
                        "qué es el freno súbito y a qué obliga")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "42", 63, "Si contamos los gastos e ingresos en una cuenta, y en otra todo el financia",
                                       "CC + CF = 0"),
                                "(9.24)",
                                ejes="concepto en abscisas; flujo en ordenadas",
                                como="Barras de la absorción antes y después, del ajuste de la cuenta corriente y "
                                     "del golpe a los no transables, con la identidad y (9.22)-(9.24).",
                                busqueda=[182, 200, 1052, 523])],
        referencias=["pendiente: Calvo (1998) no está en la biblioteca; se cita por De Gregorio (182, p. 573)"],
    ),
    escenarios=[
        Escenario("freno_subito", "un freno mayor: el financiamiento cae de +30 a −20",
                  {"CF1": -20.0},
                  "la absorción cae 50 y la CC salta +50 de golpe: el país pasa de "
                  "gastar 130 a gastar 80 — el desalojo financiero.",
                  cadena=["corte de financiamiento externo", "absorción DEBE caer a Y+CF'",
                          "la CC se fuerza al superávit (−ΔCF)", "los no transables absorben el golpe",
                          "recesión + depreciación real"],
                  fuente=Fuente(200, "521", 553, "como una interrupción repentina",
                                "los préstamos exteriores se interrumpen")),
        Escenario("reversion_total", "el capital HUYE: CF de +30 a −30",
                  {"CF1": -30.0},
                  "el ajuste sube de 40 a 60: no solo deja de entrar capital, hay "
                  "que devolver el equivalente a lo que antes entraba.",
                  cadena=["pánico y fuga (no solo freno)", "CF se vuelve muy negativo",
                          "ΔA = −60: colapso del gasto", "el ajuste supera en la mitad al del simple freno",
                          "el gasto cae de 130 a 70"],
                  fuente=Fuente(200, "521", 553, "pueden incluso solicitar la devolución inmediata de los préstamos anteriores",
                                "no solo se interrumpen: se devuelven")),
        Escenario("economia_diversificada", "más peso transable: α_t=0.6",
                  {"alpha_t": 0.6},
                  "el mismo freno golpea menos a los no transables (27 en vez de 60): si el gasto es sobre todo en transables, el "
                  "recorte que cierra la cuenta corriente arrastra menos gasto doméstico.",
                  cadena=["freno de capitales", "mismo ajuste total",
                          "pero los transables pesan más en el gasto",
                          "menor caída proporcional del gasto", "sobran menos no transables"],
                  fuente=Fuente(182, "250", 271, "Esto significa que el gasto en transables es mayor a su producción",
                                "con más peso de transables el ajuste relativo es menor")),
    ],
    verificaciones=[
        Verificacion("el ajuste de la CC = −ΔCF exacto", _v_ajuste_cc),
        Verificacion("el gasto colapsa exactamente ΔCF", _v_gasto_colapsa),
        Verificacion("el golpe se concentra en no transables", _v_no_transables_sufren),
        Verificacion("la reversión agrava el ajuste del freno", _v_reversion_es_peor),
    ],
    notas="El desalojo financiero: mudarse de golpe a lo que uno puede pagar.",
)
