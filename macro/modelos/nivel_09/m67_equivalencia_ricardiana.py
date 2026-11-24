"""simuladores/macro/modelos/nivel_09/m67_equivalencia_ricardiana.py — equivalencia ricardiana (nivel 9).

¿La deuda pública es riqueza? Según la equivalencia ricardiana, no: son impuestos diferidos.
Una rebaja dT financiada con bonos que se repagan mañana con intereses:
  VP de los impuestos futuros = dT·(1+r)/(1+r) = dT   (exacto)
El hogar RICARDIANO lo ve y ahorra la rebaja completa: consumo intacto,
ahorro privado +dT compensa el desahorro público −dT: NADA real cambia.
La equivalencia se rompe con hogares "mano a boca" (fracción λ, sin acceso
al crédito): consumen su ingreso corriente y gastan toda la rebaja — y solo ellos (Campbell y Mankiw, (8.22) de Romer).
  dC = λ·dT ;  dS_nacional = −dC

Procedencia: Blanchard (Calibre 9910), De Gregorio (182) y Romer (378), en la
biblioteca; calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _efectos(p):
    dC = p["lam"] * p["dT"]
    dS_priv = p["dT"] - dC
    dS_pub = -p["dT"]
    return dC, dS_priv, dS_pub, dS_priv + dS_pub


def _curvas(p):
    dC, dS_priv, dS_pub, dS_nac = _efectos(p)
    cats = ["$\\Delta C$\n(demanda)", "$\\Delta S_{priv}$", "$\\Delta S_{pub}$",
            "$\\Delta S_{nacional}$"]
    vals = [dC, dS_priv, dS_pub, dS_nac]
    cols = [config.ROJO, config.AZUL2, config.GRIS, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"rebaja dT = {p['dT']:.0f} financiada con bonos\n"
                          f"VP de impuestos futuros = $dT\\,(1+r)/(1+r)$ = {p['dT']:.0f}\n"
                          f"con λ = {p['lam']:.1f}, se gasta solo {dC:.1f}")}


def _resultados(p):
    dC, dS_priv, dS_pub, dS_nac = _efectos(p)
    return {"ΔC (efecto demanda)": dC,
            "Δ ahorro privado": dS_priv,
            "Δ ahorro público": dS_pub,
            "Δ ahorro nacional": dS_nac,
            "VP impuestos futuros (= dT)": p["dT"],
            "fuga ricardiana (dT − ΔC)": p["dT"] - dC}


def _ecuaciones_calibradas(p):
    dC = p["lam"] * p["dT"]
    return [f"$VP = {p['dT']:.0f} \\times \\frac{{1+{p['r'] / 100:.2f}}}{{1+{p['r'] / 100:.2f}}} = {p['dT']:.0f}$",
            f"$\\Delta C = {p['lam']:.2f} \\times {p['dT']:.0f} = {dC:.1f}$"]


_P0 = {"dT": 10.0, "r": 5.0, "lam": 0.3}


def _v_mundo_ricardiano():
    dC, dS_priv, dS_pub, dS_nac = _efectos(dict(_P0, lam=0.0))
    ok = abs(dC) < 1e-12 and abs(dS_priv - _P0["dT"]) < 1e-12 and abs(dS_nac) < 1e-12
    return ok, ("con λ=0: ΔC=0, el ahorro privado sube EXACTAMENTE dT y el nacional no se "
                "mueve — la rebaja se guardó entera para los impuestos que vienen")


def _v_vp_impuestos():
    """El bono de dT paga r·dT cada año y el principal en N: su valor presente, sumado año a año, para varias tasas y plazos."""
    anuncia = _resultados(_P0)["VP impuestos futuros (= dT)"]
    peor = 0.0
    for r in (0.01, 0.05, 0.10):
        for N in (1, 5, 30):
            n = np.arange(1, N + 1)
            vp = float(np.sum(r * _P0["dT"] / (1 + r) ** n) + _P0["dT"] / (1 + r) ** N)
            peor = max(peor, abs(vp - anuncia))
    return peor < 1e-9, \
        (f"el valor presente del servicio del bono, sumado año a año con tres tasas y tres plazos, es {anuncia:.0f} = dT: "
         "la deuda pública es impuestos diferidos, a cualquier tasa r")


def _v_ruptura_lineal():
    dC1 = _efectos(dict(_P0, lam=0.3))[0]
    dC2 = _efectos(dict(_P0, lam=0.6))[0]
    return abs(dC2 - 2 * dC1) < 1e-12, \
        (f"ΔC escala lineal con λ ({dC1:.1f}→{dC2:.1f}): la equivalencia se rompe "
         "exactamente en proporción a los hogares sin acceso al crédito")


def _v_fuga_nacional():
    dC, dS_priv, dS_pub, dS_nac = _efectos(_P0)
    return abs(dS_nac + dC) < 1e-12, \
        ("ΔS_nacional = −ΔC exacto: lo único que la rebaja 'cuesta' al ahorro del país "
         "es lo que los restringidos gastan — el resto es un pase de manos")


MODELO = Modelo(
    id="m67", nivel=9,
    nombre="Equivalencia ricardiana",
    xlabel="", ylabel="Variaciones (u.m.)",
    parametros=[
        Parametro("lam", _P0["lam"], 0.0, 1.0, 0.05, "Hogares mano a boca λ", grupo="la ruptura",
                  definicion="sin acceso al crédito: los únicos que gastan la rebaja"),
        Parametro("dT", _P0["dT"], 2, 25, 1, "Rebaja de impuestos dT", grupo="experimento", unidad="u.m.",
                  definicion="rebaja de impuestos que se financia con bonos"),
        Parametro("r", _P0["r"], 1, 10, 0.5, "Tasa de interés r (%)", grupo="mercado",
                  definicion="tasa del bono: el VP no depende de ella, y por eso no mueve ningún resultado (es el teorema)", unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si la deuda de hoy son los impuestos de mañana, ¿una rebaja financiada con bonos estimula algo?",
        variables=[("dT", "la rebaja — ¿regalo o préstamo forzoso del fisco?"),
                   ("λ", "los hogares restringidos — donde la equivalencia se rompe"),
                   ("ΔS_nacional", "el veredicto — cero si todos son ricardianos")],
        derivacion=[
            "bonos\\;hoy: +dT \\to impuestos\\;mañana: dT(1+r)",
            "VP = \\frac{dT(1+r)}{1+r} = dT",
            "\\Delta C = \\lambda\\,\\Delta Y^d + (1-\\lambda)\\,e, \\quad e = 0 \\Rightarrow \\Delta C = "
            "\\lambda\\,dT",
        ],
        contexto=("Si el gobierno baja los impuestos hoy y emite bonos, y esos bonos son los impuestos de mañana "
                  "por el mismo valor presente, ¿en qué cambió la riqueza del hogar? En nada, dice la proposición "
                  "que Ricardo formuló y Barro desarrolló en los años setenta (Blanchard, 9910, p. 462): el hogar "
                  "ahorra la rebaja para pagar el repago. El argumento obliga a precisar por qué un déficit sí "
                  "mueve la demanda: hogares sin crédito, consumidores que no piensan en impuestos lejanos (9910, "
                  "p. 463). Los primeros son el λ de este modelo."),
        autores=("Ricardo y Barro, según Blanchard (9910, p. 462, que recuerda que Ricardo veía muchas razones "
                 "para que no se cumpliera); De Gregorio (182); Campbell y Mankiw, según Romer (378): una parte "
                 "de los hogares consume su ingreso corriente."),
        supuestos=[
            "Los hogares sin crédito (fracción λ) consumen todo su ingreso corriente; los ricardianos ven el VP completo del repago (previsión + horizonte infinito o herencias operativas).",
            "Impuestos de suma fija: si los impuestos distorsionan, la equivalencia se rompe por otra vía.",
            "λ exógeno: si en una crisis el crédito se corta, λ sube y la equivalencia se debilita.",
        ],
        ecuaciones=[
            Ecuacion("VP = dT\\,\\frac{1+r}{1+r} = dT", "la deuda como impuestos diferidos",
                     "el corazón del argumento: r aparece y se cancela — a CUALQUIER tasa, el "
                     "bono es exactamente el impuesto futuro (verificado).",
                     fuente=Fuente(9910, "463", 487, "el valor actual de las futuras subidas de los impuestos siempre debe ser igual",
                                   "(1 + r)^(t−1)/(1 + r)^(t−1) = 1"), numero="s. n.",
                     notacion="(1 + r)^(t−1)/(1 + r)^(t−1) = 1 con t = 2 y la rebaja dT en vez de 1",
                     relacion="literal"),
            Ecuacion("\\Delta C = \\lambda\\,dT",
                     "la ruptura medible",
                     "solo gasta quien no puede pedir prestado: el multiplicador de transferencias es un "
                     "CENSO de restricciones de crédito.",
                     fuente=Fuente(378, "376", 398, "of consumption that is done by consumers in the first group, the change in",
                                   "ΔC = λΔY + (1 − λ)e: una parte λ consume su ingreso corriente"), numero="(8.22)",
                     relacion="algebra",
                     pasos="en (8.22), ΔC = λΔY + (1 − λ)e, la rebaja sube el ingreso disponible en dT y no "
                           "cambia el ingreso permanente de los demás (e = 0, por la primera ecuación): ΔC = "
                           "λ·dT",
                     notacion="la obra escribe ΔY; aquí es el ingreso disponible"),
        ],
        intuicion=("La equivalencia convierte el debate fiscal en una pregunta sobre λ: ¿cuántos hogares viven al "
                   "día? De ahí dos corolarios: una transferencia a hogares sin crédito (λ = 1 por diseño) mueve "
                   "más demanda por sol que una rebaja general, y el déficit externo de m44 se abre menos con "
                   "hogares ricardianos, porque el ahorro privado sube a compensar."),
        equilibrio=("Contabilidad de un choque: con λ = 0 nada real cambia (verificado: ΔS_nacional = 0); con λ > "
                    "0, el efecto en el consumo es λ·dT, lineal."),
        limitaciones=[
            "Horizontes finitos sin herencias rompen el argumento: los que reciben la rebaja no son los que pagan "
            "el repago (De Gregorio, 182, p. 372).",
            "Impuestos distorsivos: cuándo se cobran sí importa.",
            "λ no es constante: sube cuando el crédito se corta.",
        ],
        evolucion=("Es el contrapeso del nivel: m68 y m69 discuten cuándo usar la política fiscal, y este modelo "
                   "recuerda que su potencia depende de quién la recibe (λ). m70 pone esa fracción en el "
                   "multiplicador."),
        fuentes=[Fuente(182, "148", 169, "es una primera aproximación muy útil para pensar en el impacto intertemporal de la",
                        "la equivalencia ricardiana y su uso como referencia"),
                 Fuente(9910, "463", 487, "Este hecho no invalida por sí solo el argumento de la equivalencia ricardiana",
                        "el valor actual de los impuestos no depende de cuándo se suban"),
                 Fuente(182, "77", 98, "las restricciones de liquidez son la mejor forma de conciliar ambos enfoques",
                        "los hogares sin crédito consumen su ingreso corriente")],
        graficos=[FuenteGrafica("deriva", Fuente(9910, "463", 487, "el valor actual de las futuras subidas de los impuestos siempre debe ser igual",
                                       "el valor actual de los impuestos futuros es la rebaja"),
                                "(1 + r)t−1/(1 + r)t−1 = 1",
                                ejes="variables en abscisas; variación en ordenadas",
                                como="Barras de ΔC = λ·dT y de los ahorros privado, público y nacional que "
                                     "salen de él por definición.",
                                busqueda=[9910, 182, 247, 378])],
    ),
    escenarios=[
        Escenario("mundo_ricardiano", "todos con acceso al crédito: λ = 0",
                  {"lam": 0.0},
                  "ΔC = 0 y ahorro nacional intacto: los hogares guardan los 10 de la rebaja para pagar los "
                  "impuestos futuros.",
                  cadena=["rebaja con bonos", "VP del repago = dT (visto por todos)",
                          "se ahorra la rebaja completa", "ΔC = 0",
                          "el ahorro privado compensa al público: nada real cambió"],
                  fuente=Fuente(9910, "463", 487, "La variación de la riqueza humana provocada por",
                                "riqueza igual: consumo igual")),
        Escenario("hogares_al_dia", "país con λ = 0.6 (crédito escaso)",
                  {"lam": 0.6},
                  "ΔC = 6 de cada 10: con más hogares sin crédito la rebaja mueve más la demanda y el ahorro "
                  "nacional baja 6.",
                  cadena=["λ alto", "muchos hogares gastan lo que llega",
                          "ΔC = λ·dT", "el multiplicador de transferencias existe",
                          "focalizar en restringidos lo maximiza"],
                  fuente=Fuente(182, "77", 98, "las restricciones de liquidez son la mejor forma de conciliar ambos enfoques",
                                "más hogares sin crédito, más consumo")),
        Escenario("rebaja_grande", "dT = 20 con λ = 0.3",
                  {"dT": 20.0},
                  "el efecto escala lineal: 6 de 20 se gastan, 14 se guardan "
                  "para el repago — el tamaño no cambia la proporción ricardiana.",
                  cadena=["↑dT", "misma estructura de hogares",
                          "ΔC escala con dT", "la fuga ricardiana también"],
                  fuente=Fuente(9910, "463", 487, "aumentos del déficit eleven la demanda y la producción",
                                "lo que no es ricardiano sube la demanda en proporción")),
    ],
    verificaciones=[
        Verificacion("λ=0: compensación total exacta (Barro)", _v_mundo_ricardiano),
        Verificacion("VP del repago = dT a cualquier tasa", _v_vp_impuestos),
        Verificacion("la ruptura es lineal en λ", _v_ruptura_lineal),
        Verificacion("ΔS_nacional = −ΔC (solo cuesta lo gastado)", _v_fuga_nacional),
    ],
    notas="La deuda como impuestos diferidos: el multiplicador de transferencias es un censo de restricciones de crédito.",
)
