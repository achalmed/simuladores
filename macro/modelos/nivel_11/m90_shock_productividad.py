"""simuladores/macro/modelos/nivel_11/m90_shock_productividad.py — choque de productividad frente a choque de demanda (nivel 11).

Productividad: la respuesta del producto de Romer (2011, figura 5.3), que se mueve con la tecnología y el capital.
Demanda: la AD-AS dinámica de Mankiw (cap. 15) ante una perturbación ε del mismo tamaño que dura cinco períodos, como en
su figura 15.9: el producto vuelve a su nivel natural y en el tránsito lo sobrepasa hacia abajo.

Procedencia: Romer (2011) y Mankiw, en la biblioteca; calibraciones de las obras.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_08 import _rbc
from modelos.nivel_11 import _episodio
import config


ALFA, LAM = 1 / 3, 0.25            # Mankiw, p. 614: α·θπ/(1 + α·θY) con α = 1 y θπ = θY = 0,5; φ = 0,25


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    a = np.zeros(T + 1)
    a[1:] = p["shock"] * p["rho"] ** np.arange(T)
    y = _rbc.sendas(a, 0.0, _rbc.resolver(2 / 3, 2.0, p["rho"]))[0]
    d = np.zeros(T + 1)
    d[1:6] = p["shock"] / 1.5                             # ε/(1 + α·θY), cinco períodos
    _, _, Y_demanda = _episodio.simular(d, np.zeros(T + 1), ALFA, LAM)
    return t, 100 + y, Y_demanda


def _curvas(p):
    t, Ypot, Y_demanda = _sendas(p)
    return {"lineas": {"choque de productividad": (t, Ypot, config.AZUL2),
                       "choque de demanda, 5 períodos": (t, Y_demanda, config.ROJO),
                       "nivel natural inicial": (t, np.full(len(t), 100.0), config.GRIS)},
            "anotacion": (f"shock {p['shock']:+.1f}, persistencia ρ={p['rho']:.2f}\n"
                          f"productividad: mueve el nivel natural (m29)\n"
                          "demanda: vuelve al nivel natural")}


def _resultados(p):
    t, Ypot, Y_demanda = _sendas(p)
    return {"efecto en el potencial (largo plazo)": float(Ypot[-1]) - 100,
            "efecto de demanda (largo plazo)": float(Y_demanda[-1]) - 100,
            "efecto productividad de impacto": float(Ypot[1]) - 100,
            "persistencia ρ": p["rho"],
            "¿permanente? (ρ≈1)": 1.0 if p["rho"] >= 0.999 else 0.0}


def _ecuaciones_calibradas(p):
    return [f"$a_t = {p['rho']:.2f}\\,a_{{t-1}}$, shock inicial {p['shock']:+.1f}",
            f"$Y_t = 100 - {ALFA:.2f}\\,(\\pi_t - 2) + {p['shock']:.1f}/1.5$ (cinco períodos)",
            f"$\\pi_t = \\pi_{{t-1}} + {LAM:.2f}\\,(Y_t - 100)$"]


_P0 = {"shock": 3.0, "rho": 0.95, "T": 16.0}


def _v_mueve_potencial():
    t, Ypot, Y_demanda = _sendas(_P0)
    return abs(float(Ypot[-1]) - 100) > 1, \
        (f"a los {len(t) - 1} períodos el producto del choque de productividad sigue en {float(Ypot[-1]):.1f} "
         f"(ρ = {_P0['rho']:.2f}); el de demanda, en {float(Y_demanda[-1]):.1f}")


def _v_demanda_revierte():
    t, Ypot, Y_demanda = _sendas(_P0)
    return abs(float(_sendas(_P0, T=60)[2][-1]) - 100) < 0.05, \
        (f"a los 60 períodos el producto del choque de demanda está en {float(_sendas(_P0, T=60)[2][-1]):.2f}: "
         "vuelve al nivel natural")


def _v_respuesta_opuesta():
    # una caída de productividad deja el producto por debajo del nivel inicial
    t, Ypot, Y_demanda = _sendas(dict(_P0, shock=-3.0))
    return float(Ypot[-1]) < 100, \
        (f"con −3% de productividad el producto está en {float(Ypot[-1]):.1f} a los {len(t) - 1} períodos; "
         f"con la misma caída de demanda, en {float(Y_demanda[-1]):.1f}")


def _v_permanente_vs_transitorio():
    perm = abs(float(_sendas(dict(_P0, rho=1.0))[1][-1]) - 100)
    trans = abs(float(_sendas(dict(_P0, rho=0.5))[1][-1]) - 100)
    return perm > trans, \
        (f"a los 16 períodos, {perm:.1f} con ρ = 1 y {trans:.2f} con ρ = 0.5: "
         "la persistencia decide el efecto de largo plazo (m29)")


MODELO = Modelo(
    id="m90", nivel=11,
    nombre="Shock de productividad",
    xlabel="Período $t$", ylabel="Producto (índice)",
    parametros=[
        Parametro("shock", _P0["shock"], -5, 5, 0.5, "Shock de productividad",
                  grupo="shock", definicion="productividad que sube (+) o que baja (−); el de demanda es del mismo tamaño", unidad="%"),
        Parametro("rho", _P0["rho"], 0.3, 1.0, 0.05, "Persistencia ρ",
                  grupo="naturaleza", definicion="ρ = 1, permanente (el nivel natural no vuelve); bajo, transitorio"),
        Parametro("T", _P0["T"], 10, 24, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿En qué se distingue una caída de productividad de una caída de demanda del mismo tamaño?",
        variables=[
            ("Ã", "la productividad: mueve el nivel natural del producto (m22, m29)"),
            ("ε", "el choque de demanda: no mueve el nivel natural"),
            ("ρ", "la persistencia de la productividad: con ρ = 1 el efecto no se apaga"),
        ],
        derivacion=[
            "\\tilde A_t = \\rho_A\\tilde A_{t-1} + \\varepsilon_{A,t}",
            "\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t) \\quad (5.54)",
            ("Y_t = \\bar Y - \\frac{\\alpha\\theta_\\pi}{1+\\alpha\\theta_Y}(\\pi_t-\\pi^*) + "
             "\\frac{\\varepsilon_t}{1+\\alpha\\theta_Y} \\quad (DAD)"),
            "\\pi_t = \\pi_{t-1} + \\phi(Y_t-\\bar Y) + v_t \\quad (OAD)",
        ],
        contexto=("Un cambio de productividad mueve el producto con precios flexibles: en el ciclo real de "
         "Romer (m57-m58), la tecnología sigue un proceso autorregresivo y arrastra al trabajo y "
         "al capital. Un choque de demanda mueve el producto de otro modo: en la demanda y la "
         "oferta agregadas dinámicas de Mankiw provoca una fluctuación de corto plazo y, al pasar,"
         " la producción vuelve a su nivel natural, y en el tránsito lo sobrepasa hacia el otro "
         "lado. El modelo pone las dos sendas en el mismo gráfico con choques del mismo tamaño. La"
         " diferencia importa para la política: cuando sube el nivel natural, la obra muestra que "
         "la demanda agregada dinámica y la oferta se desplazan a la vez; cuando cae la demanda, "
         "el nivel natural sigue donde estaba. Al principio las dos sendas se parecen, y un choque"
         " tecnológico transitorio se apaga solo: en el caso especial de Romer, con persistencia de 0.5, dos tercios "
         "del efecto inicial se han ido tras tres períodos."),
        autores=("Romer (2011, el modelo de ciclo real log-lineal) y Mankiw (la demanda y la oferta "
         "agregadas dinámicas). La tecnología es m57-m58; el nivel natural, m22 y m29."),
        supuestos=[
            ("La productividad sigue un proceso autorregresivo con persistencia ρ; el choque de "
             "demanda dura cinco períodos."),
            ("La senda de productividad es la del ciclo real (precios flexibles); la de demanda, la de"
             " Mankiw con sus parámetros (α·θπ/(1 + α·θY) = 1/3 y φ = 0.25)."),
            "Las dos sendas se comparan en el mismo índice, aunque vienen de modelos distintos.",
        ],
        ecuaciones=[
            Ecuacion("\\tilde A_t = \\rho_A\\tilde A_{t-1} + \\varepsilon_{A,t}",
                     "la productividad",
                     "el choque se apaga poco a poco; con ρ = 1 no se apaga.",
                     fuente=Fuente(378, "197", 219, "shock to technology disappear gradually over time",
                                   "Ã = ρA Ã(−1) + ε"), numero="(5.9)",
                     relacion="literal"),
            Ecuacion("\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t)",
                     "el producto con precios flexibles",
                     "el nivel natural se mueve con la tecnología, el trabajo y el capital.",
                     fuente=Fuente(378, "211", 233, "into the log-linearized version of the production function to find the",
                                   "la función de producción log-lineal"), numero="(5.54)",
                     relacion="literal"),
            Ecuacion("Y_t = \\bar Y - \\frac{\\alpha\\theta_\\pi}{1+\\alpha\\theta_Y}(\\pi_t-\\pi^*) + \\frac{1}{1+\\alpha\\theta_Y}\\,\\varepsilon_t",
                     "la demanda agregada dinámica",
                     "más inflación lleva al banco central a subir la tasa real y la demanda baja; ε es el "
                     "choque de demanda.",
                     fuente=Fuente(1052, "606", 607, "En palabras, establece que la produc",
                                   "(DAD)"), numero="(DAD)",
                     relacion="literal",
                     notacion="αθπ/(1 + αθY) → α; ε/(1 + αθY) → d"),
            Ecuacion("\\pi_t = \\pi_{t-1} + \\phi\\,(Y_t-\\bar Y) + v_t",
                     "la oferta agregada dinámica",
                     "la inflación de ayer se hereda; la brecha y el choque de costos la mueven.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(OAD)"), numero="(OAD)",
                     relacion="literal",
                     notacion="φ → λ; v → s"),
        ],
        intuicion=("Lo que distingue a los dos choques es adónde vuelve el producto. En la base, un choque "
         "de productividad de +3 % sube el producto 2.7 % y, dieciséis períodos después, aún está "
         "1.5 % arriba; el de demanda lo sube 1.85 % y, al terminar, lo deja 0.6 % por debajo del "
         "nivel natural, al que vuelve poco a poco. Con ρ = 1 el de productividad no se apaga: de "
         "2.1 % sube a 2.3 % a los dieciséis períodos y a 2.4 % a la larga. Por eso, ante una "
         "caída de demanda, hay un nivel natural intacto al que volver, y ante una de "
         "productividad, no."),
        equilibrio=("El producto del choque de productividad vuelve a 100 solo si ρ < 1, y tarda; el de "
         "demanda vuelve siempre al nivel natural inicial (comprobado a 60 períodos)."),
        limitaciones=[
            "En tiempo real no se sabe cuál de los dos es: el modelo los separa por construcción.",
            "Sin histéresis: una recesión de demanda larga no daña aquí el nivel natural (m16).",
            ("Dos modelos en un gráfico: el ciclo real no tiene inflación y la AD-AS dinámica no tiene"
             " capital."),
            "Con la calibración de las obras: no son datos.",
        ],
        evolucion=("Aplica el ciclo real (m57-m58) y el nivel natural (m22, m29) a la comparación con la "
         "demanda (m81, m91). El nivel 12 pregunta lo mismo con datos del Perú: cuánto de un "
         "frenazo es cíclico (m89) y cuánto de tendencia (m97)."),
        fuentes=[Fuente(378, "197", 219, "is assumed to follow a first-order autoregressive process",
                        "la productividad como proceso persistente"),
                 Fuente(1052, "561", 562, "Los desplazamientos de la demanda agregada provocan fluctuaciones a corto plazo",
                        "el choque de demanda, que se revierte")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "212", 234, "The effects of a 1 percent technology shock on the paths of output",
                                       "la senda de Y tras el choque de tecnología"),
                                "FIGURE 5.3",
                                ejes="período en abscisas; producto en ordenadas",
                                como="La senda del producto tras el choque de productividad; se añade la de un "
                                     "choque de demanda del mismo tamaño.")],
    ),
    escenarios=[
        Escenario("reforma_estructural", "shock positivo permanente (+3, ρ=1)",
                  {"shock": 3.0, "rho": 1.0},
                  ("el producto sube 2.1% al impacto y 2.3% a los dieciséis períodos: con ρ = 1 el nivel "
                   "natural sube y no vuelve."),
                  cadena=["productividad +3% permanente",
                          "sube el nivel natural (m22, m29)",
                          "producto +2.1% al impacto",
                          "el capital se acumula",
                          "+2.3% a los 16 períodos"],
                  fuente=Fuente(1052, "610", 611, "tanto la curva de demanda agregada dinámica como",
                                "sube el nivel natural")),
        Escenario("desastre_productivo", "shock negativo permanente (−3)",
                  {"shock": -3.0, "rho": 1.0},
                  ("el producto cae 2.1% y a los dieciséis períodos está 2.3% abajo: bajó el nivel natural. "
                   "La caída de demanda del mismo tamaño, en cambio, ya se ha revertido (0.3% por encima)."),
                  cadena=["productividad −3% permanente",
                          "baja el nivel natural (m22)",
                          "producto −2.1% al impacto",
                          "el capital se reduce",
                          "−2.3% a los 16 períodos"],
                  fuente=Fuente(1052, "611", 612, "Los desplazamientos simultáneos de la oferta y la demanda aumentan",
                                "al revés: baja el nivel natural")),
        Escenario("confundir_con_demanda", "shock transitorio (ρ=0.5): parece demanda",
                  {"shock": -3.0, "rho": 0.5},
                  ("cae 3.3% al impacto y a los dieciséis períodos casi nada queda (−0.05%): un choque de "
                   "productividad transitorio se apaga solo, como el de demanda, y por la senda sola es "
                   "difícil distinguirlos."),
                  cadena=["productividad −3% con ρ = 0.5",
                          "producto −3.3% al impacto",
                          "se apaga casi todo en pocos períodos",
                          "−0.05% a los 16 períodos",
                          "se parece a un choque de demanda"],
                  fuente=Fuente(378, "206", 228, "two-thirds of the initial effect is gone after three periods",
                                "un choque transitorio revierte solo")),
    ],
    verificaciones=[
        Verificacion("el choque de productividad persiste (m22)", _v_mueve_potencial),
        Verificacion("el choque de demanda vuelve al nivel natural", _v_demanda_revierte),
        Verificacion("una caída de productividad deja el producto abajo", _v_respuesta_opuesta),
        Verificacion("permanente mueve más que transitorio (m29)", _v_permanente_vs_transitorio),
    ],
    notas=("Tras un choque de demanda el producto vuelve al nivel natural; tras uno de productividad"
     " permanente, no."),
)
