"""simuladores/macro/modelos/nivel_04/m21_oferta_corto_plazo.py — oferta agregada de corto plazo (SRAS) — nivel 4.

  P = Pe + λ·(Y − Y*)
La posición de la curva la fija Pe (el precio esperado al negociar contratos);
su pendiente λ, cuánto responden los precios (menos λ, más rigidez nominal). dPe desplaza la SRAS: ese
desplazamiento ES el mecanismo del ajuste al largo plazo (m25).

Procedencia: Mankiw (1052, cap. 14), que la deduce de dos modelos: precios
rígidos e información imperfecta (Lucas). Calibración: decisión de diseño didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _p(Y, pe, p):
    return pe + p["lam"] * (Y - p["Ystar"])


def _curvas(p):
    Y = np.linspace(500, 900, 200)
    lras_p = np.linspace(_p(500, p["Pe"], p), _p(900, p["Pe"] + p["dPe"], p), 2)
    return {"lineas": {"SRAS: $P = P^e + \\lambda(Y-Y^*)$": (Y, _p(Y, p["Pe"], p), config.VERDE),
                       "SRAS con $P^e$ mayor ($dP^e$)": (Y, _p(Y, p["Pe"] + p["dPe"], p), config.ROJO),
                       "LRAS ($Y=Y^*$, referencia)": (np.full(2, p["Ystar"]), lras_p, config.GRIS)},
            "puntos": [(p["Ystar"], p["Pe"], f"$(Y^*,\\,P^e)$")],
            "anotacion": (f"pendiente $\\lambda = {p['lam']:.3f}$\n"
                          f"$P(Y^*) = P^e = {p['Pe']:.2f}$\n"
                          f"$dP^e = {p['dPe']:+.2f}$ desplaza la curva verticalmente")}


def _resultados(p):
    return {"P en Y* (= Pe)": _p(p["Ystar"], p["Pe"], p),
            "P con brecha +50": _p(p["Ystar"] + 50, p["Pe"], p),
            "P con brecha −50": _p(p["Ystar"] - 50, p["Pe"], p),
            "pendiente λ": p["lam"],
            "desplazamiento vertical por dPe": p["dPe"]}


def _ecuaciones_calibradas(p):
    return [f"$P = {p['Pe']:.2f} + {p['lam']:.3f}\\,(Y - {p['Ystar']:.0f})$",
            f"$P' = {p['Pe'] + p['dPe']:.2f} + {p['lam']:.3f}\\,(Y - {p['Ystar']:.0f})$",
            f"$P(Y^* + 50) = {_p(p['Ystar'] + 50, p['Pe'], p):.2f}$"]


_P0 = {"Pe": 2.0, "dPe": 0.3, "lam": 0.004, "Ystar": 700.0}


def _v_ancla():
    return abs(_p(_P0["Ystar"], _P0["Pe"], _P0) - _P0["Pe"]) < 1e-12, \
        "en Y=Y* el precio efectivo iguala al esperado: sin sorpresas, sin brecha"


def _v_desplazamiento():
    d = _p(650.0, _P0["Pe"] + _P0["dPe"], _P0) - _p(650.0, _P0["Pe"], _P0)
    return abs(d - _P0["dPe"]) < 1e-12, f"dPe={_P0['dPe']} sube la curva exactamente eso, a cualquier Y"


def _v_pendiente():
    pend = (_p(800.0, _P0["Pe"], _P0) - _p(600.0, _P0["Pe"], _P0)) / 200.0
    return abs(pend - _P0["lam"]) < 1e-12, f"pendiente = λ = {pend:.4f}"


MODELO = Modelo(
    id="m21", nivel=4,
    nombre="Oferta agregada de corto plazo (SRAS)",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("dPe", _P0["dPe"], -0.6, 0.8, 0.05, "Cambio del precio esperado dPe",
                  grupo="choque", unidad="índice",
                  definicion="cambio del precio esperado; desplaza la SRAS verticalmente"),
        Parametro("lam", _P0["lam"], 0.001, 0.02, 0.001, "Pendiente λ (respuesta de los precios)",
                  grupo="oferta agregada", unidad="índice por u.m.",
                  definicion="cuánto suben los precios por unidad de producto sobre el potencial (menos λ, más "
                             "rigidez)"),
        Parametro("Pe", _P0["Pe"], 1.0, 3.5, 0.1, "Precio esperado Pe", grupo="oferta agregada", unidad="índice",
                  definicion="nivel de precios que esperaban los contratos; posición de la SRAS"),
        Parametro("Ystar", _P0["Ystar"], 550, 850, 10, "Producto potencial Y*",
                  grupo="oferta agregada", unidad="u.m.",
                  definicion="producto potencial: ancla de largo plazo"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué producir más exige precios más altos solo en el corto plazo?",
        contexto=("¿Por qué producir MÁS exige precios más altos solo en el corto "
                  "plazo? Porque hay precios y contratos fijados con expectativas, "
                  "esperando Pe. Cuando la demanda sorprende, las empresas ajustan "
                  "cantidades y algo de precios. Mankiw (1052, cap. 14) llega a esta "
                  "ecuación por dos caminos: los precios rígidos de parte de las empresas y "
                  "la información imperfecta, que confunde temporalmente el alza del nivel "
                  "de precios con la del precio propio."),
        autores=("Mankiw (1052, cap. 14); el modelo de información imperfecta es de Lucas. Es la "
                 "hermana del lado de precios de la Phillips (m13)."),
        supuestos=[
            "Pe está DADO dentro del período: los contratos ya se firmaron (la revisión de Pe entre períodos es m25).",
            "λ constante: el grado de rigidez no depende del tamaño ni del signo del shock (dudoso con inflación alta).",
            "Y* exógeno aquí (lo produce m22).",
        ],
        ecuaciones=[
            Ecuacion("P = P^e + \\lambda\\,(Y - Y^*)", "SRAS",
                     "en Y* no hay sorpresas (P=Pe); producir sobre el potencial exige exprimir recursos y pagar más "
                     "— λ traduce la brecha en presión de precios.",
                     fuente=Fuente(1052, "562", 563, "formulemos la ecuación de oferta agregada de la forma siguiente",
                                   "P = EP + (1/α)(Y − Ȳ)"), numero="s. n.",
                     relacion="literal",
                     notacion="1/α → λ; EP → Pe; Ȳ → Y*"),
            Ecuacion("\\lambda \\to 0: P = P^e \\;\\mathrm{(keynesiano)} \\;;\\; \\lambda \\to \\infty: Y = Y^* \\;\\mathrm{(clásico)}",
                     "los dos extremos",
                     "λ=0 es el mundo de precios fijos de los niveles 1-2; λ→∞ es la LRAS vertical (m22): la SRAS "
                     "interpola entre las dos escuelas.",
                     fuente=Fuente(1052, "562", 563, "formulemos la ecuación de oferta agregada de la forma siguiente",
                                   "P = EP + (1/α)(Y − Ȳ)"), numero="s. n.",
                     relacion="algebra",
                     pasos="en P = EP + (1/α)(Y − Ȳ), con 1/α → 0 queda P = EP (precios fijos) y, dividida entre "
                           "1/α, con 1/α → ∞ queda Y = Ȳ",
                     notacion="1/α → λ; Ȳ → Y*"),
        ],
        intuicion=("La SRAS es una curva de SORPRESAS: solo se está fuera de (Y*, Pe) "
                   "si el precio efectivo difiere del esperado. Por eso su posición se "
                   "mueve con las expectativas: cada vez que Pe se revisa al alza, "
                   "producir cualquier Y cuesta más — la curva sube. Ese "
                   "desplazamiento, repetido, es el ajuste hacia el largo plazo."),
        equilibrio=("Como IS o LM, la SRAS sola no determina nada: aporta la relación "
                    "de oferta que la AD (m20) necesita para fijar (Y, P) en m23."),
        limitaciones=[
            "λ y Pe son formas reducidas: los microfundamentos rivales (precios rígidos, información imperfecta) predicen pendientes por razones distintas, que aquí se resumen en un número.",
            "Rigidez simétrica: la curva responde igual al alza que a la baja.",
            "Con inflación alta las empresas ajustan más a menudo sus precios y λ crece (Mankiw, 1052, p. 558-559).",
        ],
        evolucion=("m22 aporta la LRAS (el ancla de largo plazo), m23 junta AD+SRAS+"
                   "LRAS, y m25 pone a Pe en movimiento (Pe_{t+1}=P_t) para mostrar la "
                   "autocorrección. La versión con inflación (no niveles) y "
                   "expectativas racionales es la Phillips nuevo keynesiana (m55)."),
        variables=[
            ("P", "nivel de precios — endógena para cada Y"),
            ("Y", "producto — recorre la curva"),
            ("Pe", "precio esperado — exógena"),
            ("Y*, λ", "producto potencial y pendiente — parámetros"),
        ],
        derivacion=[
            "Y = Y^* + \\alpha\\,(P - P^e)",
            "P = P^e + \\lambda\\,(Y - Y^*), \\quad \\lambda = \\frac{1}{\\alpha}",
            "Y = Y^* \\;\\Rightarrow\\; P = P^e",
            "\\Delta P|_Y = \\Delta P^e",
        ],
        fuentes=[Fuente(1052, "552", 553, "Ese destino final es una ecuación de oferta agregada a corto plazo de la forma",
                        "Y = Ȳ + α(P − EP); aquí P = Pe + λ(Y − Y*) con λ = 1/α"),
                 Fuente(1052, "559", 560, "que una variación de EP desplazaría la curva",
                        "un cambio del precio esperado desplaza la SRAS")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "560", 561, "La curva de oferta agregada a corto plazo",
                                       "OACP, OALP y el punto P = EP"),
                                "Figura 14.1",
                                ejes="renta Y en abscisas; nivel de precios P en ordenadas",
                                como="La recta creciente que corta la vertical de Ȳ en P = EP; se añade la curva "
                                     "con otro EP.")],
    ),
    escenarios=[
        Escenario("expectativas_al_alza", "los contratos se firman esperando más inflación (dPe=+0.5)",
                  {"dPe": 0.5},
                  "la SRAS entera sube 0.5: a cada Y, el precio es 0.5 mayor — así un alza "
                  "esperada de precios se propaga aunque la demanda no cambie.",
                  cadena=["↑Pe (contratos esperan precios más altos)", "producir cualquier Y cuesta más",
                          "SRAS → arriba en dPe", "en Y*, P sube lo mismo que Pe"],
                  fuente=Fuente(1052, "559", 560, "pectativas dadas EP y que una variación de EP desplazaría la curva",
                                "sube EP, sube la curva")),
        Escenario("desinflacion_creible", "expectativas a la baja (dPe=−0.3)",
                  {"dPe": -0.3},
                  "una promesa creíble de menos inflación BAJA la SRAS (−0.3 a cada Y): la "
                  "credibilidad (m41) ahorra recesión.",
                  cadena=["↓Pe creíble", "los contratos se firman más baratos",
                          "SRAS → abajo", "desinflar con menos recesión (m40-m41)"],
                  fuente=Fuente(1052, "573", 574, "un cambio de política monetaria o fiscal altera las expectativas",
                                "una política creída baja la inflación esperada")),
        Escenario("oferta_flexible", "λ pequeño (0.002): precios lentos, cantidades rápidas",
                  {"lam": 0.002},
                  "mundo más keynesiano: una brecha de +50 sube P a 2.10 y no a 2.20.",
                  cadena=["↓λ", "los precios responden poco a la brecha",
                          "SRAS más plana"],
                  fuente=Fuente(1052, "559", 560, "la curva de oferta agregada a corto plazo es relativamente plana",
                                "curva plana: la demanda se refleja poco en los precios")),
    ],
    verificaciones=[
        Verificacion("ancla: P(Y*) = Pe", _v_ancla),
        Verificacion("dPe desplaza la curva exactamente dPe", _v_desplazamiento),
        Verificacion("pendiente = λ", _v_pendiente),
    ],
    notas="La posición de la SRAS son las expectativas: moverlas es el mecanismo del largo plazo (m25).",
)
