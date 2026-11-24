"""simuladores/macro/modelos/nivel_10/m80_crisis_sistemica.py — crisis sistémica: contagio en red (nivel 10, cierre).

La quiebra de un banco no se queda en él: sus deudas impagas son activos de
OTROS bancos (exposición interbancaria). Un shock a un nodo se propaga por
la red — la espiral de m79, ahora entre instituciones.
Red circular de N bancos, cada uno con capital E y exposición cruzada w:
  si el banco i quiebra, transmite (1−recup)·deuda al siguiente;
  el siguiente quiebra si esa pérdida supera su capital E.
Es la cadena de crédito de Allen y Gale (2000), por Freixas y Rochet (1722, pp. 239-241): con crédito diversificado, el
mismo golpe se reparte entre los N − 1 bancos restantes.
Procedencia: Freixas y Rochet (1722) y Blanchard (9910), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cascada(p):
    """Propaga la quiebra por una red circular; devuelve cuántos bancos caen."""
    N = int(round(p["N"]))
    E = p["E"]                                          # capital de cada banco
    exposicion = p["w"] * (1 - p["recup"] / 100)        # pérdida transmitida por quiebra
    quebrados = [False] * N
    # shock inicial: el banco 0 quiebra
    frontera = [0]
    quebrados[0] = True
    while frontera:
        i = frontera.pop()
        vecino = (i + 1) % N
        # el vecino recibe la exposición; quiebra si supera su capital (y no es el origen)
        if not quebrados[vecino] and exposicion > E:
            quebrados[vecino] = True
            frontera.append(vecino)
    return sum(quebrados), exposicion


def _curvas(p):
    caidos, exposicion = _cascada(p)
    N = int(round(p["N"]))
    # barras: capital de un banco vs exposición recibida; y el conteo de la cascada
    cats = ["capital $E$\nde un banco", "pérdida transmitida\n$(1{-}rec)w$",
            "bancos caídos\n(de " + str(N) + ")"]
    vals = [p["E"], exposicion, float(caidos)]
    cols = [config.AZUL2, config.ROJO, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"exposición transmitida = {exposicion:.1f} "
                          f"{'>' if exposicion > p['E'] else '≤'} capital {p['E']:.1f}\n"
                          f"cascada: {caidos} de {N} bancos "
                          f"({'SISTÉMICA' if caidos > N / 2 else 'contenida'})\n"
                          "la quiebra de uno es el activo impago de otro")}


def _resultados(p):
    caidos, exposicion = _cascada(p)
    N = int(round(p["N"]))
    return {"bancos caídos": float(caidos),
            "de un total de": float(N),
            "fracción del sistema (%)": 100 * caidos / N,
            "capital por banco E": p["E"],
            "exposición transmitida (1−rec)·w": exposicion,
            "¿supera el capital? (contagia)": 1.0 if exposicion > p["E"] else 0.0}


def _ecuaciones_calibradas(p):
    _, exposicion = _cascada(p)
    return [f"$exposición = (1-{p['recup'] / 100:.2f})\\times{p['w']:.0f} = {exposicion:.1f}$",
            f"$contagia \\iff {exposicion:.1f} > E = {p['E']:.0f}$"]


_P0 = {"N": 8.0, "E": 10.0, "w": 25.0, "recup": 40.0}


def _v_contagio_condicion():
    caidos, exposicion = _cascada(_P0)
    contagia = exposicion > _P0["E"]
    return (contagia and caidos > 1) or (not contagia and caidos == 1), \
        (f"el contagio ocurre sii la exposición ({exposicion:.1f}) supera el capital ({_P0['E']:.0f}): "
         f"cayeron {caidos} bancos — el umbral de quiebra en cadena")


def _v_capital_frena():
    c1, _ = _cascada(dict(_P0, E=10.0))
    c2, _ = _cascada(dict(_P0, E=20.0))
    return c2 < c1, \
        (f"más capital por banco frena la cascada ({c1}→{c2} caídos): el colchón "
         "de cada banco protege al sistema (Freixas y Rochet, p. 239)")


def _v_recuperacion_aisla():
    c1, _ = _cascada(dict(_P0, recup=40.0))
    c2, _ = _cascada(dict(_P0, recup=80.0))
    return c2 < c1, \
        (f"mayor recuperación de activos quebrados (40%→80%) contiene el contagio "
         f"({c1}→{c2}): cómo se resuelve la quiebra decide si se propaga")


def _v_shock_aislado():
    c, exposicion = _cascada(dict(_P0, w=8.0))          # exposición baja
    return c == 1, \
        (f"con poca exposición (w = 8), la pérdida transmitida es {exposicion:.1f}, menor que el capital: "
         "la quiebra queda aislada (1 banco)")


MODELO = Modelo(
    id="m80", nivel=10,
    nombre="Crisis sistémica (contagio en red)",
    xlabel="", ylabel="Capital, exposición y cascada",
    parametros=[
        Parametro("w", _P0["w"], 5, 50, 5, "Exposición interbancaria w", grupo="exposición",
                  definicion="lo que cada banco debe al siguiente: el canal del contagio", unidad="u.m."),
        Parametro("E", _P0["E"], 5, 30, 2.5, "Capital por banco E", grupo="resiliencia",
                  definicion="el colchón que decide si el contagio se detiene", unidad="u.m."),
        Parametro("recup", _P0["recup"], 20, 90, 10, "Recuperación de quiebras (%)", grupo="resolución",
                  definicion="cuánto se salva de un banco quebrado (resolución ordenada)", unidad="%"),
        Parametro("N", _P0["N"], 4, 16, 1, "Número de bancos N", grupo="red", unidad="bancos",
                  definicion="cuántos bancos forman la red circular"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuándo la quiebra de UN banco tumba al sistema entero — y por qué importa cómo está repartida la deuda?",
        variables=[("w", "exposición cruzada — el canal del contagio"),
                   ("E", "capital por banco — el cortafuegos"),
                   ("cascada", "cuántos caen: contenida o sistémica")],
        derivacion=["pérdida\\;del\\;vecino:\\;\\epsilon = (1-rec)\\,w",
                    "vecino\\;quiebra \\iff (1-rec)\\,w > E",
                    "en\\;la\\;cadena\\;todos\\;reciben\\;lo\\;mismo: \\;(1-rec)\\,w > E \\Rightarrow N\\;bancos,\\;"
                    "si\\;no,\\;1",
                    "diversificada:\\; \\frac{\\epsilon}{N-1} \\leq E \\iff (1-rec)\\,w \\leq (N-1)\\,E"],
        contexto=("El nivel de crisis termina donde los riesgos de cada banco se "
                  "vuelven del sistema: sus deudas impagas son activos de otros "
                  "bancos, y un golpe a uno (m71-m79) se propaga por la red de "
                  "exposiciones. Freixas y Rochet (1722, p. 239) resumen lo que "
                  "comparten los modelos de Allen y Gale (2000) y de Freixas, "
                  "Parigi y Rochet (2000): el colchón de cada banco es clave; "
                  "cómo se resuelve una quiebra decide si se propaga; las "
                  "tenencias cruzadas son esenciales para la crisis; y la "
                  "arquitectura importa: un sistema donde cada banco se financia "
                  "con uno solo es más frágil que uno con fuentes diversificadas."),
        autores=("Allen y Gale (2000) y Freixas, Parigi y Rochet (2000), por el manual de Freixas y Rochet."),
        supuestos=[
            "Red circular: cada banco debe solo al siguiente, la cadena de la obra. El crédito diversificado se da como ecuación, no se simula.",
            "Contagio solo por exposición directa (deudas impagas): el contagio por INFORMACIÓN (pánico, m73) y por precios comunes (fire sale, m79) son canales adicionales.",
            "Capital igual en todos los bancos: por eso la cascada cae entera o no pasa del primero.",
        ],
        ecuaciones=[
            Ecuacion("(1 - rec)\\,w > E \\Rightarrow contagio", "el umbral de la cascada",
                     "el vecino cae si la pérdida heredada supera su capital: el contagio es "
                     "digital (se detiene o arrasa) según ese umbral (verificado).",
                     fuente=Fuente(1722, "240", 265, "For bankruptcy and propagation to occur, banks have to have a high level of debt",
                                   "deuda alta y poco colchón"), numero="s. n.",
                     notacion="w: lo que un banco debe al siguiente",
                     relacion="algebra",
                     pasos="lo que no se recupera de la deuda impaga es (1 − rec)·w, con rec la tasa de "
                           "recuperación (p. 302); un banco es insolvente si la pérdida supera su capital "
                           "(Blanchard, 9910, p. 118): (1 − rec)w > E"),
            Ecuacion("pérdida_{cadena} = \\epsilon \\;>\\; pérdida_{diversificada} = \\frac{\\epsilon}{N-1}",
                     "la arquitectura importa",
                     "si cada banco debe a todos por igual, el golpe se reparte: el mismo colchón frena un "
                     "choque que la cadena propagaría entero.",
                     fuente=Fuente(1722, "241", 266, "for bank 3 in the first case and only to a shock of",
                                   "ε en la cadena y ε/2 con crédito diversificado"), numero="s. n.",
                     relacion="algebra",
                     pasos="la obra compara con tres bancos: ε en la cadena y ε/2 repartido entre los otros dos; "
                           "con N bancos, entre los N − 1 restantes"),
        ],
        intuicion=("En un sistema conectado, la estabilidad depende de lo "
                   "que otros deben: el capital de cada banco protege también al "
                   "siguiente, porque la cadena se corta donde la pérdida heredada "
                   "cabe en el colchón. En la cadena, el golpe de 15 llega entero "
                   "al vecino y, con E = 10, caen los ocho; repartido entre los "
                   "otros siete sería 2.1 para cada uno y no caería ninguno más."),
        equilibrio=("Cascada determinista: se detiene (contenida) o arrasa "
                    "(sistémica) según el umbral (1−rec)w vs E, verificado en ambos "
                    "regímenes. La transición entre 'contenida' y 'sistémica' es "
                    "abrupta: o cae uno o caen todos."),
        limitaciones=[
            "Un solo canal de contagio (exposición directa): el pánico (m73) y la caída de precios (m79) quedan fuera.",
            "Topología simple y bancos iguales: ningún nodo pesa más que otro.",
            "Estático: sin banco central que inyecte liquidez, la política que discuten los dos artículos de la obra (p. 240).",
        ],
        evolucion=("Cierra el nivel de crisis después de sus otros mecanismos: "
                   "balance frágil (m71), detonante (m72), pánico (m73-m76), ajuste "
                   "externo (m75, m77), trampa (m78) y acelerador (m79), ahora en "
                   "red. El nivel 11 pasa a los choques (m81, m87) y el 12 al Perú "
                   "(m110)."),
        fuentes=[Fuente(1722, "239", 264, "Contagion and systemic risk are explored by Allen and Gale (2000)",
                        "el contagio por deudas interbancarias"),
                 Fuente(1722, "241", 266, "The extent of the contagion will also depend on the architecture of interbank",
                        "que la red decide hasta dónde llega")],
        graficos=[FuenteGrafica("deriva", Fuente(1722, "240", 265, "For bankruptcy and propagation to occur, banks have to have a high level of debt",
                                       "el umbral del colchón"),
                                "Figure 7.3",
                                ejes="concepto en abscisas; valor en ordenadas",
                                como="Barras del capital, la pérdida transmitida y los bancos caídos en la cadena "
                                     "de crédito de la figura 7.3 (p. 241), que la obra dibuja como red.",
                                busqueda=[1722, 9910])],
    ),
    escenarios=[
        Escenario("cascada_sistemica", "exposición muy alta (w=35) con capital normal",
                  {"w": 35.0, "E": 10.0},
                  "la quiebra de un banco arrastra a los ocho: la exposición "
                  "transmitida (21) supera el capital (10) y el contagio no se "
                  "detiene.",
                  cadena=["un banco quiebra (m71-m79)", "su deuda impaga golpea al vecino",
                          "(1−rec)w > E: el vecino cae", "que golpea al siguiente",
                          "cascada por la red", "crisis sistémica"],
                  fuente=Fuente(1722, "240", 265, "The mechanism continues until all banks",
                                "la cascada en la cadena de crédito")),
        Escenario("cortafuegos_de_capital", "más capital por banco (E=20)",
                  {"E": 20.0},
                  "la cascada se detiene en el primer banco: capital suficiente para "
                  "absorber la exposición heredada (15 < 20).",
                  cadena=["un banco quiebra", "el vecino hereda la pérdida",
                          "pero E > exposición: aguanta", "el contagio se detiene",
                          "el colchón individual salva al sistema"],
                  fuente=Fuente(1722, "239", 264, "is a key determinant of contagion",
                                "el colchón detiene el contagio")),
        Escenario("resolucion_ordenada", "recuperación alta (80%): sin fire sale",
                  {"recup": 80.0},
                  "si se recupera el 80 %, la pérdida transmitida baja de 15 a 5 y el "
                  "contagio se detiene: importa cómo se resuelve la quiebra.",
                  cadena=["banco quiebra", "resolución ordenada (no fire sale, m79)",
                          "se recupera el 80% de sus activos", "poca pérdida transmitida",
                          "el vecino aguanta", "contagio contenido"],
                  fuente=Fuente(1722, "239", 264, "in which the failure of a bank is resolved has an impact on the propaga",
                                "cómo se resuelve la quiebra")),
        Escenario("sistema_desconectado", "baja exposición cruzada (w=8)",
                  {"w": 8.0},
                  "la pérdida transmitida (4.8) cabe en el capital (10) y la quiebra queda aislada: "
                  "sin tenencias cruzadas grandes no hay cadena.",
                  cadena=["poca exposición interbancaria", "la quiebra no transmite lo suficiente",
                          "el vecino absorbe 4.8 con su capital de 10", "queda en 1 banco"],
                  fuente=Fuente(1722, "239", 264, "The system of cross-holdings of assets and liabilities among banks",
                                "menos exposiciones cruzadas, menos propagación")),
    ],
    verificaciones=[
        Verificacion("contagio sii exposición > capital", _v_contagio_condicion),
        Verificacion("más capital frena la cascada", _v_capital_frena),
        Verificacion("resolución ordenada aísla el contagio", _v_recuperacion_aisla),
        Verificacion("poca exposición contiene el choque", _v_shock_aislado),
    ],
    notas="El capital de cada banco protege también al siguiente; repartir la deuda reparte el golpe.",
)
