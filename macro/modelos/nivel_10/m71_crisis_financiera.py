"""simuladores/macro/modelos/nivel_10/m71_crisis_financiera.py — crisis financiera: apalancamiento y desapalancamiento (nivel 10).

El balance apalancado y su fragilidad. Un intermediario con activos A,
deuda D y capital E = A − D opera con apalancamiento  λ = A/E.
Una caída del valor de activos de fracción `shock` golpea TODO al capital
(la deuda es fija):  E' = E − shock·A = A(1/λ − shock).
  apalancamiento nuevo:  λ' = A' / E' = (1−shock)/(1/λ − shock)
  pérdida de capital amplificada:  ΔE/E = −shock·λ   (¡×λ!)
Para restaurar λ objetivo con capital caído hay que VENDER activos:
ventas = A' − λ_obj·E' — y si todos venden, el precio cae más (fire sale):
el desapalancamiento es contractivo (adelanta m79).

Procedencia: Blanchard (Calibre 9910, pp. 118-119), en la biblioteca;
calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _balance(p):
    A, E = p["A"], p["A"] / p["lam"]
    D = A - E
    perdida = p["shock"] / 100 * A
    E1 = E - perdida
    A1 = (1 - p["shock"] / 100) * A
    lam1 = A1 / E1 if E1 > 0 else float("inf")
    ventas = A1 - p["lam_obj"] * E1 if E1 > 0 else A1
    return dict(A=A, E=E, D=D, E1=E1, A1=A1, lam1=lam1,
                ventas=max(0.0, ventas), perdida=perdida)


def _curvas(p):
    b = _balance(p)
    cats = ["capital $E$\ninicial", "pérdida\n$shock{\\cdot}A$", "capital $E'$\ntras shock",
            "ventas para\ndesapalancar"]
    vals = [b["E"], -b["perdida"], b["E1"], b["ventas"]]
    cols = [config.AZUL2, config.ROJO, config.DORADO, config.VERDE]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"$\\lambda = {p['lam']:.0f}$ → una caída de {p['shock']:.0f}% "
                          f"borra {p['shock'] / 100 * p['lam'] * 100:.0f}% del capital\n"
                          + (f"$\\lambda' = {b['lam1']:.1f}$ (más frágil)\n" if b["E1"] > 0
                             else "$E' \\leq 0$: INSOLVENTE\n") +
                          "el desapalancamiento vende — y el precio cae más (m79)")}


def _resultados(p):
    b = _balance(p)
    return {"capital inicial E": b["E"],
            "apalancamiento λ = A/E": p["lam"],
            "pérdida de capital (ΔE/E, %)": -p["shock"] * p["lam"],
            "capital tras shock E'": b["E1"],
            "razón de capital E'/A' (%)": 100 * b["E1"] / b["A1"],
            "activos a vender para desapalancar": b["ventas"]}


def _ecuaciones_calibradas(p):
    b = _balance(p)
    return [f"$E = A/\\lambda = {b['A']:.0f}/{p['lam']:.0f} = {b['E']:.1f}$",
            f"$\\Delta E/E = -shock\\cdot\\lambda = -{p['shock']:.0f}\\%\\times{p['lam']:.0f} "
            f"= {-p['shock'] * p['lam']:.0f}\\%$",
            f"$\\lambda' = {b['lam1']:.1f}$" if b["E1"] > 0 else "$E' \\leq 0$: insolvente, $\\lambda'$ no existe"]


_P0 = {"A": 1000.0, "lam": 20.0, "shock": 3.0, "lam_obj": 20.0}


def _v_amplificacion():
    b = _balance(_P0)
    dEE = (b["E1"] - b["E"]) / b["E"] * 100
    return abs(dEE - (-_P0["shock"] * _P0["lam"])) < 1e-9, \
        (f"una caída de activos de {_P0['shock']:.0f}% borra {-dEE:.0f}% del capital = shock×λ: "
         "el apalancamiento amplifica exactamente por su factor")


def _v_insolvencia():
    b = _balance(dict(_P0, shock=5.0))
    return b["E1"] <= 0, \
        (f"con λ=20, un shock de 5% (=1/λ) AGOTA el capital (E'={b['E1']:.0f}): "
         "la insolvencia llega cuando el shock alcanza 1/λ (el coeficiente de capital)")


def _v_desapalancar_vende():
    b0 = _balance(dict(_P0, shock=2.0))
    return b0["ventas"] > 0, \
        (f"tras un shock de 2%, restaurar λ objetivo exige VENDER {b0['ventas']:.0f} de activos: "
         "el ajuste de balance es contractivo — la semilla del fire sale (m79)")


def _v_solvente_sin_ventas():
    b = _balance(dict(_P0, shock=0.0, lam_obj=25.0))
    return abs(b["ventas"]) < 1e-9, \
        "sin shock y con λ objetivo mayor que el actual, no hay ventas forzadas: la calma antes"


MODELO = Modelo(
    id="m71", nivel=10,
    nombre="Crisis financiera (apalancamiento)",
    xlabel="", ylabel="Balance (u.m.)",
    parametros=[
        Parametro("lam", _P0["lam"], 2, 40, 1, "Apalancamiento λ = A/E", grupo="fragilidad",
                  definicion="activos por unidad de capital: >1/shock = insolvencia potencial"),
        Parametro("shock", _P0["shock"], 0, 8, 0.5, "Caída del valor de activos (%)", grupo="detonante", unidad="%",
                  definicion="caída del valor de los activos"),
        Parametro("A", _P0["A"], 200, 2000, 100, "Activos totales A", grupo="balance", unidad="u.m.",
                  definicion="activos del intermediario"),
        Parametro("lam_obj", _P0["lam_obj"], 10, 30, 1, "Apalancamiento objetivo", grupo="ajuste",
                  definicion="al que el intermediario quiere volver vendiendo"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué una caída pequeña del valor de los activos puede borrar TODO el capital de un banco — y por qué el ajuste empeora la caída?",
        variables=[("λ = A/E", "apalancamiento — el amplificador de pérdidas"),
                   ("E = A − D", "capital — el delgado colchón que absorbe TODO el shock"),
                   ("ventas", "el desapalancamiento — contractivo por diseño (m79)")],
        derivacion=["E = A - D, \\quad \\lambda = A/E",
                    "\\Delta E = -shock\\cdot A \\;\\Rightarrow\\; \\frac{\\Delta E}{E} = -shock\\cdot\\lambda",
                    "insolvencia \\iff shock \\geq 1/\\lambda"],
        contexto=("Un banco con activos 100 y capital 20 opera con apalancamiento 5; con capital 10, con 10: gana "
                  "más por unidad de capital y quiebra con una caída menor de sus activos (Blanchard, 9910, p. "
                  "118). Como la deuda es fija, la pérdida de valor golpea entera al capital, amplificada por λ: "
                  "con λ = 20, una caída de 3% borra el 60% del capital y una de 5% lo agota. Y el remedio, "
                  "vender para reducir λ, deprime más los precios si todos lo hacen a la vez (p. 119): las ventas "
                  "forzosas."),
        autores=("Blanchard (9910), el apalancamiento, la insolvencia y las ventas forzosas."),
        supuestos=[
            "Deuda de valor fijo (nominal): todo el riesgo lo absorbe el capital — el supuesto que crea la amplificación.",
            "Shock exógeno de una vez: la endogeneidad (fire sale que baja precios que fuerzan más ventas) es la ESPIRAL, aquí insinuada.",
            "Un intermediario aislado: el contagio y la red son m80.",
        ],
        ecuaciones=[
            Ecuacion("\\frac{\\Delta E}{E} = -shock\\cdot\\lambda", "la amplificación",
                     "el apalancamiento no crea el shock: lo MULTIPLICA — cada punto de caída de "
                     "activos son λ puntos de capital perdido (verificado exacto).",
                     fuente=Fuente(9910, "119", 143, "un banco ha elegido su coeficiente de apalancamiento preferido, el valor de sus activos",
                                   "activos de 100 a 90: el capital baja de 20 a 10"), numero="s. n.",
                     notacion="caída de 10 % × 5 = 50 % del capital: shock·λ",
                     relacion="algebra",
                     pasos="la obra: activo 100, capital 20 (λ = 5) y una caída de 10 deja el capital en 10: "
                           "ΔE/E = −(10/100)·(100/20); con una caída cualquiera, ΔE = −shock·A y A/E = λ"),
            Ecuacion("shock \\geq 1/\\lambda \\Rightarrow insolvencia", "el margen de seguridad",
                     "con λ=20 el colchón es 5%: esa es la distancia entre solvente e insolvente; por eso se "
                     "exige un coeficiente de capital (Basilea, 9910, p. 491).",
                     fuente=Fuente(9910, "118", 142, "cualquier caída del valor de sus activos por debajo de 90 volver",
                                   "con λ = 10, una caída de 10 % agota el capital"), numero="s. n.",
                     notacion="umbral 1/λ",
                     relacion="algebra",
                     pasos="insolvente si el activo cae por debajo del pasivo (p. 118): shock·A ≥ E, es decir, "
                           "shock ≥ E/A = 1/λ; el 10 de la obra da 10 %"),
        ],
        intuicion=("El apalancamiento amplifica en las dos direcciones: en el boom multiplica ganancias y en la "
                   "caída multiplica pérdidas. La trampa del desapalancamiento cierra el círculo: para volver al "
                   "λ objetivo hay que vender, vender baja los precios, precios bajos destruyen más capital, que "
                   "fuerza más ventas. Ese lazo, que m79 formaliza, convierte una caída en crisis."),
        equilibrio=("Balance contable exacto. Si el desapalancamiento baja los precios, la pérdida sigue "
                    "creciendo: es el lazo de m79."),
        limitaciones=[
            "Precios de activos exógenos: las ventas que bajan precios que fuerzan ventas están aquí solo en su "
            "primer paso (m79 cierra el lazo).",
            "Sin liquidez vs solvencia: un banco solvente puede caer por falta de liquidez (corrida, m73) — otra cara de la fragilidad.",
            "Un actor: el riesgo SISTÉMICO (correlación de balances, contagio) exige la red de m80.",
        ],
        evolucion=("Abre el nivel de crisis con el mecanismo común a casi todas: "
                   "el balance frágil. m72 le da un detonante (la burbuja que "
                   "revienta), m73 su versión de liquidez (la corrida), m79 cierra "
                   "el lazo precio-balance (acelerador financiero) y m80 lo pone en "
                   "red (sistémico)."),
        fuentes=[Fuente(9910, "118", 142, "se define como el cociente entre sus activos y su capital",
                        "λ = A/E"),
                 Fuente(9910, "119", 143, "un banco ha elegido su coeficiente de apalancamiento preferido, el valor de sus activos",
                        "la caída del activo golpea al capital y obliga a desapalancar")],
        graficos=[FuenteGrafica("deriva", Fuente(9910, "118", 142, "activos y su capital (o sea, la inversa del coeficiente",
                                       "λ = activos/capital y el balance"),
                                "100/20 = 5",
                                ejes="partidas del balance en abscisas; valor en ordenadas",
                                como="Barras del capital inicial, la pérdida, el capital que queda y las ventas para desapalancar, con la "
                                     "aritmética del Gráfico 6.4 (p. 118), que la obra dibuja como balance.",
                                busqueda=[9910, 1722, 378, 182])],
    ),
    escenarios=[
        Escenario("correccion_ordinaria", "una caída de activos de 4% con λ=20",
                  {"shock": 4.0},
                  "el 80% del capital evaporado por una caída de 4%: sin deuda (λ = 1) se habría perdido el 4%.",
                  cadena=["caída de 4% en activos", "la deuda no cede: todo al capital",
                          "ΔE/E = −80% (×λ)", "λ salta", "presión a vender (m79)"],
                  fuente=Fuente(9910, "119", 143, "un banco ha elegido su coeficiente de apalancamiento preferido, el valor de sus activos",
                                "el activo cae y el capital cae λ veces más")),
        Escenario("insolvencia", "el shock alcanza 1/λ: caída de 5%",
                  {"shock": 5.0},
                  "el capital se agota exacto: con λ = 20 basta una caída de 5%.",
                  cadena=["shock = 1/λ", "la pérdida iguala al capital",
                          "E' = 0: insolvencia", "nadie presta al insolvente (m73)",
                          "colapso o rescate"],
                  fuente=Fuente(9910, "118", 142, "cualquier caída del valor de sus activos por debajo de 90 volver",
                                "caída de 1/λ: capital cero")),
        Escenario("banca_conservadora", "la caída de 5% con λ=8",
                  {"lam": 8.0, "shock": 5.0},
                  "el capital cae 40% y el banco sigue solvente: menos apalancamiento es menos beneficio por "
                  "unidad de capital y menos riesgo de quiebra.",
                  cadena=["λ bajo (más capital)", "la misma caída de 5%", "ΔE/E = −40%",
                          "sigue solvente y no vende (λ' < objetivo)", "el capital compra resiliencia"],
                  fuente=Fuente(9910, "118", 142, "siendo inferior al de sus pasivos, lo que, a su vez, implica un mayor riesgo",
                                "con menos λ, menos riesgo de insolvencia")),
    ],
    verificaciones=[
        Verificacion("amplificación ΔE/E = −shock·λ exacta", _v_amplificacion),
        Verificacion("insolvencia cuando shock alcanza 1/λ", _v_insolvencia),
        Verificacion("desapalancar exige vender (contractivo)", _v_desapalancar_vende),
        Verificacion("sin shock ni presión, no hay ventas forzadas", _v_solvente_sin_ventas),
    ],
    notas="El apalancamiento amplifica en ambas direcciones. El lazo con el precio es m79.",
)
