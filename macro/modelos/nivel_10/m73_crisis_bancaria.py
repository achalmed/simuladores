"""simuladores/macro/modelos/nivel_10/m73_crisis_bancaria.py — corrida bancaria: Diamond-Dybvig (nivel 10).

El banco transforma plazos: pasivos LÍQUIDOS (depósitos a la vista) contra
activos ILÍQUIDOS (préstamos a largo). Con reserva fraccionaria r_res,
solo atiende retiros hasta  R = r_res·D  a valor pleno; más allá, liquida
préstamos a valor de remate (fracción ρ<1 por dólar).
DOS equilibrios (Diamond-Dybvig 1983):
  (1) confianza: solo los que necesitan liquidez retiran (fracción t ≤ r_res) → todos cobran;
  (2) pánico: TODOS retiran → el banco liquida a pérdida y no alcanza.
  valor recuperado por dólar en el pánico:  v = (R + ρ(D−R)) / D < 1
El seguro de depósitos elimina el equilibrio (2) haciendo
innecesario correr — sin gastar un centavo si nadie corre.

Procedencia: Freixas y Rochet (Calibre 1722, cap. 7), en la biblioteca, sobre
Diamond y Dybvig (1983). Calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _valores(p):
    D = p["D"]
    R = p["r_res"] / 100 * D                          # reservas líquidas
    iliquidos = D - R
    # valor recuperado si TODOS corren (pánico): reservas + remate de préstamos
    v_panico = (R + p["rho"] / 100 * iliquidos) / D
    # los primeros en la fila cobran completo hasta agotar reservas:
    frac_a_salvo = R / D
    # sin pánico: retira solo la fracción t que necesita el dinero; si supera las reservas, hay que rematar préstamos
    t = p["t"] / 100
    remate = max(0.0, t * D - R) / (p["rho"] / 100)
    v_confianza = min(1.0, max(0.0, iliquidos - remate) / ((1 - t) * D) if remate else 1.0)
    v_protegido = max(v_panico, p["cobertura"] / 100)        # lo que cobra quien espera si todos corren
    return dict(D=D, R=R, iliquidos=iliquidos, v_panico=v_panico,
                frac_a_salvo=frac_a_salvo, v_confianza=v_confianza, v_protegido=v_protegido)


def _curvas(p):
    v = _valores(p)
    cats = ["confianza\n(retira $t$)", "pánico\n(retira todo)",
            "valor $\\$1$\nen pánico", "con seguro\nde depósitos"]
    # quien espera: sin pánico, v_confianza (1 si t ≤ r_res); en pánico, v_panico; con seguro, al menos la cobertura
    vals = [v["v_confianza"], v["v_panico"], v["v_panico"], v["v_protegido"]]
    cols = [config.VERDE, config.ROJO, config.ROJO, config.AZUL2]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"reservas cubren solo {v['frac_a_salvo'] * 100:.0f}% de los depósitos\n"
                          f"en el pánico cada \\$1 recupera \\${v['v_panico']:.3f} "
                          f"(remate al {p['rho']:.0f}%)\n"
                          "dos equilibrios: la confianza es frágil, el pánico se autocumple")}


def _resultados(p):
    v = _valores(p)
    return {"depósitos D": v["D"],
            "reservas líquidas R = r_res·D": v["R"],
            "activos ilíquidos D−R": v["iliquidos"],
            "fracción cubierta por reservas (%)": v["frac_a_salvo"] * 100,
            "valor por $1 en el pánico": v["v_panico"],
            "valor de quien espera, sin pánico": v["v_confianza"],
            "valor de quien espera, en pánico con seguro": v["v_protegido"],
            "¿correr es equilibrio? (1 = sí)": 1.0 if v["v_protegido"] < 1 else 0.0,
            "pérdida por correr (1−v, %)": (1 - v["v_panico"]) * 100}


def _ecuaciones_calibradas(p):
    v = _valores(p)
    return [f"$R = {p['r_res']:.0f}\\%\\times{p['D']:.0f} = {v['R']:.0f}$",
            f"$v = \\frac{{{v['R']:.0f} + {p['rho'] / 100:.2f}\\times{v['iliquidos']:.0f}}}"
            f"{{{p['D']:.0f}}} = {v['v_panico']:.3f}$",
            f"$R + \\rho(D-R) = {v['R'] + p['rho'] / 100 * v['iliquidos']:.0f}"
            f"{'<' if v['v_panico'] < 1 else '='}{p['D']:.0f}$"]


_P0 = {"D": 1000.0, "r_res": 15.0, "rho": 50.0, "t": 15.0, "cobertura": 0.0}


def _fila(p, cuantos):
    """La ventanilla, depositante a depositante: se paga de las reservas y después rematando; devuelve (cobran, $ por quien espera)."""
    D = int(p["D"])
    caja, activos, cobran = p["r_res"] / 100 * D, D * (1 - p["r_res"] / 100), 0
    for _ in range(cuantos):
        if caja < 1 - 1e-9 and activos > 0:
            vende = min(activos, (1 - caja) / (p["rho"] / 100))
            activos, caja = activos - vende, caja + vende * p["rho"] / 100
        if caja < 1 - 1e-9:
            break
        caja, cobran = caja - 1, cobran + 1
    esperan = D - cuantos
    return cobran, (min(1.0, (activos + caja) / esperan) if esperan else 0.0)


def _v_dos_equilibrios():
    D = int(_P0["D"])
    v = _valores(_P0)
    _, espera = _fila(_P0, int(round(_P0["t"] / 100 * D)))          # solo retira quien lo necesita
    cobran, _ = _fila(_P0, D)                                       # corren todos
    mas = _valores(dict(_P0, t=40.0))["v_confianza"]
    _, espera40 = _fila(dict(_P0, t=40.0), int(0.40 * D))
    ok = (espera == 1.0 == v["v_confianza"] and abs(cobran / D - v["v_panico"]) < 1.5 / D and v["v_panico"] < 1.0
          and abs(espera40 - mas) < 2e-3)
    return ok, (f"pagando en ventanilla uno a uno: si solo retira t, quien espera cobra \\$1 (esperar es lo mejor); si corren "
                f"todos, cobran {cobran} de {D} (v = {v['v_panico']:.3f}) y lo mejor es correr: DOS equilibrios")


def _v_remate_castiga():
    v1 = _valores(dict(_P0, rho=70.0))["v_panico"]
    v2 = _valores(dict(_P0, rho=30.0))["v_panico"]
    return v2 < v1, \
        (f"cuanto más ilíquidos los activos (remate 30% vs 70%), peor el pánico "
         f"(v: {v1:.2f}→{v2:.2f}): la transformación de plazos ES la vulnerabilidad")


def _v_reservas_amortiguan():
    v1 = _valores(dict(_P0, r_res=15.0))["v_panico"]
    v2 = _valores(dict(_P0, r_res=40.0))["v_panico"]
    return v2 > v1, \
        (f"más reservas suavizan el pánico (v: {v1:.2f}→{v2:.2f}): la banca estrecha "
         "(100% reservas) elimina la corrida… y con ella la transformación de plazos")


def _v_seguro_sin_costo():
    """Con cobertura del 100 % correr deja de ser equilibrio y, sin corrida, nadie usa el seguro; con 99 % la corrida sigue."""
    clave = "¿correr es equilibrio? (1 = sí)"
    corre = {c: _resultados(dict(_P0, cobertura=c))[clave] for c in (0.0, 50.0, 99.0, 100.0)}
    cobran, espera = _fila(_P0, int(round(_P0["t"] / 100 * _P0["D"])))
    desembolso = _P0["D"] * (1 - _P0["t"] / 100) * max(0.0, 1 - espera)     # lo que el seguro pondría sin corrida
    pondria = _P0["D"] * (1 - _valores(_P0)["v_panico"])                     # y lo que costaría si corrieran
    return corre == {0.0: 1.0, 50.0: 1.0, 99.0: 1.0, 100.0: 0.0} and desembolso == 0.0 and pondria > 0, \
        (f"con 100% de cobertura correr ya no es equilibrio (con 99% sí): sin corrida el seguro paga {desembolso:.0f}, "
         f"aunque una corrida le costaría {pondria:.0f}")


MODELO = Modelo(
    id="m73", nivel=10,
    nombre="Crisis bancaria (corrida, Diamond-Dybvig)",
    xlabel="", ylabel="Valor recuperado por $1 depositado",
    parametros=[
        Parametro("r_res", _P0["r_res"], 5, 100, 5, "Reserva fraccionaria (%)", grupo="banco",
                  definicion="100% = banca estrecha, sin corrida ni transformación de plazos"),
        Parametro("rho", _P0["rho"], 20, 90, 5, "Valor de remate de activos (%)", grupo="iliquidez",
                  definicion="cuánto se recupera liquidando préstamos a la fuerza"),
        Parametro("D", _P0["D"], 500, 2000, 100, "Depósitos totales D", grupo="banco", unidad="u.m.",
                  definicion="depósitos a la vista"),
        Parametro("cobertura", _P0["cobertura"], 0, 100, 10, "Seguro de depósitos (% cubierto)", grupo="política",
                  definicion="parte de cada depósito que el Estado garantiza a quien espera, aun en el pánico", unidad="%"),
        Parametro("t", _P0["t"], 5, 40, 5, "Retiros por necesidad real (%)", grupo="fundamental",
                  definicion="los que SÍ necesitan liquidez (el equilibrio bueno los atiende)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué un banco SOLVENTE puede quebrar solo porque la gente teme que quiebre?",
        variables=[("v", "valor recuperado por $1 en el pánico — menor que 1"),
                   ("dos equilibrios", "confianza (todos cobran) vs pánico (nadie alcanza)"),
                   ("seguro de depósitos", "la vacuna que no cuesta si funciona")],
        derivacion=["banco: \\;pasivos\\;líquidos\\;(D)\\;vs\\;activos\\;ilíquidos",
                    "reservas: \\;R = r_{res}\\cdot D < D",
                    "pánico: \\;v = \\frac{R + \\rho(D-R)}{D} < 1 \\Rightarrow correr\\;es\\;óptimo"],
        contexto=("El banco hace algo útil y frágil a la vez: transforma plazos, prometiendo liquidez inmediata "
                  "sobre activos que maduran a largo. Eso crea dos equilibrios de Nash sobre los mismos números "
                  "(Freixas y Rochet, 1722, p. 221): si los depositantes pacientes confían, nadie más retira y "
                  "todos cobran; si creen que los demás correrán, correr es lo racional y el banco cae liquidando "
                  "a pérdida, aunque sus préstamos fueran buenos. El seguro de depósitos elimina el mal "
                  "equilibrio (p. 224): si la garantía es creíble, nadie necesita correr."),
        autores=("Diamond y Dybvig (1983), en la versión de Freixas y Rochet (1722); los pánicos bancarios y el "
                 "seguro de depósitos, también en Blanchard (9910, p. 120)."),
        supuestos=[
            "El banco es solvente: los activos valen a madurez más que los depósitos; la corrida es un problema "
            "de liquidez.",
            "Servicio por orden de llegada (secuencial): quien retira primero cobra completo — el incentivo a correr primero.",
            "Sin prestamista de última instancia (m39) ni seguro: agregarlos ELIMINA el equilibrio malo (el punto del modelo).",
        ],
        ecuaciones=[
            Ecuacion("v = \\frac{R + \\rho(D - R)}{D} < 1", "el valor en el pánico",
                     "reservas a valor pleno más el resto rematado: como ρ<1, quien no corre "
                     "primero pierde — y por eso todos corren (verificado).",
                     fuente=Fuente(1722, "221", 246, "yielding a total value of assets",
                                   "p1C1 + (1 − p1C1)l, menor que 1"), numero="s. n.",
                     notacion="p1C1 → R; l → ρ; por sol depositado",
                     relacion="algebra",
                     pasos="el activo del banco en la corrida es p1C1 + (1 − p1C1)l, con activo total 1; aquí el "
                           "activo es D, las reservas R = p1C1 y l = ρ; dividido entre los depósitos D"),
            Ecuacion("R + \\rho(D-R) < 1 \\leq C_1",
                     "la corrida es un equilibrio",
                     "si todos corren, el activo rematado no alcanza para lo que se debe a los "
                     "depositantes: esperar es no cobrar, y correr se vuelve óptimo.",
                     fuente=Fuente(1722, "221", 246, "the total value of its liabilities",
                                   "el activo en la corrida vale menos que el pasivo C1"), numero="s. n.",
                     relacion="algebra",
                     notacion="p1C1 → R; l → ρ; D = 1",
                     pasos="la obra: el activo en la corrida es p1C1 + (1 − p1C1)l < 1 y el pasivo es C1; con "
                           "p1C1 = R, l = ρ y activo D = 1 es la desigualdad"),
        ],
        intuicion=("La corrida es un juego de coordinación donde la creencia crea la realidad: no hay nada que "
                   "descubrir sobre el banco, solo algo que adivinar sobre el vecino. Por eso una garantía "
                   "creíble la detiene: el seguro de depósitos es una promesa que vuelve innecesario correr. La "
                   "lógica de equilibrios múltiples reaparece en la segunda generación de m74 y en m76."),
        equilibrio=("Dos equilibrios de Nash: no correr (todos cobran 1 si t ≤ r_res) y correr (cada sol recupera "
                    "v < 1). Cuál se realiza depende de las expectativas, no de los fundamentos."),
        limitaciones=[
            "Solvencia supuesta: las crisis mezclan iliquidez con insolvencia (m71), y distinguirlas en plena "
            "crisis es difícil (9910, p. 120).",
            "Sin contagio: una corrida sobre UN banco solvente puede tumbar al sistema si todos comparten activos (m80).",
            "El seguro crea riesgo moral: los bancos asegurados pueden asumir demasiados riesgos (9910, p. 120).",
        ],
        evolucion=("Es la versión de liquidez de la fragilidad de m71 y el molde de las profecías autocumplidas "
                   "del nivel: la segunda generación de m74 (cambiaria) y m76 (soberana). m80 pone los bancos en "
                   "red."),
        fuentes=[Fuente(1722, "221", 246, "all consumers withdraw at t 1⁄4 1 and the bank is",
                        "el segundo equilibrio de Nash: la corrida ineficiente"),
                 Fuente(1722, "221", 246, "An e‰cient allocation, when patient depositors trust the bank",
                        "el equilibrio de confianza")],
        graficos=[FuenteGrafica("deriva", Fuente(1722, "221", 246, "yielding a total value of assets",
                                       "p1C1 + (1 − p1C1)l"),
                                "p1 C1 + (1 − p1 C1)l",
                                ejes="caso en abscisas; valor por sol depositado en ordenadas",
                                como="Barras de lo que recupera el depositante en calma, en pánico y con seguro, "
                                     "con el valor de liquidación de la obra.",
                                busqueda=[1722, 9910, 378])],
    ),
    escenarios=[
        Escenario("panico", "todos corren sobre un banco solvente y el remate da 40%",
                  {"r_res": 15.0, "rho": 40.0},
                  "cada sol recupera solo 0.49: el banco solvente cae por coordinación, no por falta de activos a "
                  "su vencimiento.",
                  cadena=["rumor de problemas", "cada uno teme que los demás corran",
                          "correr primero es óptimo (servicio secuencial)", "todos corren",
                          "el banco remata activos a pérdida", "v<1: profecía cumplida"],
                  fuente=Fuente(1722, "221", 246, "all consumers withdraw at t",
                                "la corrida ineficiente")),
        Escenario("seguro_de_depositos", "el Estado garantiza los depósitos",
                  {"cobertura": 100.0},
                  "nadie corre porque no hace falta: el equilibrio de pánico desaparece y, si nadie corre, el "
                  "seguro no desembolsa nada.",
                  cadena=["garantía creíble de $1 por $1", "correr ya no protege",
                          "el equilibrio malo se evapora", "nadie corre",
                          "el seguro no gasta: solo prometió"],
                  fuente=Fuente(1722, "224", 249, "posit insurance is enough to get rid of bank failures",
                                "con seguro desaparece la corrida")),
        Escenario("banca_estrecha", "reserva 100%: sin transformación de plazos",
                  {"r_res": 100.0},
                  "la corrida es imposible (v=1 siempre), al precio de que el banco ya no financia proyectos a "
                  "largo: la asignación es ineficiente.",
                  cadena=["reservas = 100% de depósitos", "todo retiro se cubre a valor pleno",
                          "corrida imposible", "pero: cero crédito a largo plazo",
                          "el trade-off liquidez-función"],
                  fuente=Fuente(1722, "223", 248, "the bank is required to have a reserve ratio",
                                "reservas de 100 %: sin corrida y con asignación ineficiente")),
        Escenario("activos_muy_iliquidos", "remate al 30%: casi nadie compra los activos",
                  {"rho": 30.0},
                  "el pánico recupera 0.405 por sol en vez de 0.575: cuanto menos vale el activo liquidado antes "
                  "de tiempo, peor es la corrida; de ahí el prestamista de última instancia (m39).",
                  cadena=["pocos compradores de activos", "remate a precio bajo", "v baja a 0.405",
                          "correr es aún más urgente", "prestar contra los activos evita rematarlos"],
                  fuente=Fuente(1722, "219", 244, "give a low return l a 1 if they are liquidated prematurely",
                                "l menor: valor de liquidación menor")),
    ],
    verificaciones=[
        Verificacion("dos equilibrios sobre los mismos fundamentos", _v_dos_equilibrios),
        Verificacion("activos más ilíquidos ⇒ pánico peor", _v_remate_castiga),
        Verificacion("más reservas amortiguan el pánico", _v_reservas_amortiguan),
        Verificacion("el seguro elimina el pánico sin costo", _v_seguro_sin_costo),
    ],
    notas="El multiplicador de m37 en reversa: la creencia crea la realidad. La cura es una promesa creíble.",
)
