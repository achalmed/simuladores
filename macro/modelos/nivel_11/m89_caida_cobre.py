"""simuladores/macro/modelos/nivel_11/m89_caida_cobre.py — cae el precio del cobre (nivel 11).

Los canales de Dancourt y Mendoza (2016): la inversión responde a P* con α5 (4), el gasto público con α8 (5) y las
exportaciones de materias primas con α17 (8). Los dos primeros mueven la actividad, por la IS: L = k[… + (α5 + α8)P*];
el tercero, la balanza comercial. Un fondo que deja subir la meta de déficit DFM en parte de lo que cae la recaudación
amortigua el canal fiscal, también por (5).

Procedencia: Dancourt y Mendoza (2016), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _canales(p):
    caida = -abs(p["caida_precio"])                       # negativo
    externo = caida * p["peso_export"] / 100              # golpe a la CC
    fiscal_bruto = caida * p["peso_fiscal"] / 100         # golpe a ingresos
    fiscal_neto = fiscal_bruto * (1 - p["fondo"] / 100)   # amortiguado por el fondo
    real = caida * p["peso_inversion"] / 100              # golpe a la inversión
    total = p["k"] * (fiscal_neto + real)                 # la IS: k·(α8 + α5)·P*
    return dict(externo=externo, fiscal_bruto=fiscal_bruto, fiscal_neto=fiscal_neto,
                real=real, total=total)


def _curvas(p):
    c = _canales(p)
    cats = ["externo\n(BC, m43)", "fiscal neto\n(m62)", "real\n(inversión, m10)",
            "actividad\n(con $k$)"]
    vals = [c["externo"], c["fiscal_neto"], c["real"], c["total"]]
    cols = [config.AZUL2, config.DORADO, config.VERDE, config.ROJO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"cobre {-abs(p['caida_precio']):+.0f}%\n"
                          f"fondo de estabilización: {p['fondo']:.0f}% amortigua el fiscal\n"
                          f"actividad: $k\\,(fiscal + inversión) = {c['total']:+.1f}\\%$")}


def _resultados(p):
    c = _canales(p)
    return {"canal externo (CC)": c["externo"],
            "canal fiscal bruto": c["fiscal_bruto"],
            "canal fiscal neto (con fondo)": c["fiscal_neto"],
            "canal real (inversión)": c["real"],
            "impacto sobre la actividad (%)": c["total"],
            "amortiguación del fondo": c["fiscal_bruto"] - c["fiscal_neto"]}


def _ecuaciones_calibradas(p):
    c = _canales(p)
    return [f"$\\Delta BC = {p['peso_export'] / 100:.2f}\\times({-abs(p['caida_precio']):.0f}) = {c['externo']:.1f}$",
            f"$\\alpha_8(1-fondo)\\,\\Delta P^* = {p['peso_fiscal'] / 100:.2f}\\times(1-{p['fondo'] / 100:.2f})\\times"
            f"({-abs(p['caida_precio']):.0f}) = {c['fiscal_neto']:.1f}$",
            f"$\\Delta L = {p['k']:.1f}\\times({c['fiscal_neto']:.1f} {c['real']:+.1f}) = {c['total']:+.1f}\\%$"]


_P0 = {"caida_precio": 30.0, "peso_export": 25.0, "peso_fiscal": 15.0,
       "peso_inversion": 10.0, "fondo": 40.0, "k": 1.2}


def _v_tres_canales():
    c = _canales(_P0)
    return c["externo"] < 0 and c["fiscal_neto"] < 0 and c["real"] < 0, \
        (f"la caída golpea por los tres canales a la vez (externo {c['externo']:.1f}, fiscal "
         f"{c['fiscal_neto']:.1f}, inversión {c['real']:.1f})")


def _v_fondo_amortigua():
    c_con = _canales(dict(_P0, fondo=70.0))
    c_sin = _canales(dict(_P0, fondo=0.0))
    return c_con["total"] > c_sin["total"], \
        (f"con fondo de 70% la actividad cae {c_con['total']:.1f}% y sin fondo, {c_sin['total']:.1f}%: "
         "lo ahorrado en el auge (m88) paga en la caída")


def _v_prociclicidad_sin_fondo():
    c = _canales(dict(_P0, fondo=0.0))
    return c["fiscal_neto"] == c["fiscal_bruto"], \
        (f"sin fondo, el golpe fiscal es pleno ({c['fiscal_neto']:.1f}): se recorta el gasto en la caída "
         "(la prociclicidad, m68)")


def _v_estructura_amplifica():
    c_diversif = _canales(dict(_P0, peso_export=15.0, peso_fiscal=8.0))
    c_concentr = _canales(dict(_P0, peso_export=35.0, peso_fiscal=25.0))
    return abs(c_concentr["total"]) > abs(c_diversif["total"]), \
        (f"con α8 = 8% la actividad cae {c_diversif['total']:.1f}% y con 25%, {c_concentr['total']:.1f}%: "
         "cuanto más pesa el cobre, mayor el golpe")


MODELO = Modelo(
    id="m89", nivel=11,
    nombre="Caída del precio del cobre",
    xlabel="", ylabel="Efecto de la caída (% del PIB)",
    parametros=[
        Parametro("caida_precio", _P0["caida_precio"], 5, 60, 5, "Caída del precio del cobre (%)",
                  grupo="shock", definicion="cuánto baja P*, el precio de exportación (m105)", unidad="%"),
        Parametro("k", _P0["k"], 1.0, 2.0, 0.1, "Multiplicador k", grupo="estructura",
                  definicion="cuánto mueve la actividad cada punto de gasto autónomo"),
        Parametro("fondo", _P0["fondo"], 0, 100, 10, "Fondo de estabilización disponible (%)",
                  grupo="defensa", definicion="parte de la caída fiscal que cubre lo ahorrado (m88)", unidad="%"),
        Parametro("peso_export", _P0["peso_export"], 10, 40, 5, "Canal externo α17 (% del PIB)",
                  grupo="estructura", definicion="exportaciones de la materia prima: cuánto baja la balanza comercial por punto de precio (m43)", unidad="% del PIB"),
        Parametro("peso_fiscal", _P0["peso_fiscal"], 5, 30, 5, "Canal fiscal α8 (% del PIB)",
                  grupo="estructura", definicion="cuánto baja el gasto público por punto de precio, vía recaudación (m62)", unidad="% del PIB"),
        Parametro("peso_inversion", _P0["peso_inversion"], 3, 20, 1, "Canal de la inversión α5 (% del PIB)",
                  grupo="estructura", definicion="cuánto baja la inversión privada por punto de precio (m10)", unidad="% del PIB"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Por qué una caída del precio del cobre golpea al Perú por tres canales a la vez, y qué "
         "la amortigua?"),
        variables=[
            ("fiscal α8, inversión α5", "los dos canales que mueven la actividad, con el multiplicador k"),
            ("externo α17", "el canal que mueve la balanza comercial"),
            ("fondo", "la parte de la caída fiscal que cubre lo ahorrado en el auge (m88)"),
        ],
        derivacion=[
            "G = \\alpha_7 L + \\alpha_8 P^* + \\ldots + DF^M \\quad (5)",
            "L = k[\\beta_0 + (\\alpha_5+\\alpha_8)P^* - \\ldots + DF^M] \\quad (IS)",
            ("\\Delta DF^M = -fondo\\,\\alpha_8\\,\\Delta P^* \\Rightarrow \\Delta L = "
             "k\\,[\\alpha_8(1-fondo)+\\alpha_5]\\,\\Delta P^*"),
            "\\Delta BC = \\alpha_{17}\\,\\Delta P^* \\quad (8)",
        ],
        contexto=("Es el reverso del auge de m88. Cuando caen los precios de los minerales se reducen la "
         "exploración, la construcción de nuevas minas y la inversión privada en toda la economía;"
         " caen también los ingresos fiscales, y el ministerio de economía recorta la inversión "
         "pública, que es la variable de ajuste para cumplir la meta de déficit (Dancourt, 2016). "
         "El modelo de Dancourt y Mendoza (2016) pone los tres canales: la inversión (α5) y el "
         "gasto público (α8), que mueven la actividad por la IS, y las exportaciones (α17), que "
         "mueven la balanza comercial. La caída de la que hablan las obras es grande: el índice de"
         " precios de exportación del Perú bajó 34 % entre agosto de 2011 y setiembre de 2015, y "
         "36 % en menos de un año en 2008-2009. El daño depende de si se ahorró antes: un fondo "
         "que deja subir la meta de déficit amortigua el canal fiscal, que es el único que el "
         "fondo toca."),
        autores=("Dancourt y Mendoza (2016, los canales de P*) y Dancourt (2016, la experiencia peruana de"
         " 2011-2015). Los datos oficiales entran en m103 (nivel 12)."),
        supuestos=[
            ("Los canales de inversión y de gasto mueven la actividad; el externo mueve la balanza "
             "comercial y no se suma."),
            ("El fondo sube la meta de déficit en parte de lo que cae la recaudación: amortigua solo "
             "el canal fiscal."),
            "Calibración ilustrativa de α5, α8 y α17: no son datos oficiales (esos entran en m103).",
        ],
        ecuaciones=[
            Ecuacion("G = \\alpha_7 L + \\alpha_8 P^* + \\ldots + DF^M",
                     "el canal fiscal",
                     "si el cobre cae, caen los impuestos a las minas y, con la meta de déficit, el gasto "
                     "público; el fondo deja subir el déficit y lo evita en parte.",
                     fuente=Fuente(1159, "6", 11, "el presupuesto fiscal",
                                   "G = α7L + α8P* + α9t + α10tx + DFM"), numero="(5)",
                     relacion="literal",
                     notacion="α8 → el peso fiscal de la minería"),
            Ecuacion("L = k\\,[\\beta_0 + (\\alpha_5+\\alpha_8)P^* - \\alpha_4 i - (\\alpha_1-\\alpha_4)i^* + DF^M]",
                     "el efecto en la actividad",
                     "la inversión minera y el gasto público caen a la vez, y el multiplicador amplía el "
                     "golpe.",
                     fuente=Fuente(1159, "7", 12, "económica, medida por el empleo agregado, depende de un multiplicador keynesiano",
                                   "la IS, con β1 = α5 + α8"), numero="(IS)",
                     relacion="literal",
                     notacion="α5 → el peso en la inversión; α8 → el peso fiscal"),
            Ecuacion("\\Delta L = k\\,[\\alpha_8(1-fondo) + \\alpha_5]\\,\\Delta P^*",
                     "con fondo de estabilización",
                     "la parte de la caída fiscal que cubre lo ahorrado no llega al gasto.",
                     fuente=Fuente(1159, "7", 12, "económica, medida por el empleo agregado, depende de un multiplicador keynesiano",
                                   "la IS"), numero="(IS)",
                     relacion="algebra",
                     pasos="en la IS, la meta de déficit sube en lo que cubre el fondo, ΔDFM = −fondo·α8·ΔP*; se "
                           "suma"),
            Ecuacion("\\Delta BC = \\alpha_{17}\\,\\Delta P^*",
                     "el canal externo",
                     "entran menos dólares por cada tonelada: la balanza comercial y el tipo de cambio lo "
                     "sienten.",
                     fuente=Fuente(1159, "10", 15, "Respecto a la balanza de capitales, enfocamos nuestra atención en la entrada neta de",
                                   "(8), la balanza comercial"), numero="(8)",
                     relacion="algebra",
                     pasos="derivada de (8) respecto de P*, lo demás dado",
                     notacion="α17 → el peso en las exportaciones"),
        ],
        intuicion=("La caída del cobre llega por varios lados a la vez, y el fondo protege solo uno. En la "
         "base, una caída de 30 % quita 4.5 puntos por el lado fiscal; el fondo cubre el 40 % y "
         "quedan 2.7. La inversión quita otros 3.0. Juntos, con un multiplicador de 1.2, son 6.8 %"
         " menos de actividad; sin fondo serían 9.0 %. La balanza comercial pierde además 7.5 "
         "puntos del PIB, que no se suman. La defensa de corto plazo es haber ahorrado en el auge "
         "(m88); la de largo plazo, que el mineral pese menos: Dancourt (2016) señala que las "
         "exportaciones no tradicionales y el turismo también podrían impulsar al resto de la "
         "economía."),
        equilibrio=("El efecto en la actividad es k veces la suma del canal fiscal, ya amortiguado, y el de "
         "la inversión; el externo va aparte, a la balanza comercial (comprobado)."),
        limitaciones=[
            "Estático: es el impacto, sin dinámica ni salida de capitales (m87).",
            ("El canal externo no entra en la actividad, aunque el tipo de cambio que mueve sí la "
             "tocaría (m84, m104)."),
            "Calibración ilustrativa: la relación entre el cobre y el PBI con datos es m103.",
            "Sin política monetaria: la tasa y la intervención cambiaria quedan fijas (m38, m86).",
        ],
        evolucion=("Es el reverso de m88 y el preludio de m103. En el nivel 12: m103 (cobre y crecimiento), "
         "m104 (cobre y tipo de cambio) y m105 (términos de intercambio)."),
        fuentes=[Fuente(1145, "4", 9, "Cuando caen los precios de los minerales, se reduce la exploración y construcción de nuevas",
                        "el canal real: la inversión"),
                 Fuente(1145, "5", 10, "Si se desploman los precios de los metales, se reducen los ingresos fiscales",
                        "el canal fiscal")],
        graficos=[FuenteGrafica("deriva", Fuente(1159, "6", 11, "el presupuesto fiscal",
                                       "los canales del precio de las materias primas"),
                                "(5)",
                                ejes="canal en abscisas; % del PIB en ordenadas",
                                como="Barras de los términos en P* de (4), (5) y (8) y del efecto en la actividad por la IS, con el fiscal "
                                     "amortiguado por el fondo.",
                                busqueda=[1159, 1145, 182])],
    ),
    escenarios=[
        Escenario("fin_del_superciclo", "caída de 35%, como la de 2011-2015, con fondo de 40%",
                  {"caida_precio": 35.0, "fondo": 40.0, "k": 1.2},
                  ("la actividad cae 8.0%: el fondo cubre 2.1 de los 5.3 puntos del canal fiscal; sin él la "
                   "caída sería de 10.5%."),
                  cadena=["P* −35%",
                          "externo −8.8: balanza comercial",
                          "fiscal −5.3; el fondo cubre 2.1 (m88)",
                          "inversión −3.5",
                          "actividad 1.2 × (−3.2 − 3.5) = −8.0%"],
                  fuente=Fuente(1145, "3", 8, "descendió un 34% entre el pico",
                                "la caída de 2011-2015")),
        Escenario("sin_ahorro_previo", "la misma caída sin fondo (0%)",
                  {"caida_precio": 30.0, "fondo": 0.0},
                  ("el golpe fiscal es pleno y la actividad cae 9.0% en vez de 6.8%: sin fondo, la inversión"
                   " pública es la variable de ajuste y se recorta en la caída."),
                  cadena=["P* −30%",
                          "sin fondo",
                          "fiscal −4.5: se recorta el gasto",
                          "inversión −3.0",
                          "actividad −9.0%"],
                  fuente=Fuente(1145, "5", 10, "es la variable de ajuste presupuestal",
                                "sin fondo, se recorta la inversión pública")),
        Escenario("colapso_2020", "caída de 45% con fondo de 40%",
                  {"caida_precio": 45.0, "fondo": 40.0, "k": 1.2},
                  ("la actividad cae 10.3%: con el mismo fondo, un golpe mayor se siente en proporción; el "
                   "fondo amortigua, no anula."),
                  cadena=["P* −45%",
                          "externo −11.3",
                          "fiscal −6.8; el fondo cubre 2.7",
                          "inversión −4.5",
                          "actividad −10.3%"],
                  fuente=Fuente(1145, "3", 8, "un 36% en menos de un año",
                                "una caída súbita, como la de 2008-2009")),
        Escenario("economia_diversificada", "menos peso del cobre (exportaciones 15%, fiscal 8%)",
                  {"peso_export": 15.0, "peso_fiscal": 8.0},
                  ("la actividad cae 5.3% en vez de 6.8% y la balanza comercial pierde 4.5 en vez de 7.5: "
                   "baja lo fiscal y lo externo; la inversión pesa lo mismo."),
                  cadena=["P* −30%",
                          "externo −4.5 en vez de −7.5",
                          "fiscal neto −1.4 en vez de −2.7",
                          "inversión −3.0, igual",
                          "actividad −5.3%"],
                  fuente=Fuente(1145, "4", 9, "también podría impulsar al resto de la economía",
                                "exportaciones no tradicionales y turismo: menos peso del mineral")),
    ],
    verificaciones=[
        Verificacion("golpea por tres canales a la vez", _v_tres_canales),
        Verificacion("el fondo amortigua el golpe fiscal (m88)", _v_fondo_amortigua),
        Verificacion("sin fondo: prociclicidad (recorte en recesión)", _v_prociclicidad_sin_fondo),
        Verificacion("más concentración = mayor golpe", _v_estructura_amplifica),
    ],
    notas="Dos canales mueven la actividad y uno la balanza comercial; el fondo amortigua solo el fiscal.",
)
