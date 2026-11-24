"""simuladores/macro/modelos/nivel_12/m104_cobre_tipo_cambio.py — el cobre y el tipo de cambio (nivel 12).

La teoría (m43, m89) predice un canal: si sube el cobre, el Perú recibe más
dólares, el sol se aprecia y el tipo de cambio (PEN/USD) BAJA, una correlación
NEGATIVA. En niveles, los datos dan +0.12. El modelo muestra tres capas:
  (1) en NIVELES la correlación es casi nula, con el signo contrario;
  (2) en CAMBIOS (Δ) aparece el signo teórico, −0.19, pero débil;
  (3) sin 2020-2021 (pandemia e incertidumbre política) es −0.45.
En 2021 el cobre subió 51 % (el máximo de la muestra) y el dólar, 11 %. La
balanza de pagos de la obra citada tiene dos canales: el precio de exportación
(P*) y los capitales (α18); el segundo puede vencer al primero.

Procedencia: datos BCRP PN01652XM (cobre) y PN01207PM (tipo de cambio), muestra
2004-2024. El canal comercial: m43/m89; el de capitales: m111. Correlación
descriptiva, no causal (regla del pipeline).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, cobre, tc = _datos_bcrp.alinear("cobre", "tipo_cambio")
    dc = np.diff(cobre) / cobre[:-1] * 100          # var% cobre
    dtc = np.diff(tc) / tc[:-1] * 100               # var% tipo de cambio
    return anos, cobre, tc, anos[1:], dc, dtc


def _corr_cambios(excluir_crisis):
    anos, cobre, tc, ax, dc, dtc = _series()
    if excluir_crisis:
        m = (ax != 2020) & (ax != 2021)             # años de fuga de capitales (COVID+política)
        return _datos_bcrp.correlacion(dc[m], dtc[m])
    return _datos_bcrp.correlacion(dc, dtc)


def _curvas(p):
    anos, cobre, tc, ax, dc, dtc = _series()
    excl = bool(int(p["excluir_crisis"]))
    corr = _corr_cambios(excl)
    corr_nivel = _datos_bcrp.correlacion(cobre, tc)
    v = (ax != 2020) & (ax != 2021) if excl else np.ones(len(ax), bool)
    return {"lineas": {"variación del precio del cobre (BCRP, %)": (ax[v], dc[v], config.DORADO),
                       "variación del tipo de cambio (BCRP, %)": (ax[v], dtc[v], config.ROJO)},
            "puntos": [*([] if excl else [(2021.0, float(dtc[ax == 2021][0]), "2021: cobre en su máximo, sol débil")]),
                       (2015.0, float(dtc[ax == 2015][0]),
                        "2015: cobre cae, sol se debilita")],
            "anotacion": (f"cobre (PN01652XM) vs tipo de cambio (PN01207PM)\n"
                          f"corr en NIVELES = {corr_nivel:+.2f} (engañosa)\n"
                          f"corr en CAMBIOS = {corr:+.2f} "
                          f"({'sin 2020-21' if excl else 'todos los años'})")}


def _resultados(p):
    anos, cobre, tc, ax, dc, dtc = _series()
    return {"corr en niveles (cobre, TC)": float(_datos_bcrp.correlacion(cobre, tc)),
            "corr en cambios, todos los años": float(_corr_cambios(False)),
            "corr en cambios, sin 2020-21 (crisis)": float(_corr_cambios(True)),
            "corr en cambios, muestra elegida": float(_corr_cambios(bool(int(p["excluir_crisis"])))),
            "Δcobre 2021 (%)": float(dc[ax == 2021][0]),
            "ΔTC 2021 (%)": float(dtc[ax == 2021][0]),
            "TC medio 2004-2024 (PEN/USD)": float(tc.mean())}


def _ecuaciones_calibradas(p):
    corr_t = _corr_cambios(False)
    corr_e = _corr_cambios(True)
    _, _, _, ax, dc, dtc = _series()
    return [f"corr en niveles $= {_datos_bcrp.correlacion(*_datos_bcrp.alinear('cobre','tipo_cambio')[1:]):+.2f}$ "
            f"(engañosa) vs corr en cambios $= {corr_t:+.2f}$",
            f"sin 2020-21: corr $= {corr_e:+.2f}$",
            f"$\\Delta\\%cobre_{{2021}} = {float(dc[ax == 2021][0]):+.1f}\\%$, $\\Delta\\%E_{{2021}} = {float(dtc[ax == 2021][0]):+.1f}\\%$"]


_P0 = {"excluir_crisis": 0.0}


def _v_nivel_enganoso():
    corr = _datos_bcrp.correlacion(*_datos_bcrp.alinear("cobre", "tipo_cambio")[1:])
    return corr > -0.1, \
        (f"en NIVELES la correlación cobre-tipo de cambio es {corr:+.2f} (~0, incluso positiva): "
         "engañosa — la teoría (m43/m89) predice negativa, pero los niveles tienen tendencias y confusores")


def _v_cambios_signo_teorico():
    corr = _corr_cambios(False)
    return corr < 0, \
        (f"en CAMBIOS aparece el signo teórico (corr {corr:+.2f} < 0): cobre↑ → más dólares → sol se aprecia "
         "→ tipo de cambio BAJA (m43/m89) — pero el canal es débil en la muestra completa")


def _v_excluir_crisis_fortalece():
    todos = _corr_cambios(False)
    excl = _corr_cambios(True)
    return excl < todos and excl < -0.35, \
        (f"sin 2020-21 la correlación se fortalece: corr {excl:+.2f} < {todos:+.2f}: "
         "en los demás años el signo es el de m89")


def _v_2021_contraejemplo():
    anos, cobre, tc, ax, dc, dtc = _series()
    d21 = float(dc[ax == 2021][0])
    t21 = float(dtc[ax == 2021][0])
    return d21 > 30 and t21 > 5, \
        (f"2021 es el contraejemplo: cobre {d21:+.0f}% (el máximo de la muestra) y dólar {t21:+.0f}% A LA VEZ: "
         "el tipo de cambio es también el precio de un ACTIVO, y los capitales (m111) pueden vencer al cobre")


def _cifras():
    """Las cifras del texto, del dato."""
    return {"nivel": _datos_bcrp.correlacion(*_datos_bcrp.alinear("cobre", "tipo_cambio")[1:]),
            "todos": _corr_cambios(False), "sin": _corr_cambios(True)}


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _cifras()


MODELO = Modelo(
    id="m104", nivel=12,
    nombre="Precio del cobre → tipo de cambio (BCRP)",
    xlabel="Año", ylabel="Variación anual (%)",
    parametros=[
        Parametro("excluir_crisis", _P0["excluir_crisis"], 0, 1, 1,
                  "Excluir 2020-21 (años de fuga de capitales)",
                  grupo="análisis",
                  definicion="pandemia e incertidumbre política: 1 quita esos dos años de la correlación"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el cobre alto trae dólares y fortalece al sol, ¿por qué en 2021 el cobre estuvo en récord y el sol se debilitó?",
        variables=[
            ("cobre_t", "precio del cobre, ¢US$/lb (BCRP PN01652XM)"),
            ("e_t", "tipo de cambio PEN/USD (BCRP PN01207PM)"),
            ("2021", "cobre en su máximo y sol débil: el otro canal, los capitales (m111)"),
        ],
        derivacion=[
            "\\Delta RIN = (\\alpha_{11}+\\alpha_{16})(E-P) + \\ldots + \\alpha_{17}P^* + \\alpha_{18}(n\\,i -"
            " i^* - E^e + E)",
            "\\Delta RIN = 0: \\quad (\\alpha_{11}+\\alpha_{16}+\\alpha_{18})\\,E = "
            "(\\alpha_{11}+\\alpha_{16})P - \\alpha_{17}P^* - \\alpha_{18}(n\\,i-i^*-E^e) - \\ldots",
            "\\frac{\\partial E}{\\partial P^*} = "
            "-\\frac{\\alpha_{17}}{\\alpha_{11}+\\alpha_{16}+\\alpha_{18}}, \\quad \\frac{\\partial E}{\\partial"
            " E^e} = \\frac{\\alpha_{18}}{\\alpha_{11}+\\alpha_{16}+\\alpha_{18}}",
        ],
        contexto=("La teoría de la economía abierta (m43) y el canal del cobre (m89) predicen que, si "
         "sube el precio del cobre, el Perú exporta por más valor, entran más dólares y el "
         "tipo de cambio (soles por dólar) BAJA: cobre y tipo de cambio deberían correlacionar"
         f" NEGATIVAMENTE. En niveles, los datos del BCRP dan {_mas(_C['nivel'])}, el signo contrario. "
         "Desenredarlo enseña tres cosas. PRIMERO, en niveles dos series con tendencias y "
         "confusores comunes (la inflación, el dólar global) pueden correlacionar sin relación"
         " entre sí; m103 ya mostró que conviene mirar el cambio. SEGUNDO, en los CAMBIOS año "
         f"a año aparece el signo teórico, {_mas(_C['todos'])}, aunque débil. TERCERO, sin 2020 y 2021 la "
         f"correlación es {_mas(_C['sin'])}. Esos dos años son los de la pandemia y los de la incertidumbre"
         " política: el Reporte de Estabilidad Financiera del BCRP registra retiros de fondos "
         "desde el período electoral de 2021 hasta junio de 2022. En 2021 el precio del cobre "
         "llegó a su máximo de la muestra (+51%) y aun así el dólar subió 11%. La lectura de "
         "la ecuación citada es que el dólar lo mueven dos canales: el comercio (P*) y los "
         "capitales (α18). Si los capitales salen, el segundo puede vencer al primero: el tipo"
         " de cambio es también el precio de un ACTIVO (paridad de intereses). La correlación "
         "sugiere esa lectura; no la prueba."),
        autores=("Datos: BCRP (PN01652XM cobre, PN01207PM tipo de cambio); el canal comercial: "
         "m43/m89; el tipo de cambio como precio de activo: la paridad de intereses citada en "
         "las fuentes y m111."),
        supuestos=[
            "La correlación es descriptiva, no un modelo estructural del tipo de cambio (que "
            "necesitaría el diferencial de tasas, el dólar global, el riesgo país).",
            "2020-21 se marcan como años de 'fuga de capitales' (pandemia e incertidumbre política): es"
            " una lectura del laboratorio, no una prueba de quiebre: el BCRP registra retiros por la "
            "incertidumbre política entre 2021 y 2022 (REF, p. 75).",
            "El tipo de cambio es el nominal PEN/USD (no el real), y se lee con ΔRIN dado.",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\%y_t = 100\\,\\frac{y_t-y_{t-1}}{y_{t-1}}",
                     "la variación porcentual",
                     "lo que se mueve cada año: el precio del cobre y el dólar.",
                     fuente=Fuente(1208, "358", 382, "we can use the proportionate or percentage change in",
                                   "tasa de crecimiento (y(t) − y(t−1))/y(t−1)"), numero="[11.25]",
                     relacion="literal",
                     notacion="y → precio del cobre y tipo de cambio"),
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "en niveles engaña; en cambios tiene el signo de la teoría, y sin 2020-2021 es más "
                     "fuerte.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → cobre, y → tipo de cambio; en niveles y en variaciones"),
            Ecuacion("\\Delta RIN = (\\alpha_{11}+\\alpha_{16})(E-P) + \\ldots + \\alpha_{17}P^* + \\alpha_{18}(n\\,i - i^* - E^e + E)",
                     "los dos canales",
                     "el dólar sale del comercio (el cobre entra por α17) y de los capitales (α18): si "
                     "huyen, pueden más que el cobre.",
                     fuente=Fuente(1159, "10", 15, "Respecto a la balanza de capitales, enfocamos nuestra atención en la entrada neta de",
                                   "(10), la balanza de pagos"), numero="(10)",
                     relacion="literal",
                     notacion="se omiten los términos de Y*, L y X0"),
        ],
        intuicion=("El tipo de cambio no es solo el precio que cuadra la balanza comercial de este mes: "
         "es el precio de un ACTIVO —tener soles o tener dólares—, y lo mueve la expectativa. "
         "Si el capital cree que el Perú se volvió más riesgoso, E^e sube y vende soles hoy "
         "aunque el cobre traiga dólares. Por eso el canal del cobre sobre el tipo de cambio "
         f"se ve en la mayoría de los años ({_mas(_C['sin'])} sin 2020-2021) y se pierde cuando los "
         "capitales se mueven al revés, como en 2021. Es también la lección de niveles y "
         f"cambios de m103: la correlación en niveles ({_mas(_C['nivel'])}) apuntaba al lado contrario. 'El "
         "cobre subió, entonces el sol se fortalecerá' no es una ley: hay que preguntar qué "
         "está haciendo el capital."),
        equilibrio=("No hay equilibrio que resolver: es la relación empírica entre el precio del cobre y "
         f"el tipo de cambio. En cambios, la correlación es {_mas(_C['todos'])} con todos los años y {_mas(_C['sin'])} "
         "sin 2020-2021."),
        limitaciones=[
            "Bivariado: un modelo serio del tipo de cambio incluye el diferencial de tasas (m111), el "
            "dólar global y el riesgo país — el cobre es un factor, no el modelo.",
            "La exclusión de 2020-21 es una decisión de lectura, no un test formal de quiebre "
            "estructural: quitar dos años a posteriori siempre puede fortalecer una correlación.",
            "Tipo de cambio nominal, muestra anual: se ve la idea, no la magnitud precisa.",
        ],
        evolucion=("Complementa m103 (cobre y crecimiento, +0.45) mostrando que sobre el TIPO DE CAMBIO "
         f"la correlación del mismo cobre es menor ({_mas(_C['todos'])}) y se pierde en 2020-2021. Prepara "
         "m105 (términos de intercambio) y, sobre todo, m111 (FED → flujo de capitales), donde"
         " los capitales son los protagonistas."),
        fuentes=[Fuente(1145, "11", 16, "precios de las materias primas que exportamos y/o entran los capitales",
                        "el dólar baja cuando suben las materias primas o entran capitales"),
                 Fuente(200, "347", 379, "se define como la condición de la paridad de intereses",
                        "el tipo de cambio como precio de activo")],
        graficos=[FuenteGrafica("deriva", Fuente(1145, "11", 16, "precios de las materias primas que exportamos y/o entran los capitales",
                                       "la relación entre materias primas y dólar"),
                                "variación 12 meses",
                                ejes="año en abscisas; variación % en ordenadas",
                                como="Variación anual del precio del cobre y del tipo de cambio; las obras "
                                     "muestran cada serie por separado.",
                                busqueda=[1145, 10258, 10175])],
    ),
    escenarios=[
        Escenario("sin_crisis", "excluir 2020-21 (años de fuga de capitales)",
                  {"excluir_crisis": 1.0},
                  f"al quitar 2020 y 2021 la correlación pasa de {_mas(_C['todos'])} a {_mas(_C['sin'])}: en los demás años el "
                   "cobre y el dólar se mueven en sentido contrario, como dice m89.",
                  cadena=[
                      "excluir 2020-21 (pandemia e incertidumbre política)",
                      f"corr pasa de {_mas(_C['todos'])} a {_mas(_C['sin'])}",
                      "en los demás años, el signo de m89",
                      "con salida de capitales manda el otro canal (m111)",
                  ],
                  fuente=Fuente(9936, "75", 77, "junio del 2022 debido a retiros asociados a la incertidumbre",
                                "los años de salida de fondos que se excluyen")),
    ],
    verificaciones=[
        Verificacion("en niveles la correlación es engañosa (~0)", _v_nivel_enganoso),
        Verificacion("en cambios aparece el signo teórico (<0)", _v_cambios_signo_teorico),
        Verificacion(f"sin 2020-21 la correlación es {_mas(_C['sin'])}", _v_excluir_crisis_fortalece),
        Verificacion("2021: cobre en su máximo y sol débil (m111)", _v_2021_contraejemplo),
    ],
    notas=(f"En cambios, {_mas(_C['todos'])}; sin 2020-21, {_mas(_C['sin'])}; en niveles, {_mas(_C['nivel'])}. El tipo de cambio es "
     "también el precio de un ACTIVO (m111)."),
)
