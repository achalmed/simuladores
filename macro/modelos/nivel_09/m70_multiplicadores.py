"""simuladores/macro/modelos/nivel_09/m70_multiplicadores.py — multiplicadores fiscales por estado (nivel 9, cierre).

El multiplicador del gasto como objeto CONDICIONAL, con fórmulas publicadas:
  αG = 1/[1 − (c1 − m)(1 − t)]                economía abierta con impuestos (Mendoza, 2019, (6))
  γ  = h·αG/(h + k·b·αG) = 1/(1/αG + b·k/h)   con la tasa que responde (Dornbusch y otros, (10))
  γ → αG si h → ∞: en la trampa de liquidez el freno monetario se apaga (p. 245)
  c1 = (1 − ricardianos)·propensión: quien anticipa los impuestos futuros no consume su ingreso corriente (Romer, (8.22))

Procedencia: las obras citadas, en la biblioteca; calibración ilustrativa.
"""

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _mult(p, **cambios):
    q = dict(p, **cambios)
    c1 = q["base"] * (1 - q["deuda_alta"])
    freno = q["bc_activo"] * (1 - q["zlb"])                 # b·k/h; en la trampa de liquidez h → ∞ y es cero
    return 1 / (1 - (c1 - q["apertura"]) * (1 - q["t"]) + freno)


# los estados que el gráfico compara: los mismos de los escenarios
_ESTADOS = {"peru_normal": {"zlb": 0.0, "apertura": 0.6, "bc_activo": 1.2, "deuda_alta": 0.0},
            "gran_recesion_zlb": {"zlb": 1.0, "apertura": 0.2, "bc_activo": 1.0, "deuda_alta": 0.0},
            "consolidacion_endeudada": {"zlb": 0.0, "apertura": 0.4, "bc_activo": 1.0, "deuda_alta": 1.0}}


def _curvas(p):
    casos = [("tu\nconfiguración", _mult(p), config.DORADO),
             ("Perú\nnormal", _mult(p, **_ESTADOS["peru_normal"]), config.AZUL2),
             ("ZLB\n(cerrada)", _mult(p, **_ESTADOS["gran_recesion_zlb"]), config.ROJO),
             ("consolidación\ndeuda alta", _mult(p, **_ESTADOS["consolidacion_endeudada"]), config.GRIS),
             ("libro de texto\n(m04, cerrada)", 1 / (1 - p["base"]), config.VERDE)]
    cats = [c[0] for c in casos]
    vals = [c[1] for c in casos]
    cols = [c[2] for c in casos]
    return {"barras": (cats, vals, cols),
            "anotacion": ("el multiplicador es CONDICIONAL al estado:\n"
                          "en la trampa de liquidez la tasa no frena;\n"
                          "importar, la tasa y los hogares ricardianos lo comen")}


def _resultados(p):
    c1 = p["base"] * (1 - p["deuda_alta"])
    return {"multiplicador de tu configuración": _mult(p),
            "αG: sin freno monetario": _mult(p, zlb=1.0),
            "propensión efectiva c1": c1,
            "freno monetario vigente b·k/h": p["bc_activo"] * (1 - p["zlb"]),
            "gasto que no se filtra (c1−m)(1−t)": (c1 - p["apertura"]) * (1 - p["t"])}


def _ecuaciones_calibradas(p):
    c1 = p["base"] * (1 - p["deuda_alta"])
    freno = p["bc_activo"] * (1 - p["zlb"])
    return [f"$\\alpha_G = \\frac{{1}}{{1-({c1:.2f}-{p['apertura']:.2f})(1-{p['t']:.2f})}} = {_mult(p, zlb=1.0):.2f}$",
            f"$\\gamma = \\frac{{1}}{{1/{_mult(p, zlb=1.0):.2f} + {freno:.2f}}} = {_mult(p):.2f}$",
            f"$c_1 = (1-{p['deuda_alta']:.2f})\\times{p['base']:.2f} = {c1:.2f}$"]


_P0 = {"base": 0.6, "zlb": 0.0, "apertura": 0.6, "bc_activo": 1.0, "deuda_alta": 0.0, "t": 0.2}


def _v_zlb_apaga_al_bc():
    m_con = _mult(_P0, zlb=1.0, bc_activo=1.0)
    m_sin = _mult(_P0, zlb=1.0, bc_activo=0.0)
    return abs(m_con - m_sin) < 1e-12, \
        ("en la trampa de liquidez (h → ∞) el freno b·k/h es cero sea cual sea su valor normal: "
         "γ = αG (m12)")


def _v_apertura_come():
    m_cerrada = _mult(_P0, apertura=0.0)
    m_abierta = _mult(_P0, apertura=0.8)
    return m_abierta < m_cerrada, \
        (f"la apertura come multiplicador ({m_cerrada:.2f}→{m_abierta:.2f}): las "
         "importaciones (m49) fugan el impulso (Ilzetzki y otros, citados en 11067, p. 8)")


def _v_peru_vs_zlb():
    peru = _mult(_P0, **_ESTADOS["peru_normal"])
    zlb = _mult(_P0, **_ESTADOS["gran_recesion_zlb"])
    return peru < 1.0 < zlb, \
        (f"'Perú normal' da {peru:.2f} (<1: abierto y con BCRP activo) y 'ZLB cerrada' "
         f"da {zlb:.2f} (>1): los dos polos de la fórmula")


def _v_formula_de_dornbusch():
    # γ = h·αG/(h + k·b·αG) con los números de m10 (b = 20, k = 0,5, h = 10: b·k/h = 1) y αG de la economía abierta
    aG = _mult(_P0, zlb=1.0)
    gamma = 10 * aG / (10 + 0.5 * 20 * aG)
    return abs(gamma - _mult(_P0)) < 1e-12, f"γ = hαG/(h + kbαG) = {gamma:.3f} coincide con 1/(1/αG + bk/h)"


def _v_barra_es_escenario():
    """La barra de cada estado y el escenario del mismo nombre dan el mismo multiplicador (antes «Perú normal» difería)."""
    vals = _curvas(_P0)["barras"][1]
    esc = [_resultados(dict(_P0, **MODELO.escenario(n).cambios))["multiplicador de tu configuración"]
           for n in ("peru_normal", "gran_recesion_zlb", "consolidacion_endeudada")]
    return all(abs(a - b) < 1e-12 for a, b in zip(vals[1:4], esc)), \
        "barras y escenarios: " + ", ".join(f"{a:.2f} = {b:.2f}" for a, b in zip(vals[1:4], esc))


MODELO = Modelo(
    id="m70", nivel=9,
    nombre="Multiplicadores fiscales (el juicio empírico)",
    xlabel="", ylabel="Multiplicador dY/dG",
    parametros=[
        Parametro("zlb", _P0["zlb"], 0, 1, 1, "¿Tasa en el piso? (ZLB)", grupo="estado",
                  definicion="la tasa no responde: h → ∞ y el freno se apaga"),
        Parametro("apertura", _P0["apertura"], 0.0, 0.8, 0.05, "Apertura: propensión a importar m", grupo="estructura",
                  definicion="parte del ingreso disponible que se gasta en importaciones"),
        Parametro("bc_activo", _P0["bc_activo"], 0.0, 2.0, 0.1, "Freno monetario b·k/h", grupo="estado",
                  definicion="cuánto expulsa el alza de la tasa: b·k/h de Dornbusch"),
        Parametro("deuda_alta", _P0["deuda_alta"], 0.0, 1.0, 0.1, "Hogares ricardianos (deuda alta)", grupo="estructura",
                  definicion="fracción que anticipa los impuestos futuros y no consume su ingreso corriente"),
        Parametro("base", _P0["base"], 0.4, 0.9, 0.05, "Propensión a consumir", grupo="estructura",
                  definicion="la de los hogares que consumen su ingreso corriente"),
        Parametro("t", _P0["t"], 0.0, 0.4, 0.05, "Tasa de impuestos t", grupo="estructura",
                  definicion="parte del ingreso que se paga en impuestos"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Después de nueve niveles de teoría: ¿de qué depende lo que rinde un sol de gasto?",
        variables=[("γ", "el multiplicador — no un número, una función del estado"),
                   ("zlb, b·k/h", "el régimen monetario: cuánto sube la tasa y cuánto expulsa"),
                   ("m, t, ricardianos", "las fugas: importaciones, impuestos y ahorro ricardiano")],
        derivacion=[
            "\\alpha_G = \\frac{1}{1-(c_1-m)(1-t)}",
            "\\gamma = \\frac{h\\,\\alpha_G}{h + k\\,b\\,\\alpha_G} = \\frac{1}{1/\\alpha_G + b\\,k/h}",
            "h \\to \\infty \\Rightarrow \\gamma = \\alpha_G \\quad (trampa\\;de\\;liquidez)",
        ],
        contexto=(("El arco fiscal del currículo termina donde empezó el keynesiano (m04), pero con las "
        "fugas a la vista. La evidencia que resume el estudio del caso peruano (11067) "
        "encuentra multiplicadores mayores con economías cerradas, deuda baja, tipo de cambio "
        "fijo, tasas que no suben y recesión. Cada uno de esos factores tiene su lugar en una "
        "fórmula publicada: las importaciones y los impuestos en αG, la respuesta de la tasa "
        "en γ y los hogares que ahorran la deuda en la propensión a consumir. Este modelo no "
        "estima nada: muestra el mecanismo detrás de cada hallazgo.")),
        autores=(("Keynes y Hicks (el multiplicador con y sin la respuesta de la tasa); Mendoza (2019), "
        "la versión abierta con impuestos; Campbell y Mankiw (1989), los hogares que consumen "
        "su ingreso corriente. La evidencia por estado: FMI (2012) e Ilzetzki y otros, "
        "citados en 11067.")),
        supuestos=[
            "Precios fijos y corto plazo: es el IS-LM de economía abierta, con el tipo de cambio "
            "dado.",
            "La trampa de liquidez se representa con h → ∞: la tasa no sube cuando sube el gasto.",
            "Los hogares ricardianos no consumen su ingreso corriente: la propensión agregada es "
            "(1 − ricardianos)·c.",
            "Multiplicador de gasto en bienes: transferencias e impuestos tienen los suyos (m67).",
        ],
        ecuaciones=[
            Ecuacion("\\alpha_G = \\frac{1}{1-(c_1-m)(1-t)}",
                     "las fugas del gasto",
                     "lo que no se ahorra, no se importa y no se paga en impuestos vuelve a gastarse.",
                     fuente=Fuente(1149, "6", 10, "is the Keynesian multiplier, whose value is greater than the unit",
                                   "k = 1/[1 − (c1 − m)(1 − t)]"), numero="(6)",
                     relacion="literal",
                     notacion="k → αG"),
            Ecuacion("\\gamma = \\frac{h\\,\\alpha_G}{h + k\\,b\\,\\alpha_G}",
                     "el multiplicador con la tasa que responde",
                     "el mayor ingreso sube la demanda de dinero y la tasa; cuanto más pesa b·k/h, más "
                     "inversión se expulsa. Con h → ∞ (trampa de liquidez) es αG.",
                     fuente=Fuente(746, "244", 272, "El efecto del cambio de G está dado por",
                                   "γ y su lectura en los extremos (p. 245)"), numero="(10)",
                     relacion="literal",
                     notacion="k, b, h: sensibilidades del dinero y la inversión; b·k/h: el freno monetario"),
            Ecuacion("c_1 = (1-\\lambda_R)\\,c",
                     "los hogares ricardianos",
                     "quien ve la deuda como impuestos futuros no gasta el ingreso de hoy: baja la "
                     "propensión a consumir del conjunto.",
                     fuente=Fuente(378, "376", 398, "of consumption that is done by consumers in the first group, the change in",
                                   "ΔC = λΔY + (1 − λ)e"), numero="(8.22)",
                     relacion="algebra",
                     pasos="en (8.22) solo la fracción λ responde al ingreso corriente; con propensión c de ese "
                           "grupo y e = 0, ΔC = λ·c·ΔY, y λ = 1 − λR",
                     notacion="1 − λ → λR (ricardianos)"),
        ],
        intuicion=(("El viaje completo del multiplicador: 2.5 en m04 con propensión 0.6, 0.71 con la tasa "
                    "endógena (m10), 0 o 1.8 según el cambio (m49), cerca de 1 con una regla de Taylor (m60). Es "
                    "grande cuando los frenos duermen (tasa en el piso, economía cerrada) y chico cuando la tasa "
                    "responde, se importa o los hogares ahorran. En la base, una economía abierta con banco "
                    "central activo, cada sol rinde medio sol de demanda.")),
        equilibrio=(("El equilibrio de bienes y dinero con la tasa y el producto simultáneos: γ es la "
        "derivada dY/dG. Se comprueba contra (10) de Dornbusch y otros y en sus dos extremos.")),
        limitaciones=[
            "No es una estimación: son fórmulas con calibración ilustrativa (el caso peruano, m107).",
            "Sin dinámica: los multiplicadores acumulados difieren de los de impacto.",
            "Identificar un choque fiscal exógeno en los datos es el problema empírico central; aquí no se "
            "aborda.",
        ],
        evolucion=("Cierra el nivel 9 devolviendo la pregunta al terreno donde nació (m04): depende, y la fórmula "
                   "dice de qué. El nivel 10 examina qué pasa cuando todo esto falla a la vez (crisis); m107 mira "
                   "los datos peruanos."),
        fuentes=[Fuente(9910, "343", 367, "El debate terminó conociéndose como el debate sobre los multiplicadores fiscales",
                        "que el multiplicador depende del estado de la economía"),
                 Fuente(247, "438", 439, "multiplier of one is about right. This requires",
                        "una lectura empírica del multiplicador en 2009-2015")],
        graficos=[FuenteGrafica("reproduce", Fuente(11067, "13", 13, "superado la crisis (épocas normales) el",
                                       "barras del multiplicador por estado de la economía"),
                                "Gráfico 2",
                                ejes="estado en abscisas; multiplicador en ordenadas",
                                como="Barras del multiplicador del gasto por estado de la economía; la obra las estima "
                                     "(brecha positiva, lineal y negativa) y aquí salen de (10) de Dornbusch y otros con "
                                     "αG de Mendoza.")],
        referencias=[],
    ),
    escenarios=[
        Escenario("peru_normal", "abierto, banco central activo (freno 1,2), deuda baja",
                  _ESTADOS["peru_normal"],
                  "mult = 0.45: cada sol de gasto rinde menos de medio sol de demanda, con apertura y freno "
                  "monetario.",
                  cadena=["impulso fiscal", "la tasa responde", "parte se importa (m49)",
                          "mult < 1", "la política fiscal no actúa sola"],
                  fuente=Fuente(11067, "8", 8, "donde el stock de la deuda externa en relación al PBI es bajo y en",
                                "apertura y tipo flotante: multiplicador menor")),
        Escenario("gran_recesion_zlb", "tasa en el piso y economía semicerrada, como a principios de la crisis",
                  _ESTADOS["gran_recesion_zlb"],
                  "mult = 1.47: con la tasa quieta y poca fuga externa, el multiplicador supera a uno.",
                  cadena=["la tasa no responde al gasto (m12)", "el freno b·k/h se apaga",
                          "poca fuga importadora", "mult > 1", "vuelve el mecanismo de m04"],
                  fuente=Fuente(11067, "13", 13, "encuentran para un conjunto de economías que el multiplicador fiscal",
                                "mayor que uno a principios de la crisis")),
        Escenario("consolidacion_endeudada", "ajustar con deuda alta y BC activo",
                  _ESTADOS["consolidacion_endeudada"],
                  "mult = 0.43: los hogares ricardianos (m67) y el freno monetario achican el multiplicador; un "
                  "ajuste aquí contrae menos (m69).",
                  cadena=["deuda alta", "los hogares anticipan impuestos (m67): c1 = 0", "la tasa además responde",
                          "mult chico", "ajustar aquí contrae menos"],
                  fuente=Fuente(11067, "8", 8, "cambio es fijo y v) cuando las cuentas fiscales son sostenibles (bajos costos financieros), bajo",
                                "con deuda alta, multiplicador menor")),
    ],
    verificaciones=[
        Verificacion("el ZLB apaga al banco central (interacción clave)", _v_zlb_apaga_al_bc),
        Verificacion("la apertura come multiplicador (Ilzetzki et al.)", _v_apertura_come),
        Verificacion("los dos polos: Perú<1<ZLB", _v_peru_vs_zlb),
        Verificacion("la fórmula (10) de Dornbusch y otros", _v_formula_de_dornbusch),
        Verificacion("cada barra de estado es su escenario", _v_barra_es_escenario),
    ],
    notas="El cierre del arco m04→m70: el multiplicador depende de las fugas y de la respuesta de la tasa.",
)
