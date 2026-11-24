"""simuladores/macro/modelos/nivel_09/m66_deficit_fiscal.py — déficit estructural vs cíclico (nivel 9).

El déficit OBSERVADO mezcla dos cosas que exigen respuestas opuestas:
  déficit observado = déficit ESTRUCTURAL − ε·brecha
El término cíclico (−ε·brecha) son los estabilizadores automáticos (m04:
los impuestos caen y el gasto social sube solos en recesión). Los errores
clásicos de lectura:
  en RECESIÓN el observado exagera el desequilibrio (ajustar sería m69);
  en BOOM el observado lo esconde (el "superávit" ilusorio pre-crisis).
La regla fiscal chilena se escribe sobre el estructural (De Gregorio, 182,
p. 153).

Procedencia: De Gregorio (Calibre 182), Blanchard (9910) y Dornbusch y otros
(746), en la biblioteca; calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _deficits(p):
    ciclico = -p["eps"] * p["brecha"]
    return p["def_est"], ciclico, p["def_est"] + ciclico


def _curvas(p):
    est, cic, obs = _deficits(p)
    br = np.linspace(-6, 6, 100)
    return {"lineas": {"superávit observado $-(est - \\varepsilon\\,brecha)$": (br, -(est - p["eps"] * br), config.AZUL2),
                       "superávit estructural": (br, np.full_like(br, -est), config.DORADO),
                       "equilibrio": (br, np.zeros_like(br), config.GRIS)},
            "puntos": [(0.0, -est, "brecha cero"), (p["brecha"], -obs, "observado")],
            "anotacion": (f"brecha del producto: {p['brecha']:+.1f}% (m16)\n"
                          f"observado = {est:.1f} + ({cic:+.1f}) = {obs:.1f}% del PIB\n"
                          "el titular mezcla decisión y ciclo")}


def _resultados(p):
    est, cic, obs = _deficits(p)
    return {"déficit estructural (% PIB)": est,
            "componente cíclico": cic,
            "déficit observado": obs,
            "estabilizadores automáticos |ε·brecha|": abs(cic),
            "error de leer el observado": obs - est}


def _ecuaciones_calibradas(p):
    est, cic, obs = _deficits(p)
    return [f"$obs = {est:.1f} - {p['eps']:.2f} \\times ({p['brecha']:+.1f}) = {obs:.2f}$"]


_P0 = {"def_est": 1.5, "eps": 0.4, "brecha": -3.0}


def _v_descomposicion():
    """Se recupera lo estructural sin conocerlo: la recta de obs en la brecha, y la línea dibujada pasa por −obs."""
    br = np.array([-5.0, -2.0, 1.0, 4.0])
    obs = np.array([_deficits(dict(_P0, brecha=b))[2] for b in br])
    pend, orden = np.polyfit(br, obs, 1)
    x, y, _c = next(iter(_curvas(_P0)["lineas"].values()))
    dibujado = -float(np.interp(_P0["brecha"], x, y))
    ok = abs(orden - _P0["def_est"]) < 1e-9 and abs(pend + _P0["eps"]) < 1e-9 and abs(dibujado - _deficits(_P0)[2]) < 1e-9
    return bool(ok), (f"de cuatro déficits observados se recuperan el estructural ({orden:.1f}) y el ε ({-pend:.1f}); "
                      f"la recta dibujada da el observado ({dibujado:.1f}) en la brecha")


def _v_brecha_cero():
    est, cic, obs = _deficits(dict(_P0, brecha=0.0))
    return abs(obs - est) < 1e-12, \
        "con brecha cero el observado ES el estructural: solo en el potencial se ve la verdad"


def _v_boom_esconde():
    est, cic, obs = _deficits(dict(_P0, brecha=4.0))
    return obs < est, (f"con brecha +4%, el observado ({obs:.1f}) esconde al estructural "
                       f"({est:.1f}): un superávit del ciclo, no de la política")


def _v_estabilizadores():
    cic1 = _deficits(dict(_P0, brecha=-2.0))[1]
    cic2 = _deficits(dict(_P0, brecha=-4.0))[1]
    return abs(cic2 - 2 * cic1) < 1e-12, \
        (f"el componente cíclico escala lineal con la brecha ({cic1:.1f}→{cic2:.1f}): "
         "los estabilizadores de m04 trabajando solos, sin decreto")


MODELO = Modelo(
    id="m66", nivel=9,
    nombre="Déficit fiscal (estructural vs cíclico)",
    xlabel="Brecha del producto (%)", ylabel="Superávit fiscal (% del PIB)",
    parametros=[
        Parametro("brecha", _P0["brecha"], -6, 6, 0.5, "Brecha del producto (%)", grupo="ciclo",
                  definicion="la de m16 — con su incertidumbre de medición a cuestas", unidad="%"),
        Parametro("def_est", _P0["def_est"], -2, 4, 0.25, "Déficit estructural (% PIB)", grupo="decisión",
                  definicion="lo que queda con la economía en su potencial", unidad="% del PIB"),
        Parametro("eps", _P0["eps"], 0.1, 0.7, 0.05, "Sensibilidad cíclica ε", grupo="estructura",
                  definicion="cuánto déficit genera solo cada punto de brecha", unidad="% del PIB por pp"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿El déficit del titular es decisión o es ciclo — y por qué confundirlos produce los dos peores errores fiscales?",
        variables=[("estructural", "la política de verdad — lo que hay con brecha cero"),
                   ("cíclico", "los estabilizadores automáticos — el ciclo pasando factura solo"),
                   ("observado", "el titular — la mezcla que engaña en ambas direcciones")],
        derivacion=["obs = est - \\varepsilon \\cdot brecha",
                    "brecha < 0 \\Rightarrow obs > est \\;(la\\;recesión\\;exagera)",
                    "brecha > 0 \\Rightarrow obs < est \\;(el\\;boom\\;esconde)"],
        contexto=("Confundir el déficit observado con el estructural lleva a dos errores: ajustar en recesión "
                  "porque el observado subió (cuando era el ciclo: la puerta a m69) y celebrar en el boom un "
                  "superávit que es cíclico. El balance estructural, o ajustado del ciclo, corrige los ingresos y "
                  "el gasto por la brecha (De Gregorio, 182, p. 151); Chile escribe su regla fiscal sobre él "
                  "(182, p. 153). El precio es que hay que estimar la brecha, con toda la incertidumbre de m16."),
        autores=("Blanchard (9910), el déficit ajustado del ciclo; De Gregorio (182), el balance estructural y la "
                 "regla chilena; Dornbusch y otros (746), el superávit como función del ingreso."),
        supuestos=[
            "ε lineal y estable: la sensibilidad real depende de la estructura tributaria.",
            "La brecha es observable: es la MISMA niebla de m16 — las reglas estructurales heredan sus revisiones.",
            "Sin precios de materias primas: donde el fisco depende del cobre o del petróleo, esos ingresos se "
            "valoran a precios de tendencia (182, p. 151; m103).",
        ],
        ecuaciones=[
            Ecuacion("obs = est - \\varepsilon\\,brecha", "la descomposición",
                     "una recta en la brecha: ε son los estabilizadores de m04 institucionalizados "
                     "— impuestos que caen y gasto social que sube sin que nadie firme nada.",
                     fuente=Fuente(9910, "464", 488, "El primer paso es sencillo. Según una regla general fiable, una caída de la producción",
                                   "una caída de 1 % sube el déficit 0,5 % del PIB"), numero="s. n.",
                     notacion="0,5 → ε; el déficit con brecha cero es el estructural",
                     relacion="algebra",
                     pasos="la regla: cada 1 % menos de producción sube el déficit 0,5 % del PIB; déficit = "
                           "déficit con brecha cero − 0,5·brecha, con la sensibilidad como parámetro ε"),
        ],
        intuicion=("El déficit observado es un termómetro puesto al sol: mide la fiebre del paciente y además el "
                   "clima. El estructural lo pone a la sombra (brecha cero) y decide sobre la fiebre real. El "
                   "dividendo es doble: en recesión permite dejar trabajar a los estabilizadores (m68) y en el "
                   "boom muestra que parte del superávit es prestada por el ciclo."),
        equilibrio=("Descomposición contable exacta (verificada). Solo con brecha cero coinciden el observado y "
                    "el estructural."),
        limitaciones=[
            "Hereda TODA la incertidumbre de la brecha (m16): un estructural mal medido es un error con sello oficial.",
            "ε varía con la estructura tributaria y el tipo de shock (no es lo mismo recesión de consumo que de exportaciones).",
            "Para exportadores de materias primas falta el ajuste por precios (182, p. 151; m103).",
        ],
        evolucion=("Da el instrumento de medición que la política contracíclica (m68) necesita para no engañarse, "
                   "y el lenguaje en que se evalúa la austeridad (m69): ajustar lo estructural y dejar actuar lo "
                   "cíclico."),
        fuentes=[Fuente(182, "151", 172, "Conocido también como balance de pleno empleo o balance ajustado",
                        "el balance estructural"),
                 Fuente(9910, "464", 488, "una recesión provoca naturalmente un déficit y, por tanto, una expansión fiscal",
                        "el estabilizador automático: el componente cíclico")],
        graficos=[FuenteGrafica("reproduce", Fuente(746, "212", 240, "A continuación mostramos que los cambios de política fiscal afectan el presupuesto",
                                       "el superávit como función del ingreso"),
                                "FIGURA 9-6",
                                ejes="ingreso en abscisas (aquí, la brecha); superávit presupuestal en ordenadas",
                                como="La recta creciente del superávit; se añade la horizontal del saldo "
                                     "estructural, que es su valor con brecha cero.")],
    ),
    escenarios=[
        Escenario("recesion_que_asusta", "brecha −5%: el titular grita 3.5%",
                  {"brecha": -5.0},
                  "el observado (3.5%) más que duplica al estructural (1.5%): ajustar "
                  "por el titular sería apretar en plena recesión — el error que "
                  "m69 disecciona.",
                  cadena=["recesión (brecha<0)", "impuestos caen solos, gasto social sube",
                          "componente cíclico +2.0%", "el titular exagera",
                          "la regla estructural evita el pánico (m68)"],
                  fuente=Fuente(9910, "464", 488, "una recesión provoca naturalmente un déficit y, por tanto, una expansión fiscal",
                                "el déficit observado sube solo")),
        Escenario("boom_enganoso", "brecha +4%: el titular celebra",
                  {"brecha": 4.0},
                  "observado −0.1% (un superávit) con estructural de +1.5%: el boom pone 1.6 puntos que se van "
                  "cuando el ciclo gira.",
                  cadena=["boom (brecha>0)", "la recaudación cíclica sube", "el observado se ve sano",
                          "el estructural sigue en déficit", "cuando el ciclo gira, el superávit se va"],
                  fuente=Fuente(746, "211", 239, "Pero el gobierno no hizo nada que cambiara el déficit",
                                "más producción mejora el saldo sin ninguna decisión")),
        Escenario("regla_estructural", "déficit estructural 0 con recesión de −3%",
                  {"def_est": 0.0, "brecha": -3.0},
                  "el observado muestra 1.2% de déficit y está PERFECTO: son los "
                  "estabilizadores trabajando — la regla bien leída no los estrangula.",
                  cadena=["estructural en cero (la regla se cumple)",
                          "la recesión genera déficit cíclico", "el titular muestra rojo",
                          "no hay nada que corregir: es el seguro pagando (m68)"],
                  fuente=Fuente(9910, "463", 487, "Si el déficit efectivo es elevado pero el déficit ajustado del ciclo es cero",
                                "déficit con estructural cero: política coherente")),
    ],
    verificaciones=[
        Verificacion("descomposición exacta sin residuo", _v_descomposicion),
        Verificacion("con brecha cero, observado = estructural", _v_brecha_cero),
        Verificacion("el boom esconde el desequilibrio", _v_boom_esconde),
        Verificacion("estabilizadores lineales en la brecha (m04)", _v_estabilizadores),
    ],
    notas="El termómetro al sol: el observado mide fiebre MÁS clima. La regla decide sobre la fiebre.",
)
