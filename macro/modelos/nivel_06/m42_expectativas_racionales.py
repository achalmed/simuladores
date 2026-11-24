"""simuladores/macro/modelos/nivel_06/m42_expectativas_racionales.py — expectativas racionales (nivel 6, cierre).

Oferta de Lucas: solo las SORPRESAS mueven el producto:
  y_t = ȳ + β(π_t − πe_t)
Experimento: una expansión monetaria eleva π de 0 a gM. Se
comparan DOS públicos ante la MISMA política:
  adaptativos (πe = π_{t−1}): un período de boom — luego nada.
  racionales: si la política fue ANUNCIADA, πe salta con ella → NINGÚN boom
              (proposición de inefectividad); si fue sorpresa, un período.
Al final, en ambos mundos queda solo la inflación: m35 otra vez, ahora con
el reloj de las expectativas como protagonista.

El período del cambio y el horizonte no son parámetros: la figura es π-y, sin eje de tiempo, y ninguna
magnitud depende de ellos (el boom dura lo que tarda πe en alcanzar a π, sea cuando sea).

Procedencia: De Gregorio (182, cap. 21), que remite a Muth (1961), Lucas
(1972, 1973, 1976) y Sargent y Wallace (1975).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


_T, _TA = 12, 4        # la historia que se recorre: la inflación pasa de 0 a gM en t = 4 y se mira hasta t = 12


def _sendas(p, T=None):
    T, ta = _T if T is None else int(T), _TA
    t = np.arange(T + 1)
    pi = np.where(t >= ta, p["gM"], 0.0)
    pe_adap = np.concatenate(([0.0], pi[:-1]))                    # πe = π_{t−1}
    if p["anunciada"] >= 0.5:                                     # anticipada
        pe_rac = pi.copy()
    else:                                                         # sorpresa en ta
        pe_rac = np.where(t > ta, p["gM"], 0.0)
    y_adap = p["ybar"] + p["beta"] * (pi - pe_adap)
    y_rac = p["ybar"] + p["beta"] * (pi - pe_rac)
    return t, pi, y_adap, y_rac


def _curvas(p):
    t, pi, y_adap, y_rac = _sendas(p)
    y = p["ybar"] + np.linspace(-1.6, 1.6, 100) * max(p["beta"] * p["gM"], 0.5)
    oa = lambda pe: pe + (y - p["ybar"]) / p["beta"]
    return {"lineas": {"OA con $\\pi^e = 0$": (y, oa(0.0), config.ROJO),
                       "OA' con $\\pi^e = g_M$": (y, oa(p["gM"]), config.AZUL2),
                       "producto natural $\\bar{y}$": (np.full(2, p["ybar"]), np.array([-0.6, 1.6]) * max(p["gM"], 1.0), config.GRIS),
                       "política: $\\pi = g_M$": (y, np.full_like(y, p["gM"]), config.VERDE)},
            "puntos": [(p["ybar"], 0.0, "antes"), (float(y_adap[_TA]), p["gM"], "adaptativas, al anuncio"),
                       (float(y_rac[_TA]), p["gM"], "racionales, al anuncio")],
            "anotacion": (f"política {'ANUNCIADA' if p['anunciada'] >= 0.5 else 'SORPRESIVA'}\n"
                          f"racionales: {'ningún' if p['anunciada'] >= 0.5 else 'UN período de'} boom\n"
                          f"adaptativos: un período de boom — luego solo inflación")}


def _resultados(p):
    t, pi, y_adap, y_rac = _sendas(p)
    return {"boom máximo (adaptativas)": float(y_adap.max() - p["ybar"]),
            "boom máximo (racionales)": float(y_rac.max() - p["ybar"]),
            "períodos con y>ȳ (adaptativas)": float(np.sum(y_adap > p["ybar"] + 1e-12)),
            "períodos con y>ȳ (racionales)": float(np.sum(y_rac > p["ybar"] + 1e-12)),
            "π final (%) — en ambos mundos": float(pi[-1])}


def _ecuaciones_calibradas(p):
    _t, _pi, ya, yr = _sendas(p)
    return [f"$y_t = {p['ybar']:.0f} + {p['beta']:.2f}\\,(\\pi_t - \\pi^e_t)$",
            f"$\\pi = {p['gM']:.1f}, \\quad \\mathrm{{adaptativas:}} \\max y = {ya.max():.2f}$",
            f"$\\mathrm{{racionales:}} \\max y = {yr.max():.2f}$"]


_P0 = {"gM": 4.0, "beta": 0.5, "ybar": 100.0, "anunciada": 1.0}


def _v_inefectividad():
    _, _, _, y_rac = _sendas(_P0)
    return bool(np.all(np.abs(y_rac - _P0["ybar"]) < 1e-12)), \
        ("política anunciada + expectativas racionales ⇒ y = ȳ en TODOS los períodos: "
         "lo anticipado no mueve la actividad (inefectividad)")


def _v_adaptativas_un_boom():
    _, _, y_adap, _ = _sendas(_P0)
    ta = _TA
    boom = y_adap - _P0["ybar"]
    ok = (abs(boom[ta] - _P0["beta"] * _P0["gM"]) < 1e-12
          and bool(np.all(np.abs(np.delete(boom, ta)) < 1e-12)))
    return ok, (f"con aprendizaje rezagado el boom es EXACTAMENTE β·gM = "
                f"{_P0['beta'] * _P0['gM']:.1f} y dura UN período: lo que tarda πe en alcanzar a π")


def _v_sorpresa_iguala():
    p = dict(_P0, anunciada=0.0)
    _, _, y_adap, y_rac = _sendas(p)
    return bool(np.all(np.abs(y_adap - y_rac) < 1e-12)), \
        ("si la política es SORPRESA, racionales y adaptativos reaccionan idéntico "
         "(un boom de un período): solo lo no anticipado funciona — una vez")


def _v_solo_precios():
    t, pi, y_adap, y_rac = _sendas(_P0, T=60)
    ok = (abs(float(y_adap[-1]) - _P0["ybar"]) < 1e-12
          and abs(float(pi[-1]) - _P0["gM"]) < 1e-12)
    return ok, ("a largo plazo, en ambos mundos y = ȳ y π = gM: la política dejó solo "
                "precios — la neutralidad (m35) con el reloj de expectativas explícito")


MODELO = Modelo(
    id="m42", nivel=6,
    nombre="Expectativas racionales",
    xlabel="Producto $y$ (índice)", ylabel="Inflación $\\pi$ (%)",
    parametros=[
        Parametro("anunciada", _P0["anunciada"], 0, 1, 1, "¿Política anunciada? (1 sí, 0 sorpresa)",
                  grupo="experimento",
                  definicion="TODO el resultado depende de este interruptor"),
        Parametro("gM", _P0["gM"], 1, 10, 0.5, "Expansión: inflación resultante (%)", grupo="experimento",
                  unidad="%",
                  definicion="inflación que deja la expansión desde el período del cambio"),
        Parametro("beta", _P0["beta"], 0.1, 1.5, 0.1, "Potencia de la sorpresa β", grupo="estructura",
                  definicion="cuánto producto compra un punto de π no anticipada"),
        Parametro("ybar", _P0["ybar"], 80, 120, 5, "Producto natural ȳ", grupo="estructura", unidad="índice",
                  definicion="producto sin sorpresas de inflación"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el público entiende la política tan bien como quien la hace, ¿qué le queda por hacer a la política?",
        variables=[("y_t", "producto — solo se mueve con SORPRESAS"),
                   ("πe_t", "expectativas — el corazón del modelo: ¿miran atrás o entienden?"),
                   ("anunciada", "el experimento: información vs sorpresa")],
        derivacion=["y_t = \\bar{y} + \\beta\\,(\\pi_t - \\pi^e_t) \\;\\;(oferta\\;de\\;Lucas)",
                    "racionales: \\; \\pi^e_t = E[\\pi_t | información_t]",
                    "política\\;anunciada \\Rightarrow \\pi^e_t = \\pi_t \\Rightarrow y_t = \\bar{y}\\;\\forall t"],
        contexto=("Muth (1961) fue el precursor de una disciplina: en el modelo, la gente "
                  "entiende el modelo. Lucas (1972) la llevó a la oferta "
                  "agregada: si el producto solo responde a sorpresas y el público "
                  "anticipa la política sistemática, la política sistemática NO "
                  "mueve el producto (De Gregorio, 182, p. 596). Los booms de m14 y m25 "
                  "eran hijos del aprendizaje lento; con racionalidad, la "
                  "desinflación anunciada y creíble puede ser gratis — y la crítica "
                  "de Lucas (1976) advierte que los coeficientes estimados "
                  "bajo un régimen cambian cuando cambia el régimen."),
        autores=("Muth (1961); Lucas (1972; crítica, 1976); Sargent y "
                 "Wallace (1975), según De Gregorio (182, pp. 592-597)."),
        supuestos=[
            "El público conoce la ESTRUCTURA y la regla de política: errores solo por información, nunca sistemáticos.",
            "Los precios son flexibles dado πe: toda la fricción está en la información (los NK añadirán rigidez REAL, m53).",
            "La 'sorpresa' es el único canal real del dinero (oferta de Lucas).",
        ],
        ecuaciones=[
            Ecuacion("y_t = \\bar{y} + \\beta(\\pi_t - \\pi^e_t)", "oferta de Lucas",
                     "producir sobre lo natural exige ENGAÑAR: precios efectivos sobre los esperados. Sin sorpresa, "
                     "no hay palanca.",
                     fuente=Fuente(182, "591", 612, "fuera reemplazado por las expectativas",
                                   "yt = ȳ + α(πt − πet)"), numero="(21.5)",
                     relacion="literal",
                     notacion="α → β; con las expectativas racionales de Lucas es (21.10) y (21.19), en p − pe"),
            Ecuacion("y_t = \\bar{y} + \\beta(\\pi_t - \\pi_{t-1})", "con expectativas adaptativas",
                     "quien mira la inflación de ayer solo se equivoca el período del cambio: de ahí el boom de un "
                     "período.",
                     fuente=Fuente(182, "591", 612, "Esta ecuación muestra que la única forma que",
                                   "yt = ȳ + α(πt − πt−1)"), numero="(21.4)",
                     relacion="literal",
                     notacion="α → β; πet = πt−1"),
            Ecuacion("\\pi^e_t = \\pi_t \\;\\Rightarrow\\; y_t = \\bar{y}", "proposición de inefectividad",
                     "lo anticipado ya está en los contratos: la política sistemática solo elige la inflación — el "
                     "sesgo de m41 nace exactamente aquí.",
                     fuente=Fuente(182, "591", 612, "fuera reemplazado por las expectativas",
                                   "(21.5)"), numero="(21.5)",
                     relacion="algebra",
                     pasos="(21.5) con πet = πt, la expectativa racional de una política anunciada (p. 596: lo "
                           "anticipado está incorporado en las expectativas)",
                     notacion="α → β"),
        ],
        intuicion=("Contra un público que aprende con rezago, la política juega "
                   "ajedrez contra alguien que repite la última jugada; contra uno "
                   "racional, juega contra alguien que lee su estrategia. El gráfico "
                   "es el veredicto: con expectativas adaptativas la economía se mueve "
                   "un período sobre la OA roja (πe = 0) y produce más; con racionales y "
                   "anuncio, la OA ya es la azul (πe = gM) y el producto no se mueve. La "
                   "esperanza que deja: si las sorpresas no dan producto, la "
                   "DESINFLACIÓN creíble tampoco lo quita — el fundamento del θ alto "
                   "de m40."),
        equilibrio=("y = ȳ es el único reposo; los desvíos duran lo que dure la "
                    "información incompleta (un período aquí). Verificado: "
                    "inefectividad exacta, boom adaptativo = β·gM exacto, sorpresa "
                    "iguala mundos, largo plazo solo precios."),
        limitaciones=[
            "Demasiado filo: con contratos largos y rigideces reales, la política anticipada SÍ tiene efectos (nuevos keynesianos, m53-m56) — racionalidad no implica impotencia.",
            "Racionalidad plena es cara: aprendizaje, atención limitada y heterogeneidad la matizan (menciones).",
            "La inefectividad es sobre el PRODUCTO: la política sigue eligiendo inflación, bienestar y distribución.",
        ],
        evolucion=("Cierra el nivel 6 y arma la síntesis moderna: expectativas "
                   "racionales (m42) + rigideces nominales (m21) + regla de Taylor "
                   "(m38) = el modelo nuevo keynesiano de 3 ecuaciones (m53-m56, "
                   "nivel 8). Y deja la lección metodológica que gobierna el nivel "
                   "12: estimar reglas y curvas peruanas exige respetar los cambios "
                   "de régimen — la crítica de Lucas en la práctica."),
        fuentes=[Fuente(182, "596", 617, "solo los shocks no anticipados al nivel de precios tienen efectos reales",
                        "la oferta de Lucas y la inefectividad de la política anticipada")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "591", 612, "fuera reemplazado por las expectativas",
                                "yt = ȳ + α(πt − πet)"),
                                "(21.5)",
                                ejes="producto en abscisas; inflación en ordenadas",
                                como="OA y OA′ son (21.5) con πe = 0 y πe = gM; la vertical, y = ȳ; la horizontal, "
                                     "la inflación que fija la política. La Figura 22.1 (p. 616) dibuja las mismas "
                                     "OA y OA′ con la regla RPM, que aquí no está: se toma solo su idea.",
                                busqueda=[182, 336, 132])],
    ),
    escenarios=[
        Escenario("politica_anunciada", "una expansión mayor (π = 6%), comunicada con anticipación",
                  {"anunciada": 1.0, "gM": 6.0},
                  "los racionales reprecian TODO al anuncio: ni un período de boom — "
                  "la inefectividad en su forma pura; los adaptativos regalan uno.",
                  cadena=["anuncio creíble", "πe racional salta YA", "π−πe = 0 siempre",
                          "y = ȳ en todo t", "solo queda la inflación elegida"],
                  fuente=Fuente(182, "596", 617, "cualquier cambio anticipado de la",
                                "lo anticipado no mueve la actividad")),
        Escenario("politica_sorpresa", "el banco central actúa sin avisar",
                  {"anunciada": 0.0},
                  "ambos públicos son sorprendidos UN período: lo no anticipado "
                  "funciona — una vez, y al costo de enseñarle al público a desconfiar (m41).",
                  cadena=["acción sin anuncio", "π sube sin que πe lo supiera",
                          "sorpresa: boom de un período", "πe se corrige al ver",
                          "el truco no se puede repetir sistemáticamente"],
                  fuente=Fuente(182, "596", 617, "solo los shocks no anticipados al nivel de precios tienen efectos reales",
                                "lo no anticipado sí la mueve")),
        Escenario("sorpresas_potentes", "economía muy sensible: β = 1.2",
                  {"beta": 1.2, "anunciada": 0.0},
                  "la sorpresa rinde más producto… y por eso mismo (m41) la "
                  "tentación y el sesgo son mayores: β alto es un arma de doble filo.",
                  cadena=["↑β", "cada punto de sorpresa compra más y",
                          "boom mayor — una vez", "y mayor tentación en m41"],
                  fuente=Fuente(182, "596", 617, "la pendiente de la curva de Phillips depende de los",
                                "α mayor: la misma sorpresa mueve más el producto")),
    ],
    verificaciones=[
        Verificacion("inefectividad: anunciada+racionales ⇒ y=ȳ siempre", _v_inefectividad),
        Verificacion("adaptativas: boom = β·gM, un solo período", _v_adaptativas_un_boom),
        Verificacion("la sorpresa iguala a los dos públicos", _v_sorpresa_iguala),
        Verificacion("a largo plazo, solo precios (m35 revisitada)", _v_solo_precios),
    ],
    notas="Cierra el nivel 6: contra un público que entiende, la política solo elige la inflación — salvo que existan rigideces (nivel 8).",
)
