"""simuladores/macro/modelos/nivel_08/m55_nkpc.py — la curva de Phillips nuevo keynesiana (nivel 8).

La Phillips que mira al FUTURO (la de m14 miraba al pasado):
  π_t = β·π_{t+1} + κ·x_t
Iterando hacia adelante (π terminal = 0):
  π_t = κ · Σ_{j≥t} β^{j−t} · x_j
La inflación de HOY es el valor presente de TODAS las brechas futuras. La
pendiente κ nace de la rigidez de Calvo (m53): cae con θ, según (1−θ)(1−βθ)/θ; el
resto del factor depende de las preferencias y de la tecnología (Galí, cap. 3, pp. 8-10).
Consecuencia: no hay inercia intrínseca — sin brechas presentes ni futuras, π es cero ya.

Procedencia: Galí (2008, cap. 3, pp. 8-10, ecuaciones (16), (20) y (21)), en la
biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    ini, K = int(round(p["t_ini"])), int(round(p["K"]))
    T = max(int(round(T if T is not None else p["T"])), ini + K)   # la suma descontada recoge el boom entero
    t = np.arange(T + 1)
    x = np.where((t >= ini) & (t < ini + K), p["x_size"], 0.0)
    pi = np.zeros(T + 2)
    for j in range(T, -1, -1):                      # π_t = β π_{t+1} + κ x_t
        pi[j] = p["beta"] * pi[j + 1] + p["kappa"] * x[j]
    return t, x, pi[:-1]


def _curvas(p):
    t, x, pi = _sendas(p)
    return {"lineas": {"inflación $\\pi_t$": (t, pi, config.ROJO),
                       "brecha anunciada $x_t$": (t, x, config.AZUL2),
                       "cero": (t, np.zeros_like(pi), config.GRIS)},
            "anotacion": (f"$\\pi_0 = \\kappa\\,\\Sigma\\,\\beta^j x_j = {float(pi[0]):.3f}$\n"
                          f"boom de {p['x_size']:.1f} × {int(p['K'])} períodos desde "
                          f"$t={int(p['t_ini'])}$\n"
                          "la inflación de hoy YA contiene las brechas de mañana")}


def _resultados(p):
    t, x, pi = _sendas(p)
    ini, K = int(round(p["t_ini"])), int(round(p["K"]))
    cerrada = (p["kappa"] * p["x_size"] * p["beta"] ** ini
               * (1 - p["beta"] ** K) / (1 - p["beta"]))
    return {"π hoy (iteración)": float(pi[0]),
            "π hoy (fórmula cerrada)": cerrada,
            "π al iniciar el boom": float(pi[ini]),
            "π si la brecha fuera permanente (κx/(1−β))":
                p["kappa"] * p["x_size"] / (1 - p["beta"]),
            "descuento del futuro β": p["beta"]}


def _ecuaciones_calibradas(p):
    return [f"$\\pi_t = {p['beta']:.2f}\\,\\pi_{{t+1}} + {p['kappa']:.2f}\\,x_t$",
            f"$\\pi_0 = {p['kappa']:.2f} \\times {p['x_size']:.1f} \\times "
            f"{p['beta']:.2f}^{{{int(p['t_ini'])}}}\\,\\frac{{1-{p['beta']:.2f}^{{{int(p['K'])}}}}}"
            f"{{1-{p['beta']:.2f}}} = {float(_sendas(p)[2][0]):.3f}$"]


_P0 = {"beta": 0.97, "kappa": 0.2, "x_size": 2.0, "K": 4.0, "t_ini": 3.0, "T": 14.0}


def _v_suma_cerrada():
    r = _resultados(_P0)
    return abs(r["π hoy (iteración)"] - r["π hoy (fórmula cerrada)"]) < 1e-12, \
        f"la recursión reproduce la suma geométrica cerrada ({r['π hoy (iteración)']:.4f})"


def _v_permanente():
    p = dict(_P0, t_ini=0.0, K=600.0, T=600.0)
    _, _, pi = _sendas(p)
    teo = p["kappa"] * p["x_size"] / (1 - p["beta"])
    return abs(float(pi[0]) - teo) / teo < 1e-6, \
        (f"con brecha permanente, π = κx/(1−β) = {teo:.2f}: pequeñas brechas sostenidas "
         "son MUCHA inflación (el descuento apenas muerde)")


def _v_descuento_beta():
    pi_3 = float(_sendas(dict(_P0, t_ini=3.0))[2][0])
    pi_6 = float(_sendas(dict(_P0, t_ini=6.0))[2][0])
    return abs(pi_6 / pi_3 - _P0["beta"] ** 3) < 1e-9, \
        (f"alejar el boom 3 períodos multiplica π_0 por β³ = {_P0['beta'] ** 3:.4f} exacto: "
         "el futuro pesa, descontado")


def _v_sin_inercia():
    p = dict(_P0, x_size=0.0)
    _, _, pi = _sendas(p)
    return bool(np.all(np.abs(pi) < 1e-12)), \
        ("sin brechas presentes NI futuras, π = 0 en todo t: la NKPC pura no tiene "
         "inercia — la inflación de ayer no pesa en la de hoy")


def _v_boom_entero():
    """La recursión da la suma geométrica en todo el rango: la senda dibujada no corta el boom."""
    malos = []
    for ini in (0.0, 3.0, 8.0):
        for K in (1.0, 4.0, 8.0):
            for T in (8.0, 14.0, 30.0):
                r = _resultados(dict(_P0, t_ini=ini, K=K, T=T))
                if abs(r["π hoy (iteración)"] - r["π hoy (fórmula cerrada)"]) > 1e-12:
                    malos.append((ini, K, T))
    return not malos, ("en las 27 combinaciones de inicio, duración y períodos la recursión da κ·Σβ^j·x entera"
                       if not malos else f"se corta en {malos[:3]}")


MODELO = Modelo(
    id="m55", nivel=8,
    nombre="Curva de Phillips nuevo keynesiana (NKPC)",
    xlabel="Período $t$", ylabel="Desviaciones",
    parametros=[
        Parametro("x_size", _P0["x_size"], -3, 4, 0.5, "Tamaño de la brecha anunciada", grupo="anuncio",
                  unidad="pp",
                  definicion="brecha del producto en cada período del boom"),
        Parametro("K", _P0["K"], 1, 8, 1, "Duración del boom K", grupo="anuncio", unidad="períodos",
                  definicion="cuántos períodos dura el boom"),
        Parametro("t_ini", _P0["t_ini"], 0, 8, 1, "Inicio del boom", grupo="anuncio", unidad="período",
                  definicion="período en que empieza el boom anunciado"),
        Parametro("kappa", _P0["kappa"], 0.05, 0.6, 0.05, "Pendiente κ (de Calvo, m53)", grupo="estructura",
                  definicion="rigidez alta (θ↑) ⇒ κ baja: la Phillips se aplana"),
        Parametro("beta", _P0["beta"], 0.90, 0.99, 0.01, "Descuento β", grupo="estructura",
                  definicion="peso de la inflación esperada en la de hoy"),
        Parametro("T", _P0["T"], 8, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan; al menos hasta que termina el boom (inicio + K)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los precios los ponen firmas que miran al futuro, ¿de quién es hija la inflación de hoy?",
        variables=[("π_t", "inflación — valor presente de brechas futuras"),
                   ("x_t", "la brecha — el costo marginal en versión macro"),
                   ("κ", "la pendiente — nacida de la rigidez θ de m53"),
                   ("β", "el descuento — cuánto pesa el mañana en el precio de hoy")],
        derivacion=["\\pi_t = \\beta\\,\\pi_{t+1} + \\kappa\\,x_t",
                    "\\pi_t = \\kappa\\,x_t + \\beta\\kappa\\,x_{t+1} + \\beta^2\\,\\pi_{t+2}",
                    "\\pi_t = \\kappa \\sum_{j\\ge t} \\beta^{\\,j-t}\\,x_j"],
        contexto=("La Phillips de m14 miraba por el retrovisor (πe = π pasada); la NKPC nace de firmas de "
                  "Calvo (m53) que, al reajustar, fijan el precio mirando los costos presentes y esperados del"
                  " tiempo que ese precio vivirá — o sea, el futuro. El resultado invierte la herencia de la "
                  "inflación: no viene del pasado, es PROFECÍA. De ahí su promesa (si se esperan brechas "
                  "nulas, la inflación cae ya: el fundamento de m40-m41) y su límite (no tiene inercia propia:"
                  " la inflación de ayer no pesa en la de hoy)."),
        autores=("Galí (2008), en la biblioteca: la derivación desde Calvo (1983, también en la biblioteca; "
                 "véase m53). Woodford; Clarida, Galí y Gertler — menciones."),
        supuestos=[
            "Expectativas RACIONALES con previsión de la senda de brechas (aquí: anunciada y creída).",
            "κ constante, heredada de θ (m53): no cambia con la inflación.",
            "π terminal = 0: el ancla de largo plazo (la meta de m40) cierra la recursión.",
        ],
        ecuaciones=[
            Ecuacion("\\pi_t = \\beta\\,\\pi_{t+1} + \\kappa\\,x_t", "la NKPC",
                     "la inflación de hoy tiene DOS padres: la brecha presente (κx) y la "
                     "inflación que se espera para mañana (βπ') — el pasado no aparece.",
                     fuente=Fuente(483, "10 (cap. 3)", 63, "constitutes one of the key",
                                   "π = βEπ(+1) + κy"), numero="(21)",
                     notacion="y → x; previsión perfecta",
                     relacion="literal"),
            Ecuacion("\\pi_t = \\kappa\\sum_{j\\ge t}\\beta^{j-t}x_j", "la inflación como profecía",
                     "todo boom futuro anunciado sube la inflación DESDE HOY (verificado con "
                     "descuento β^j exacto): la gemela de la IS de m54.",
                     fuente=Fuente(483, "8 (cap. 3)", 61, "current and expected future deviations of real marginal costs from steady",
                                   "(16) resuelta hacia adelante"), numero="(16)",
                     notacion="y → x; previsión perfecta",
                     relacion="algebra",
                     pasos="de π = βπ(+1) + κy (21), iterando hacia delante; es la suma de la p. 8, sin número, "
                           "con λ·mc = κ·y por (20)"),
        ],
        intuicion=("Las dos curvas del NK son la misma idea en espejos: la demanda de hoy suma tasas futuras "
                   "(m54) y la inflación de hoy suma, descontadas, brechas futuras (m55). Por eso la política "
                   "es GESTIÓN DE EXPECTATIVAS: lo que se espera de las brechas ya está en la inflación de "
                   "hoy. Y por eso importa la credibilidad (m41): un anuncio que nadie cree no mueve la suma."),
        equilibrio=("Trayectoria única dada la senda de brechas y el ancla terminal (recursión = suma cerrada,"
                    " verificado). La inflación con brecha permanente, κx/(1−β), muestra el peso del futuro: "
                    "con β = 0.97 son 33 veces la inflación κx de un solo período de brecha."),
        limitaciones=[
            ("Sin inercia intrínseca (verificado: sin brechas, π=0 instantáneo): si la inflación observada es "
             "persistente por sí misma, esta curva sola no lo explica (m14 sí la tiene)."),
            "κ se toma como dada: estimarla con datos es un problema econométrico aparte.",
            "Anuncios creídos al 100%: la fe es endógena a la historia del banco central (m41).",
        ],
        evolucion=("Con la IS de m54 y esta NKPC, solo falta cerrar quién decide la "
                   "senda de tasas: la regla de Taylor (m38). m56 junta las tres "
                   "ecuaciones y resuelve el sistema racional completo — el modelo "
                   "canónico de la política monetaria moderna."),
        fuentes=[Fuente(483, "10 (cap. 3)", 63, "is often referred to as the new Keynesian Phillips curve",
                        "π_t = β E π_{t+1} + κ x_t")],
        graficos=[FuenteGrafica("deriva", Fuente(483, "8 (cap. 3)", 61, "current and expected future deviations of real marginal costs from steady",
                                       "(16) hacia adelante"),
                                "(16)",
                                ejes="período en abscisas; brecha e inflación en ordenadas",
                                como="La suma descontada de (16), con (20) y (21), para una senda de brechas "
                                     "anunciada.",
                                busqueda=[483, 378, 132])],
    ),
    escenarios=[
        Escenario("boom_anunciado", "brecha +3 durante 4 períodos desde t=3",
                  {"x_size": 3.0},
                  ("π sube DESDE HOY (2.1%) aunque el boom empieza en t=3: los precios nuevos ya lo incorporan"
                   " — la inflación como profecía."),
                  cadena=["anuncio de boom futuro", "las firmas que reajustan hoy miran esa demanda",
                          "suben el precio YA", "π_0 = κΣβ^j x_j", "el futuro factura por adelantado"],
                  fuente=Fuente(483, "8 (cap. 3)", 61, "current and expected future deviations of real marginal costs from steady",
                                "lo esperado sube la inflación hoy")),
        Escenario("enfriamiento_anunciado", "brechas negativas creíbles (x = −2)",
                  {"x_size": -2.0},
                  ("π cae desde hoy (−1.4) aunque las brechas negativas empiezan en t=3: la recesión anunciada"
                   " ya baja la inflación, con su letra chica (hace falta que TODOS crean)."),
                  cadena=["anuncio creíble de apretón",
                          "los precios nuevos nacen más bajos",
                          "π cae desde t=0",
                          "la brecha negativa llega después",
                          "al terminar, π vuelve a cero"],
                  fuente=Fuente(483, "8 (cap. 3)", 61, "current and expected future deviations of real marginal costs from steady",
                                "lo esperado a la baja la reduce hoy")),
        Escenario("phillips_empinada", "κ = 0.5 (poca rigidez, θ bajo)",
                  {"kappa": 0.5},
                  ("el mismo anuncio produce 2.5 veces más inflación (3.5 en vez de 1.4): con precios ágiles "
                   "cada brecha pesa más — y bajar la inflación pide menos brecha."),
                  cadena=["↓θ (m53)", "↑κ", "cada brecha mueve más los precios",
                          "π más sensible: potencia y castigo crecen juntos"],
                  fuente=Fuente(483, "8 (cap. 3)", 61, "is strictly decreasing in the index of price stickiness",
                                "menos rigidez, pendiente mayor")),
    ],
    verificaciones=[
        Verificacion("recursión = suma geométrica cerrada", _v_suma_cerrada),
        Verificacion("brecha permanente ⇒ π = κx/(1−β)", _v_permanente),
        Verificacion("el futuro pesa β^j exacto", _v_descuento_beta),
        Verificacion("sin brechas, π=0: cero inercia intrínseca", _v_sin_inercia),
        Verificacion("la suma recoge el boom entero con cualquier T", _v_boom_entero),
    ],
    notas="La gemela de m54: la demanda suma tasas; la inflación descuenta brechas. m56 las casa.",
)
