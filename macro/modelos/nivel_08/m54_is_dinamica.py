"""simuladores/macro/modelos/nivel_08/m54_is_dinamica.py — la curva IS dinámica (ecuación de Euler) — nivel 8.

La demanda con hogares racionales que miran al futuro:
  x_t = x_{t+1} − σ·(r_t − r_n)      (brecha hoy = brecha mañana − tasa real)
Iterando hacia adelante (con x_{T+1}=0):
  x_t = −σ · Σ_{j≥t} (r_j − r_n)
La brecha de HOY es la suma de TODAS las desviaciones de la tasa real, sin
descuento. Corolario: ANUNCIAR tasas futuras mueve el presente — forward
guidance.

Procedencia: Galí (2008, cap. 3, p. 10, ecuaciones (22) y (24)), en la
biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    ini, K = int(round(p["t_ini"])), int(round(p["K"]))
    T = max(int(round(T if T is not None else p["T"])), ini + K)   # la suma (24) recoge el apretón entero
    t = np.arange(T + 1)
    r_gap = np.where((t >= ini) & (t < ini + K), p["dr"], 0.0)
    x = np.zeros(T + 2)
    for j in range(T, -1, -1):                      # iteración hacia atrás
        x[j] = x[j + 1] - p["sigma"] * r_gap[j]
    return t, r_gap, x[:-1]


def _curvas(p):
    t, r_gap, x = _sendas(p)
    return {"lineas": {"brecha $x_t$ (demanda)": (t, x, config.AZUL2),
                       "tasa real anunciada $r_t$": (t, p["r_n"] + r_gap, config.ROJO),
                       "tasa natural $r_n$": (t, np.full(len(t), p["r_n"]), config.DORADO),
                       "cero": (t, np.zeros_like(x), config.GRIS)},
            "anotacion": (f"apretón de {p['dr']:.1f} pp × {int(p['K'])} períodos, "
                          f"anunciado para $t={int(p['t_ini'])}$\n"
                          f"impacto HOY: $x_0 = -\\sigma K\\,dr = "
                          f"{-p['sigma'] * p['K'] * p['dr']:.1f}$\n"
                          "el presente recoge TODO el futuro anunciado")}


def _resultados(p):
    t, r_gap, x = _sendas(p)
    ini, K = int(round(p["t_ini"])), int(round(p["K"]))
    return {"x hoy (t=0)": float(x[0]),
            "teórico −σ·K·dr": -p["sigma"] * p["K"] * p["dr"],
            "x al iniciar el apretón": float(x[ini]),
            "x al terminar el apretón": float(x[ini + K]),
            "tasa real durante el apretón": p["r_n"] + p["dr"],
            "suma de tasas futuras (t=0)": float(np.sum(r_gap))}


def _ecuaciones_calibradas(p):
    return [f"$x_t = x_{{t+1}} - {p['sigma']:.1f}\\,(r_t - r_n)$",
            f"$x_0 = -{p['sigma']:.1f} \\times {int(p['K'])} \\times {p['dr']:.1f} "
            f"= {-p['sigma'] * p['K'] * p['dr']:.1f}$"]


_P0 = {"sigma": 1.0, "dr": 1.0, "K": 4.0, "t_ini": 3.0, "T": 14.0, "r_n": 2.0}


def _v_suma_de_futuras():
    _, r_gap, x = _sendas(_P0)
    teo = -_P0["sigma"] * np.sum(r_gap)
    return abs(float(x[0]) - teo) < 1e-12, \
        (f"x_0 = −σ·Σ(tasas futuras) = {teo:.1f} exacto: la demanda de hoy es la "
         "suma del apretón entero, sin descuento")


def _v_forward_guidance():
    x1 = _sendas(_P0)[2][0]
    x2 = _sendas(dict(_P0, K=8.0))[2][0]
    return abs(x2 / x1 - 2.0) < 1e-12, \
        ("duplicar la DURACIÓN anunciada duplica el efecto HOY (sin tocar la tasa "
         "presente): el forward guidance como teorema")


def _v_presente_responde_al_futuro():
    _, r_gap, x = _sendas(_P0)
    ok = abs(float(r_gap[0])) < 1e-12 and float(x[0]) < -1e-9
    return ok, (f"en t=0 la tasa AÚN no subió (r_0=r_n) pero x_0 = {float(x[0]):.1f}: "
                "la IS estática de m10 jamás podría — aquí el anuncio ES política")


def _v_final_limpio():
    _, _, x = _sendas(_P0)
    fin = int(_P0["t_ini"] + _P0["K"])
    return bool(np.all(np.abs(x[fin:]) < 1e-12)), \
        "terminado el apretón, x vuelve EXACTAMENTE a 0: sin tasas futuras no hay brecha"


def _v_apreton_entero():
    """La suma (24) no se corta: x_0 no depende de cuántos períodos se dibujen, ni con el apretón al final."""
    malos = []
    for ini in (0.0, 3.0, 8.0):
        for K in (1.0, 4.0, 8.0):
            for T in (8.0, 14.0, 30.0):
                r = _resultados(dict(_P0, t_ini=ini, K=K, T=T))
                if abs(r["x hoy (t=0)"] - r["teórico −σ·K·dr"]) > 1e-12 or abs(r["x al terminar el apretón"]) > 1e-12:
                    malos.append((ini, K, T, r["x hoy (t=0)"]))
    return not malos, ("en las 27 combinaciones de inicio, duración y períodos x_0 = −σ·K·dr y la brecha termina en 0: "
                       "lo dibujado no corta la suma" if not malos else f"se corta en {malos[:2]}")


MODELO = Modelo(
    id="m54", nivel=8,
    nombre="Curva IS dinámica (Euler)",
    xlabel="Período $t$", ylabel="Desviaciones (pp)",
    parametros=[
        Parametro("dr", _P0["dr"], 0.25, 3, 0.25, "Tamaño del apretón dr (pp)", grupo="anuncio", unidad="pp",
                  definicion="cuánto sube la tasa real sobre la natural mientras dura el apretón"),
        Parametro("K", _P0["K"], 1, 8, 1, "Duración anunciada K", grupo="anuncio",
                  definicion="el corazón del forward guidance", unidad="períodos"),
        Parametro("t_ini", _P0["t_ini"], 0, 8, 1, "Inicio anunciado del apretón", grupo="anuncio", unidad="período",
                  definicion="período en que empieza el apretón anunciado"),
        Parametro("sigma", _P0["sigma"], 0.5, 2, 0.1, "Sensibilidad intertemporal σ", grupo="estructura",
                  definicion="cuánto posterga consumo el hogar por punto de tasa real"),
        Parametro("T", _P0["T"], 8, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan; al menos hasta que termina el apretón (inicio + K)"),
        Parametro("r_n", _P0["r_n"], 0, 4, 0.25, "Tasa natural r_n", grupo="estructura", unidad="%",
                  definicion="tasa real compatible con brecha nula"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué la demanda de HOY cae cuando el banco central solo ANUNCIA tasas para el año que viene?",
        variables=[("x_t", "brecha del producto — hoy recoge todo el futuro"),
                   ("r_t − r_n", "la senda de tasas reales — lo único que importa, ENTERA"),
                   ("σ", "sustitución intertemporal — la palanca del hogar racional")],
        derivacion=["x_t = x_{t+1} - \\sigma(r_t - r_n)",
                    ("x_{t+1} = x_{t+2} - \\sigma(r_{t+1} - r_n) \\;\\Rightarrow\\; x_t = x_{t+2} - \\sigma[(r_t - "
                     "r_n) + (r_{t+1} - r_n)]"),
                    "\\lim_{T\\to\\infty} x_{t+T} = 0 \\;\\Rightarrow\\; x_t = -\\sigma \\sum_{j\\ge t}(r_j - r_n)"],
        contexto=("La IS del nivel 2 miraba la tasa de HOY; los hogares de la ecuación de Euler miran el "
                  "futuro entero. En la IS dinámica la brecha es la suma de todas las desviaciones de la tasa "
                  "real, presentes y anticipadas, y la política monetaria cambia de instrumento: no solo mueve"
                  " la tasa corta, mueve EXPECTATIVAS de tasas. Anunciar tasas bajas por más tiempo (forward "
                  "guidance) estimula hoy sin bajar nada hoy, también cuando la tasa corta ya no puede bajar "
                  "(m12)."),
        autores=("Galí (2008), en la biblioteca: la ecuación de Euler como IS dinámica del modelo nuevo "
                 "keynesiano y su solución hacia adelante."),
        supuestos=[
            "Hogares racionales con previsión perfecta de la senda anunciada: el anuncio se cree entero.",
            "Sin restricciones de liquidez: todos pueden mover consumo en el tiempo.",
            "Terminal x=0: la economía vuelve al potencial al final (ancla de largo plazo, m22).",
        ],
        ecuaciones=[
            Ecuacion("x_t = x_{t+1} - \\sigma\\,(r_t - r_n)", "la IS de Euler",
                     "hoy consumo menos que mañana solo si la tasa real me paga por esperar: la "
                     "demanda ya no es una curva — es una recursión.",
                     fuente=Fuente(483, "10 (cap. 3)", 63, "as the dynamic IS equation (or DIS, for short)",
                                   "y = −(1/σ)(i − Eπ − rn) + Ey"), numero="(22)",
                     notacion="1/σ → σ; previsión perfecta",
                     relacion="literal"),
            Ecuacion("x_0 = -\\sigma \\sum_{j=0}^{\\infty}(r_j - r_n)", "la demanda como suma de tasas futuras",
                     ("el nivel de HOY recoge la senda ENTERA, sin descuento: anunciar K períodos de apretón "
                      "equivale a K apretones hoy — el forward guidance es aritmética."),
                     fuente=Fuente(483, "10 (cap. 3)", 63, "output gap is proportional to the sum of current and anticipated deviations",
                                   "y = −(1/σ)Σ(r − rn)"), numero="(24)",
                     notacion="1/σ → σ; con previsión perfecta y en t = 0",
                     relacion="literal"),
        ],
        intuicion=("El hogar racional convierte cualquier anuncio en presente: si el crédito será caro más "
                   "adelante, adelanta el ahorro YA — y la demanda cae hoy con la tasa de hoy intacta "
                   "(verificado: x_0<0 con r_0=r_n). El gráfico muestra la anti-intuición completa: la brecha "
                   "es más profunda ANTES del apretón que durante su final, porque cada período que pasa "
                   "quedan menos tasas futuras por sumar."),
        equilibrio=("Con la senda anunciada y el ancla terminal, la trayectoria es "
                    "única (recursión hacia atrás, verificada contra la suma "
                    "cerrada). Sin ancla terminal habría múltiples equilibrios — la "
                    "sombra de la indeterminación que m56 controla con Taylor."),
        limitaciones=[
            ("El acertijo del forward guidance: con esta ecuación pura, una promesa lejana pesa igual que una "
             "inmediata (la suma no descuenta), un efecto irrealmente grande."),
            "Previsión perfecta del anuncio: la credibilidad (m41) decide cuánto de la senda se cree.",
            ("Sin restricciones de crédito: la potencia del canal depende de cuántos hogares pueden mover "
             "consumo en el tiempo."),
        ],
        evolucion=("Es la mitad 'demanda' del modelo canónico: m55 hace lo mismo "
                   "con la oferta (NKPC forward-looking) y m56 cierra el sistema "
                   "con la regla de Taylor — donde esta suma de tasas futuras se "
                   "vuelve endógena a la política."),
        fuentes=[Fuente(483, "10 (cap. 3)", 63, "as the dynamic IS equation (or DIS, for short)",
                        "la IS dinámica y su solución hacia adelante; aquí σ es la elasticidad (1/σ en la obra)")],
        graficos=[FuenteGrafica("deriva", Fuente(483, "10 (cap. 3)", 63, "output gap is proportional to the sum of current and anticipated deviations",
                                       "la brecha como suma de desviaciones"),
                                "(24)",
                                ejes="período en abscisas; brecha y desviación de la tasa en ordenadas",
                                como="La suma (24) para una senda de tasa anunciada.",
                                busqueda=[483, 378, 132, 1052])],
    ),
    escenarios=[
        Escenario("apreton_anunciado", "hoy se anuncia: +1pp real por 4 períodos desde t=5",
                  {"t_ini": 5.0, "K": 4.0},
                  "la brecha cae a −4 DESDE t=0, cinco períodos antes de que la tasa "
                  "se mueva: en este modelo la distancia del anuncio no resta efecto (el "
                  "acertijo del forward guidance).",
                  cadena=["anuncio creíble",
                          "los hogares suman la senda entera",
                          "ahorran desde HOY",
                          "x_0 = −σ·K·dr",
                          "la tasa presente ni se tocó"],
                  fuente=Fuente(483, "10 (cap. 3)", 63, "output gap is proportional to the sum of current and anticipated deviations",
                                "lo anticipado pesa igual que lo actual")),
        Escenario("forward_guidance", "misma tasa, DOBLE duración anunciada (K=8)",
                  {"K": 8.0},
                  ("el efecto de hoy se duplica exacto (de −4 a −8) sin mover la tasa presente: cuenta la "
                   "duración anunciada tanto como el tamaño."),
                  cadena=["anunciar el apretón por más tiempo",
                          "más términos en la suma",
                          "x_0 escala con K",
                          "política sin tocar la tasa de hoy"],
                  fuente=Fuente(483, "10 (cap. 3)", 63, "output gap is proportional to the sum of current and anticipated deviations",
                                "el doble de períodos, el doble de suma")),
        Escenario("hogares_sensibles", "σ = 2: intertemporalidad potente",
                  {"sigma": 2.0},
                  ("el mismo anuncio pega el doble (−8 en vez de −4): cuanto más dispuesto está el hogar a "
                   "mover consumo en el tiempo, más pesa la política de expectativas."),
                  cadena=["↑σ", "cada punto de tasa mueve más consumo",
                          "x_0 = −σKdr escala", "más potencia — y más fragilidad al anuncio"],
                  fuente=Fuente(483, "10 (cap. 3)", 63, "as the dynamic IS equation (or DIS, for short)",
                                "1/σ mayor, más respuesta")),
    ],
    verificaciones=[
        Verificacion("x_0 = −σ·Σ(tasas futuras) exacto", _v_suma_de_futuras),
        Verificacion("forward guidance: duplicar K duplica el efecto hoy", _v_forward_guidance),
        Verificacion("el presente responde al futuro (x_0<0 con r_0=r_n)", _v_presente_responde_al_futuro),
        Verificacion("sin tasas futuras, brecha exactamente cero", _v_final_limpio),
        Verificacion("la suma recoge el apretón entero con cualquier T", _v_apreton_entero),
    ],
    notas="La demanda suma el futuro: anunciar tasas ya es política monetaria.",
)
