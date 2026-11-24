"""simuladores/macro/modelos/nivel_08/m56_tres_ecuaciones.py — el modelo nuevo keynesiano de 3 ecuaciones (nivel 8, ANCLA MAYOR: aquí converge todo el currículo).

  IS (m54):     x_t = x_{t+1} − σ·(i_t − π_{t+1} − r_n)
  NKPC (m55):   π_t = β·π_{t+1} + κ·x_t + u_t         (u: shock de costos)
  Taylor (m38): i_t = r_n + φ_π·π_t + φ_x·x_t         (en desviaciones)

Con el shock AR(1)  u_t = ρ^t·u_0, el sistema racional se resuelve por
COEFICIENTES INDETERMINADOS: conjeturar π_t = a·u_t, x_t = b·u_t y despejar:
  b = σ(ρ − φ_π)·a / (1 − ρ + σφ_x)
  a = 1 / [ (1−βρ) + κσ(φ_π − ρ)/(1 − ρ + σφ_x) ]
Con φ_π > 1 (principio de Taylor, m38) la solución es única y b < 0 — ante un shock
de costos el banco central INDUCE recesión para domar la inflación. La
solución se verifica sustituyéndola en las 3 ecuaciones, período a período.

Procedencia: Galí (2008, caps. 3 y 5), en la biblioteca: ecuaciones (21), (22) y
(25) y el choque de costos AR(1); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _coeficientes(p):
    denom_b = 1 - p["rho"] + p["sigma"] * p["phi_x"]
    a = 1 / ((1 - p["beta"] * p["rho"])
             + p["kappa"] * p["sigma"] * (p["phi_pi"] - p["rho"]) / denom_b)
    b = p["sigma"] * (p["rho"] - p["phi_pi"]) * a / denom_b
    return a, b


def _irfs(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    u = p["u0"] * p["rho"] ** t
    a, b = _coeficientes(p)
    pi = a * u
    x = b * u
    i_dev = p["phi_pi"] * pi + p["phi_x"] * x        # desviación de la neutral
    return t, u, pi, x, i_dev


def _curvas(p):
    t, u, pi, x, i_dev = _irfs(p)
    return {"lineas": {"inflación $\\pi_t = a\\,u_t$": (t, pi, config.ROJO),
                       "brecha $x_t = b\\,u_t$": (t, x, config.AZUL2),
                       "tasa $i_t$ (desviación)": (t, i_dev, config.VERDE),
                       "shock de costos $u_t$": (t, u, config.GRIS)},
            "anotacion": (f"$a = {_coeficientes(p)[0]:.3f}$,  $b = {_coeficientes(p)[1]:.3f}$\n"
                          f"$\\phi_\\pi = {p['phi_pi']:.2f}$ "
                          f"({'cumple' if p['phi_pi'] > 1 else 'VIOLA'} el principio de Taylor)\n"
                          "solución racional exacta: conjeturar y verificar")}


def _resultados(p):
    a, b = _coeficientes(p)
    return {"π de impacto (a·u0)": a * p["u0"],
            "brecha de impacto (b·u0)": b * p["u0"],
            "tasa de impacto (desviación)": (p["phi_pi"] * a + p["phi_x"] * b) * p["u0"],
            "coeficiente a (π por unidad de u)": a,
            "coeficiente b (x por unidad de u)": b,
            "persistencia heredada ρ": p["rho"]}


def _ecuaciones_calibradas(p):
    a, b = _coeficientes(p)
    return [f"$x_t = x_{{t+1}} - {p['sigma']:.1f}(i_t - \\pi_{{t+1}} - r_n)$",
            f"$\\pi_t = {p['beta']:.2f}\\,\\pi_{{t+1}} + {p['kappa']:.2f}\\,x_t + u_t$",
            f"$i_t = r_n + {p['phi_pi']:.2f}\\,\\pi_t + {p['phi_x']:.2f}\\,x_t$",
            f"$\\Rightarrow\\; \\pi_t = {a:.3f}\\,u_t, \\quad x_t = {b:.3f}\\,u_t$"]


_P0 = {"beta": 0.97, "kappa": 0.2, "sigma": 1.0, "phi_pi": 1.5, "phi_x": 0.5,
       "rho": 0.7, "u0": 1.0, "T": 12.0}


def _v_solucion_exacta():
    t, u, pi, x, i_dev = _irfs(_P0, T=30)
    res_is = x[:-1] - (x[1:] - _P0["sigma"] * (i_dev[:-1] - pi[1:]))
    res_pc = pi[:-1] - (_P0["beta"] * pi[1:] + _P0["kappa"] * x[:-1] + u[:-1])
    ok = bool(np.max(np.abs(res_is)) < 1e-9) and bool(np.max(np.abs(res_pc)) < 1e-9)
    return ok, ("la conjetura (a·u, b·u) satisface la IS y la NKPC en TODOS los períodos "
                f"(residuo máx {max(np.max(np.abs(res_is)), np.max(np.abs(res_pc))):.1e}): "
                "un DSGE mínimo resuelto a mano")


def _v_principio_taylor():
    a, b = _coeficientes(_P0)
    return a > 0 and b < 0, (f"con φ_π=1.5>1: a={a:.2f} acotado y b={b:.2f}<0 — el banco "
                             "central INDUCE recesión para domar el shock de costos (lean against)")


def _v_decae_a_rho():
    t, u, pi, x, _ = _irfs(_P0)
    razones = pi[1:6] / pi[0:5]
    return bool(np.all(np.abs(razones - _P0["rho"]) < 1e-12)), \
        f"las IRFs heredan exactamente la persistencia del shock (razón = ρ = {_P0['rho']})"


def _v_halcon():
    a0, b0 = _coeficientes(_P0)
    a1, b1 = _coeficientes(dict(_P0, phi_pi=3.0))
    return a1 < a0 and abs(b1) > abs(b0), \
        (f"el halcón (φ_π=3) compra menos inflación (a: {a0:.2f}→{a1:.2f}) con más recesión "
         f"(b: {b0:.2f}→{b1:.2f}): la frontera de sacrificio hecha coeficientes")


def _v_complaciente_acomoda():
    a1, b1 = _coeficientes(dict(_P0, phi_pi=0.5))
    return b1 > 0 and a1 > _coeficientes(_P0)[0], \
        (f"violando el principio (φ_π=0.5<ρ): b={b1:.2f}>0 — el BC deja caer la tasa real y "
         f"CONVALIDA el shock con brecha positiva y más inflación (a={a1:.2f})")


MODELO = Modelo(
    id="m56", nivel=8,
    nombre="El modelo de 3 ecuaciones (IS + NKPC + Taylor)",
    xlabel="Período $t$", ylabel="Desviaciones (pp)",
    parametros=[
        Parametro("phi_pi", _P0["phi_pi"], 0.3, 3.5, 0.1, "Respuesta a inflación φ_π", grupo="regla",
                  definicion="el principio de Taylor exige >1 (m38)"),
        Parametro("phi_x", _P0["phi_x"], 0.0, 1.5, 0.05, "Respuesta a la brecha φ_x", grupo="regla",
                  unidad="pp por pp",
                  definicion="puntos de tasa nominal por cada punto de brecha"),
        Parametro("rho", _P0["rho"], 0.0, 0.95, 0.05, "Persistencia del shock ρ", grupo="shock",
                  definicion="fracción del shock que pasa al período siguiente"),
        Parametro("u0", _P0["u0"], 0.25, 3, 0.25, "Tamaño del shock de costos u0", grupo="shock", unidad="pp",
                  definicion="tamaño del shock de costos en el impacto"),
        Parametro("kappa", _P0["kappa"], 0.05, 0.6, 0.05, "Pendiente NKPC κ (m55)", grupo="estructura",
                  definicion="puntos de inflación por cada punto de brecha"),
        Parametro("sigma", _P0["sigma"], 0.5, 2, 0.1, "Sensibilidad de la IS σ (m54)", grupo="estructura",
                  definicion="cuánto baja la brecha por cada punto de tasa real"),
        Parametro("beta", _P0["beta"], 0.90, 0.99, 0.01, "Descuento β", grupo="estructura",
                  definicion="peso de la inflación esperada en la de hoy"),
        Parametro("T", _P0["T"], 8, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo responde una economía racional CON regla a un shock de costos — y qué compra exactamente la dureza del banco central?",
        variables=[("π_t, x_t", "inflación y brecha — endógenas racionales (a·u, b·u)"),
                   ("i_t", "la tasa — dictada por la regla, período a período"),
                   ("u_t", "el shock de costos AR(1) — el villano de m19/m24, ahora con solución exacta"),
                   ("a, b", "los coeficientes de la solución — TODA la política está en ellos")],
        derivacion=["conjetura: \\;\\pi_t = a\\,u_t, \\;\\; x_t = b\\,u_t, \\;\\; u_{t+1} = \\rho u_t",
                    "NKPC: \\;a = \\beta\\rho a + \\kappa b + 1",
                    "IS+Taylor: \\;b(1-\\rho+\\sigma\\phi_x) = \\sigma(\\rho-\\phi_\\pi)\\,a",
                    "\\Rightarrow\\; a = \\frac{1}{(1-\\beta\\rho) + \\frac{\\kappa\\sigma(\\phi_\\pi-\\rho)}{1-\\rho+\\sigma\\phi_x}}"],
        contexto=("Tres ecuaciones donde converge el currículo: la demanda racional de m54, la oferta de Calvo"
                  " de m55 y la regla de m38, con el fundamento institucional de m41 y las expectativas de "
                  "m42. Es el modelo nuevo keynesiano básico de Galí (2008), un equilibrio general dinámico "
                  "mínimo con los elementos clave de los modelos mayores que desarrollan los bancos centrales "
                  "(cap. 1, p. 2). Aquí se RESUELVE analíticamente (conjeturar y verificar), sin cajas negras "
                  "— cada coeficiente se puede auditar."),
        autores="Galí (2008), en la biblioteca; Clarida, Galí y Gertler (1999) y Woodford (2003) — menciones.",
        supuestos=[
            "Expectativas RACIONALES con el shock AR(1) como única incertidumbre: E[u_{t+1}] = ρu_t.",
            ("El principio de Taylor (φ_π>1) garantiza solución única y estable; en general basta κ(φ_π−1) + "
             "(1−β)φ_x > 0 (Galí, cap. 3, p. 12). Si no se cumple, la solución que aquí se muestra ya no es la"
             " única."),
            "Sin ZLB, sin economía abierta, sin capital: el esqueleto puro (los niveles 9-11 visten el resto).",
        ],
        ecuaciones=[
            Ecuacion("x_t = E_t\\{x_{t+1}\\} - \\sigma(i_t - E_t\\{\\pi_{t+1}\\} - r_n)",
                     "IS dinámica (m54)",
                     "la brecha de hoy es la de mañana menos lo que frena la tasa real; todo el futuro "
                     "entra en el presente.",
                     fuente=Fuente(483, "10 (cap. 3)", 63, "as the dynamic IS equation (or DIS, for short)",
                                   "ecuación IS dinámica"), numero="(22)",
                     relacion="literal",
                     notacion="1/σ → σ; ỹ → x"),
            Ecuacion("\\pi_t = \\beta\\,E_t\\{\\pi_{t+1}\\} + \\kappa\\,x_t + u_t",
                     "NKPC (m55) con choque de costos",
                     "la inflación mira al futuro; el choque u la empuja sin que haya brecha: de ahí el "
                     "dilema.",
                     fuente=Fuente(483, "3 (cap. 5)", 125, "Following much of the literature, we refer to disturbance",
                                   "u es un choque de costos"), numero="(2)",
                     relacion="literal"),
            Ecuacion("u_t = \\rho\\,u_{t-1} + \\varepsilon_t",
                     "el choque de costos",
                     "un AR(1): la persistencia que heredan todas las respuestas.",
                     fuente=Fuente(483, "3 (cap. 5)", 125, "follows the exogenous AR(1) process",
                                   "u es un AR(1)"), numero="(3)",
                     relacion="literal",
                     notacion="ρu → ρ"),
            Ecuacion("i_t = r_n + \\phi_\\pi\\pi_t + \\phi_x x_t",
                     "regla de Taylor (m38)",
                     "el banco central sube la tasa con la inflación y con la brecha; φπ > 1 es el "
                     "principio de Taylor.",
                     fuente=Fuente(483, "11 (cap. 3)", 64, "with zero mean",
                                   "v, el componente exógeno, es cero aquí"), numero="(25)",
                     relacion="literal",
                     notacion="ρ → rn; φy → φx; v = 0"),
        ],
        intuicion=("Ante un shock de costos, el sistema negocia un triángulo: cuánta inflación tolerar (a), "
                   "cuánta recesión inducir (b) y cuánta tasa mover (φ·). La regla ELIGE el punto: el halcón "
                   "compra menos a con más |b|; el complaciente (φ_π<ρ) termina con MÁS inflación Y brecha "
                   "positiva, porque deja caer la tasa real. La lección profunda: en un mundo racional, la "
                   "'personalidad' del banco central (φ_π, φ_x) no mueve una tasa — mueve TODOS los "
                   "coeficientes de la economía (la crítica de Lucas, m42, hecha aritmética)."),
        equilibrio=("Solución única con φ_π>1: (π, x, i) = (a, b, φπa+φxb)·u_t, "
                    "verificada ecuación por ecuación y período a período con "
                    "residuo < 1e-9. Las IRFs heredan exactamente la persistencia ρ "
                    "del shock — este esqueleto aún no propaga (m61 explica por qué "
                    "eso importa)."),
        limitaciones=[
            ("Sin inercia: como la NKPC pura (m55), el modelo olvida el shock a velocidad ρ exacta y no genera"
             " persistencia propia."),
            "El ZLB rompe la linealidad: con shocks grandes la regla pide tasas imposibles (m12) y la solución cambia de régimen.",
            ("Solo hay shock de costos: es el que fuerza el dilema. Un shock de demanda mueve π y x en el "
             "mismo sentido, y la regla frena las dos a la vez."),
        ],
        evolucion=("Aquí culmina la síntesis del currículo troncal (m01→m56): keynesianos y clásicos conviven "
                   "como corto y largo plazo del MISMO sistema racional. Lo que sigue son los contrapesos: el "
                   "RBC (m57-m61) disputa que las fluctuaciones necesiten rigideces, el nivel 9 añade la "
                   "restricción fiscal y el 12 mira con datos peruanos la regla y la tasa (m100-m101)."),
        fuentes=[Fuente(483, "5 (cap. 5)", 127, "resulting from a cost-push shock the central bank must respond by driving output below",
                        "un shock de costos obliga a abrir una brecha negativa"),
                 Fuente(483, "10 (cap. 3)", 63, "one of the key building blocks of the basic new Keynesian model",
                        "las ecuaciones del modelo básico")],
        graficos=[FuenteGrafica("deriva", Fuente(483, "11 (cap. 3)", 64, "with zero mean",
                                       "el sistema (21), (22) y (25)"),
                                "(25)",
                                ejes="período en abscisas; inflación, brecha y tasa en ordenadas",
                                como="La solución por coeficientes indeterminados de (21), (22) y (25) con un "
                                     "choque de costos AR(1); la figura 5.2 de la obra es con política óptima.",
                                busqueda=[483, 378, 132])],
    ),
    escenarios=[
        Escenario("shock_de_costos", "u0 = 2% (el doble) con ρ = 0.7 y la regla estándar",
                  {"u0": 2.0},
                  ("π sube 3.84%, la brecha cae 3.84% y la tasa nominal sube 3.84 pp, más que la inflación "
                   "esperada (ρ·π = 2.69): la tasa real sube 1.15 pp y abre la brecha."),
                  cadena=["u > 0 (costos)",
                          "π sube por la NKPC",
                          "la regla sube i más que la π esperada",
                          "la tasa real sube (m38)",
                          "la IS abre brecha negativa",
                          "la brecha contiene a π vía κ",
                          "todo decae a ρ"],
                  fuente=Fuente(483, "5 (cap. 5)", 127, "resulting from a cost-push shock the central bank must respond by driving output below",
                                "inflación y brecha negativa")),
        Escenario("banco_halcon", "φ_π = 3: dureza máxima",
                  {"phi_pi": 3.0},
                  "la inflación de impacto cae a 1.12% pero la recesión se agranda a "
                  "−3.21%: la frontera de sacrificio no se elimina — se elige un punto.",
                  cadena=["φ_π alto", "cada punto de π trae mucha tasa",
                          "la brecha negativa se profundiza", "κ·x contiene más a π",
                          "menos inflación, más recesión: elección, no magia"],
                  fuente=Fuente(1052, "622", 623, "la curva de demanda agregada dinámica es casi plana, por lo que la perturbación",
                                "más respuesta a π: menos inflación y más caída")),
        Escenario("banco_complaciente", "φ_π = 0.5: se viola el principio de Taylor",
                  {"phi_pi": 0.5},
                  ("b se vuelve POSITIVO (0.92): la tasa real cae con el shock, la demanda se estimula y la "
                   "inflación casi se duplica (3.69 frente a 1.92). Con φ_π = 0.5 esta solución ya no es la "
                   "única."),
                  cadena=["φ_π < ρ",
                          "la tasa nominal sube menos que la π esperada",
                          "la REAL baja",
                          "la IS estimula (b>0)",
                          "la brecha positiva alimenta a π",
                          "convalidación (m14, m24)"],
                  fuente=Fuente(1052, "630", 631, "el Fed del periodo anterior a Volcker no respondió con la suficiente energía a la",
                                "sin el principio de Taylor la tasa real cae")),
        Escenario("shock_persistente", "ρ = 0.9: costos que no se van",
                  {"rho": 0.9},
                  ("a salta de 1.92 a 3.06: cuanto más dura el shock, más pesan sus costos futuros en la "
                   "inflación de hoy."),
                  cadena=["↑ρ", "el mercado descuenta un shock largo (m55)",
                          "π de impacto mucho mayor", "la regla aprieta más tiempo",
                          "la brecha acumulada crece con ρ"],
                  fuente=Fuente(483, "6 (cap. 5)", 128, "whose size is increasing in the persistence of the shock",
                                "más persistencia, más efecto")),
    ],
    verificaciones=[
        Verificacion("la solución satisface las 3 ecuaciones en todo t", _v_solucion_exacta),
        Verificacion("principio de Taylor: a>0 acotado y b<0", _v_principio_taylor),
        Verificacion("las IRFs decaen exactamente a ρ", _v_decae_a_rho),
        Verificacion("halcón: menos π, más recesión (frontera)", _v_halcon),
        Verificacion("violar el principio ⇒ b>0 (convalidación)", _v_complaciente_acomoda),
    ],
    notas=("Aquí converge el currículo: m54+m55+m38 con m41/m42 debajo — un DSGE mínimo resuelto y auditado a "
           "mano."),
)
