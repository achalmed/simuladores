"""simuladores/macro/modelos/nivel_10/m79_recesion_financiera.py — recesión por choque financiero (nivel 10).

Los ciclos de crédito de Kiyotaki y Moore (1997), por las láminas de la biblioteca (Calibre 4388, láminas 14-16):
  (1 + 1/η)·K̂ = Δ + R/(R−1)·q̂                                 el patrimonio: choque y ganancia de capital
  q̂ = (1/η)·((R−1)/R)·[1 − (1/R)·η/(1+η)]^(−1)·K̂              el precio del activo
  solución: q̂ = Δ/η,   K̂ = 1/(1 + 1/η)·(1 + R/(R−1)·1/η)·Δ
R/(R−1) = λ es el apalancamiento. Iterando entre las dos ecuaciones, cada ronda es κ = λ/(λ + η) veces la anterior y la
suma geométrica es la solución publicada: una caída del precio reduce el patrimonio, que reduce la demanda, que baja el
precio. Se miran pérdidas (Δ < 0).

Procedencia: Kiyotaki y Moore, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _eta(p):
    return 1 / p["impacto"]


def _kappa(p):
    return p["lam"] / (p["lam"] + _eta(p))             # una vuelta precio → patrimonio → precio


def _total(p):
    eta = _eta(p)
    return p["shock"] / (1 + 1 / eta) * (1 + p["lam"] / eta)   # K̂ de la lámina 16


def _rondas(p, N=None):
    """Itera las dos ecuaciones: la pérdida directa y la que añade cada caída del precio."""
    N = int(round(N if N is not None else p["rondas"]))
    eta, R = _eta(p), p["lam"] / (p["lam"] - 1)
    perdida = np.empty(N + 1)
    perdida[0] = p["shock"] / (1 + 1 / eta)            # sin cambio en el precio
    for n in range(N):
        q = (1 / eta) * (R - 1) / R / (1 - (1 / R) * eta / (1 + eta)) * perdida[n]
        perdida[n + 1] = R / (R - 1) * q / (1 + 1 / eta)
    return np.arange(N + 1), perdida, np.cumsum(perdida)


def _curvas(p):
    n, ronda, acum = _rondas(p)
    total = _total(p)
    return {"lineas": {"pérdida acumulada": (n, acum, config.AZUL2),
                       "pérdida de la ronda $n$": (n, ronda, config.ROJO),
                       "solución $\\hat K$": (n, np.full_like(n, total, dtype=float), config.GRIS)},
            "anotacion": (f"cada ronda es $\\kappa = \\lambda/(\\lambda+\\eta) = {_kappa(p):.2f}$ de la anterior\n"
                          f"pérdida total {total:.1f}, {total / ronda[0]:.1f} veces la directa\n"
                          f"el precio cae $\\Delta/\\eta = {p['shock'] / _eta(p):.0f}\\%$")}


def _resultados(p):
    n, ronda, acum = _rondas(p, N=2000)
    total = _total(p)
    return {"amplificación por ronda κ = λ/(λ+η)": _kappa(p),
            "multiplicador de crisis 1/(1−κ)": 1 / (1 - _kappa(p)),
            "pérdida total K̂ (%)": total,
            "pérdida directa (sin precio, %)": float(ronda[0]),
            "caída del precio q̂ = Δ/η (%)": p["shock"] / _eta(p),
            "pérdida total por punto de choque": total / p["shock"]}


def _ecuaciones_calibradas(p):
    eta = _eta(p)
    return [f"$\\hat q = {p['shock']:.0f}/{eta:.2f} = {p['shock'] / eta:.1f}$",
            f"$\\hat K = \\frac{{1}}{{1+1/{eta:.2f}}}\\left(1 + \\frac{{{p['lam']:.1f}}}{{{eta:.2f}}}\\right) "
            f"{p['shock']:.0f} = {_total(p):.1f}$",
            f"$\\kappa = {p['lam']:.1f}/({p['lam']:.1f}+{eta:.2f}) = {_kappa(p):.2f}$"]


_P0 = {"lam": 5.0, "impacto": 2.0, "shock": 10.0, "rondas": 12.0}


def _v_suma_geometrica():
    n, ronda, acum = _rondas(_P0, N=3000)
    return abs(float(acum[-1]) - _total(_P0)) < 1e-9, \
        (f"la suma de las rondas converge a la solución publicada, {_total(_P0):.2f}: la espiral es una "
         "serie geométrica (como el multiplicador de m04, pero destructiva)")


def _v_dos_ecuaciones():
    # (K̂, q̂) de la lámina 16 cumple las ecuaciones de las láminas 14 y 15
    eta, R = _eta(_P0), _P0["lam"] / (_P0["lam"] - 1)
    K, q = _total(_P0), _P0["shock"] / eta
    r1 = (1 + 1 / eta) * K - (_P0["shock"] + R / (R - 1) * q)
    r2 = q - (1 / eta) * (R - 1) / R / (1 - (1 / R) * eta / (1 + eta)) * K
    return abs(r1) < 1e-9 and abs(r2) < 1e-9, f"la solución cumple las dos ecuaciones (residuos {r1:.1e} y {r2:.1e})"


def _v_razon():
    n, ronda, _ = _rondas(_P0)
    return bool(np.allclose(ronda[1:] / ronda[:-1], _kappa(_P0))), \
        f"cada ronda es κ = {_kappa(_P0):.3f} de la anterior, siempre menor que uno: la espiral es finita"


def _v_desapalancar_apaga():
    t2, t12 = _total(dict(_P0, lam=2.0)), _total(dict(_P0, lam=12.0))
    return t2 < _total(_P0) < t12, \
        (f"menos apalancamiento, menos pérdida: {t2:.1f} con λ = 2, {_total(_P0):.1f} con λ = 5 y {t12:.1f} con "
         "λ = 12 (el apalancamiento de m71)")


def _v_dentro_de_lo_lineal():
    """La solución es lineal (lámina 14, «Aproximando»): en todo el rango de los deslizadores no se pierde más que el activo."""
    ext = {p.nombre: (p.minimo, p.maximo) for p in MODELO.parametros}
    total = {(l, i, s): _total(dict(_P0, lam=l, impacto=i, shock=s))
             for l in ext["lam"] for i in ext["impacto"] for s in ext["shock"]}
    caida = ext["shock"][1] * ext["impacto"][1]
    return max(total.values()) < 100 and caida < 100, \
        (f"la mayor pérdida de los extremos es {max(total.values()):.0f}% y la mayor caída del precio, {caida:.0f}%: "
         "nunca se pierde más que todo el activo")


MODELO = Modelo(
    id="m79", nivel=10,
    nombre="Recesión por shock financiero (acelerador)",
    xlabel="Ronda $n$", ylabel="Pérdida de capital",
    parametros=[
        Parametro("lam", _P0["lam"], 1.5, 12, 0.5, "Apalancamiento λ = R/(R−1)", grupo="fragilidad",
                  definicion="cuánto mueve el patrimonio cada punto del precio del activo"),
        Parametro("impacto", _P0["impacto"], 0.5, 3, 0.5, "Sensibilidad del precio 1/η", grupo="mercado",
                  definicion="puntos que cae el precio por punto de choque (η: elasticidad del costo de uso)"),
        Parametro("shock", _P0["shock"], 2, 10, 1, "Shock inicial Δ", grupo="detonante", unidad="%",
                  definicion="pérdida transitoria de productividad"),
        Parametro("rondas", _P0["rondas"], 5, 30, 1, "Rondas mostradas", grupo="experimento", unidad="rondas",
                  definicion="cuántas rondas se muestran"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué un choque pequeño al patrimonio de los deudores puede causar una pérdida muchas veces mayor?",
        variables=[("κ = λ/(λ+η)", "la amplificación por ronda: siempre menor que uno"),
                   ("1/(1−κ) = 1 + λ/η", "el multiplicador: la pérdida total entre la directa"),
                   ("K̂, q̂", "la caída del activo en manos de los deudores y la de su precio")],
        derivacion=[
            "(1+\\frac{1}{\\eta})\\,\\hat K = \\Delta + \\frac{R}{R-1}\\,\\hat q",
            "\\hat q = "
            "\\frac{1}{\\eta}\\,\\frac{R-1}{R}\\,\\Big[1-\\frac{1}{R}\\frac{\\eta}{1+\\eta}\\Big]^{-1}\\hat K",
            "\\hat q = \\frac{\\Delta}{\\eta}, \\qquad "
            "\\hat K = \\frac{1}{1+1/\\eta}\\Big(1+\\frac{R}{R-1}\\frac{1}{\\eta}\\Big)\\Delta",
            "\\kappa = \\frac{\\lambda}{\\lambda+\\eta}, \\quad \\frac{1}{1-\\kappa} = 1 + \\frac{\\lambda}{\\eta}"
            " \\;\\Rightarrow\\; \\hat K = \\frac{\\Delta}{1+1/\\eta}\\,\\frac{1}{1-\\kappa}",
        ],
        contexto=("m71 dejó el lazo abierto: el desapalancamiento vende, vender "
                  "baja precios, precios bajos destruyen más capital. Este modelo "
                  "lo cierra y mide su fuerza, con los ciclos de crédito de Kiyotaki "
                  "y Moore (1997): un choque modesto al patrimonio se amplifica en "
                  "una serie geométrica de ventas y caídas de precio. La razón es "
                  "κ = λ/(λ+η), siempre menor que uno: la espiral converge a una "
                  "pérdida finita, 1 + λ/η veces la directa (11 veces en la base). "
                  "No hay una frontera de colapso: lo que crece con el "
                  "apalancamiento es el tamaño de la pérdida."),
        autores=("Kiyotaki y Moore (1997), por las láminas de la biblioteca (4388); Romer, el costo del crédito "
                 "cuando falta capital propio."),
        supuestos=[
            "Deudores apalancados cuyo crédito está limitado por el valor del activo que ofrecen "
            "en garantía (Kiyotaki y Moore).",
            "El choque es transitorio y por sorpresa; la deuda no está indexada al precio del "
            "activo.",
            "Aproximación lineal alrededor del estado estacionario: la espiral siempre converge (κ "
            "< 1).",
        ],
        ecuaciones=[
            Ecuacion("(1 + 1/\\eta)\\,\\hat K_t = \\Delta + \\frac{R}{R-1}\\,\\hat q_t",
                     "el patrimonio apalancado",
                     "el deudor pierde el choque y, además, R/(R−1) veces la caída del precio de su "
                     "activo: la deuda no está indexada.",
                     fuente=Fuente(4388, "14", 14, "Dinámica (cont.)",
                                   "la ganancia de capital se amplifica por R/(R − 1)"), numero="s. n.",
                     relacion="literal",
                     notacion="R/(R − 1) → λ"),
            Ecuacion("\\hat q_t = \\frac{1}{\\eta}\\,\\frac{R-1}{R}\\left[1 - \\frac{1}{R}\\frac{\\eta}{1+\\eta}\\right]^{-1}\\hat K_t",
                     "el precio del activo",
                     "el precio descuenta los usos futuros: si los productivos compran menos hoy y mañana, "
                     "el activo vale menos hoy.",
                     fuente=Fuente(4388, "15", 15, "Efecto en el precio de tierras",
                                   "el precio descuenta los usos futuros"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\hat K_t = \\frac{1}{1+1/\\eta}\\left(1 + \\frac{R}{R-1}\\frac{1}{\\eta}\\right)\\Delta",
                     "la pérdida total",
                     "la suma de todas las rondas; sin el precio sería solo Δ/(1 + 1/η).",
                     fuente=Fuente(4388, "16", 16, "El efecto sobre la demanda de tierra",
                                   "la solución: q̂ = Δ/η y K̂"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\kappa = \\frac{\\lambda}{\\lambda+\\eta}",
                     "la razón de la espiral",
                     "cuánto de cada ronda alimenta la siguiente: más apalancamiento o un precio más "
                     "sensible, más espiral; nunca llega a uno.",
                     fuente=Fuente(4388, "15", 15, "Efecto en el precio de tierras",
                                   "el precio en función de K̂"), numero="s. n.",
                     relacion="algebra",
                     pasos="una vuelta entre las dos ecuaciones: [1/(1 + 1/η)]·λ·(1/η)(1/λ)/[1 − (1/R)η/(1 + η)] "
                           "= 1/(1 + η − η/R) = 1/(1 + η/λ), con R/(R − 1) = λ"),
        ],
        intuicion=(("El acelerador financiero es el multiplicador de m04 con el alma invertida: allí el "
        "gasto de uno era el ingreso de otro (virtuoso), aquí la caída del precio que provoca "
        "uno es la pérdida de otro (vicioso). Con mucho apalancamiento, casi toda la pérdida "
        "viene del precio y no del choque: por eso lo que pesa es λ (m71) y la respuesta del "
        "precio, 1/η.")),
        equilibrio=(("El par (K̂, q̂) que cumple a la vez la ecuación del patrimonio y la del precio; las "
        "rondas convergen a él porque κ < 1 (comprobado).")),
        limitaciones=[
            "Lineal alrededor del estado estacionario: con choques grandes es solo una aproximación.",
            "λ y η constantes. La solución es una aproximación (lámina 14): los rangos se fijan para que la pérdida no pase del 100 %, donde ya no tendría sentido.",
            "La tierra y los granjeros de la obra son aquí «el activo» y «los deudores»; el "
            "puente al empleo queda fuera.",
        ],
        evolucion=("Cierra el mecanismo que m71 abrió: la espiral entre precio y "
                   "patrimonio. m80 pone la quiebra en una red: la caída de un "
                   "banco contagia a los demás."),
        fuentes=[Fuente(378, "444", 466, "these agency costs are decreasing in the amount of financing that the entrepreneur can provide",
                        "por qué perder capital propio encarece el crédito: el acelerador financiero"),
                 Fuente(4388, "2", 2, "Interacción entre restricciones crediticias y precios de activos",
                        "la espiral entre restricciones de crédito y precios (Kiyotaki y Moore, en láminas)")],
        graficos=[FuenteGrafica("deriva", Fuente(4388, "16", 16, "El efecto sobre la demanda de tierra",
                                       "la solución de las dos ecuaciones"),
                                "s. n. · solución",
                                ejes="ronda en abscisas; pérdida en ordenadas",
                                como="La pérdida por ronda y acumulada al iterar las ecuaciones de las láminas 14 y 15 "
                                     "hasta la solución de la 16.",
                                busqueda=[9910, 378, 4388, 1722])],
        referencias=[],
    ),
    escenarios=[
        Escenario("recesion_amplificada", "λ=5 con un precio más sensible: 1/η = 3",
                  {"lam": 5.0, "impacto": 3.0},
                  "cada ronda es 0.94 de la anterior: la pérdida directa de 2.5 se vuelve 40, y el precio "
                  "cae 30 % — 16 veces la directa, pero finita.",
                  cadena=["choque al patrimonio", "se compra menos activo", "el precio cae más (1/η alta)", "el patrimonio apalancado cae otra vez", "la suma de rondas es 16 veces la primera"],
                  fuente=Fuente(9910, "119", 143, "gando al banco a realizar más ventas forzosas y agudizando el problema",
                                "cada venta baja el precio y el capital")),
        Escenario("colapso_sin_fondo", "apalancamiento extremo: λ=12 (R = 1.09)",
                  {"lam": 12.0, "impacto": 2.0},
                  "la pérdida total es 8.3 veces el choque y 25 veces la directa: casi toda viene del "
                  "precio. La suma sigue siendo finita (κ = 0.96 < 1).",
                  cadena=["λ altísimo", "cada punto del precio mueve 12 puntos de patrimonio", "κ cerca de 1: las rondas casi no se apagan", "pérdida muchas veces mayor que el choque", "pérdida finita pero enorme"],
                  fuente=Fuente(9910, "119", 143, "podría perfectamente terminar",
                                "la espiral que acaba en quiebra")),
        Escenario("sistema_resiliente", "poco apalancamiento: λ=2",
                  {"lam": 2.0},
                  "la pérdida total es 1.7 veces el choque en vez de 3.7: un sistema con más capital "
                  "absorbe el golpe con menos espiral.",
                  cadena=["λ bajo (mucho capital, m71)", "κ menor (0.80)",
                          "la espiral se apaga antes", "choque menos amplificado",
                          "la resiliencia se compra con capital"],
                  fuente=Fuente(9910, "118", 142, "siendo inferior al de sus pasivos, lo que, a su vez, implica un mayor riesgo",
                                "con menos λ, menos riesgo")),
    ],
    verificaciones=[
        Verificacion("la suma de rondas es la solución publicada", _v_suma_geometrica),
        Verificacion("(K̂, q̂) cumple las dos ecuaciones", _v_dos_ecuaciones),
        Verificacion("cada ronda es κ < 1 de la anterior", _v_razon),
        Verificacion("menos apalancamiento, menos amplificación", _v_desapalancar_apaga),
        Verificacion("en todo el rango la pérdida no pasa del 100 %", _v_dentro_de_lo_lineal),
    ],
    notas="El multiplicador de m04 con el alma invertida: la venta de uno es la pérdida de otro. κ < 1 siempre: la espiral es finita.",
)
