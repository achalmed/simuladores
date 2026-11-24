"""simuladores/mate/modelos/nivel_09/x14_van_tir.py — valor actual neto y tasa interna de retorno (sección IX).

¿Conviene abrir una mina que al cerrar obliga a pagar la remediación? Se invierte I hoy, se cobra F al año durante n años y en
el año n+1 se paga un costo de cierre L (si es negativo, es un valor de rescate):
  VAN(r) = −I + Σ_{t=1..n} F/(1+r)^t − L/(1+r)^(n+1)            TIR: VAN(r) = 0
Con un solo cambio de signo en los flujos la TIR es única; con dos (L > 0) puede haber dos o ninguna, y la regla «aceptar si
la TIR supera al costo de capital» deja de servir. El VAN siempre sirve.
Reúne: valor presente, VAN, TIR única, TIR múltiple, TIR inexistente.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_SIN_TIR = -100.0                          # valor que se informa cuando no hay ninguna TIR


def _flujos(p):
    return np.array([-p["I"]] + [p["F"]] * int(round(p["n"])) + [-p["L"]])


def _van(flujos, r):
    """VAN a la tasa r (fracción); r puede ser un vector."""
    r = np.asarray(r, float)
    t = np.arange(len(flujos))
    return np.sum(flujos / (1 + r)[..., None] ** t, axis=-1)


def _tires(flujos):
    """Todas las TIR reales mayores que −95 %: raíces positivas del polinomio en s = 1/(1+r), ordenadas (fracción)."""
    coef = np.trim_zeros(flujos[::-1], "f")
    s = np.roots(coef)
    s = np.real(s[(np.abs(np.imag(s)) < 1e-7) & (np.real(s) > 1e-9)])
    r = np.sort(1 / s - 1)
    return r[r > -0.95]


def _cambios(flujos):
    sg = np.sign(flujos[np.abs(flujos) > 1e-12])
    return int(np.sum(sg[1:] != sg[:-1]))


def _resultados(p):
    fl, r = _flujos(p), p["r"] / 100
    t = _tires(fl)
    van = float(_van(fl, r))
    menor, mayor = (100 * t[0], 100 * t[-1]) if len(t) else (_SIN_TIR, _SIN_TIR)
    regla = bool(len(t)) and mayor > p["r"]
    return {"VAN": van, "número de TIR": float(len(t)), "TIR menor (−100: no hay)": menor, "TIR mayor (−100: no hay)": mayor,
            "cambios de signo de los flujos": float(_cambios(fl)), "suma de flujos sin descontar": float(fl.sum()),
            "valor presente de lo que se cobra": van + p["I"] + p["L"] / (1 + r) ** (len(fl) - 1),
            "¿VAN y «TIR > costo de capital» coinciden? (1 sí)": float((van > 0) == regla)}


def _curvas(p):
    fl = _flujos(p)
    t = [x for x in _tires(fl) if x < 0.75]
    lo = min([-0.05] + [x - 0.02 for x in t])
    hi = max([0.35, p["r"] / 100 + 0.1] + [min(x + 0.08, 0.75) for x in t])
    z = np.linspace(lo, hi, 300)
    r = p["r"] / 100
    v = _van(fl, r)
    return {"lineas": {"VAN según la tasa": (100 * z, _van(fl, z), config.AZUL2),
                       "VAN = 0": (100 * z, 0 * z, config.GRIS)},
            "equilibrio": (p["r"], float(v)), "puntos": [(100 * x, 0.0, f"TIR {100 * x:.1f} %") for x in t[:2]],
            "anotacion": (f"VAN al {p['r']:.1f} %: {float(v):.1f}\n"
                          f"cambios de signo: {_cambios(fl)};  TIR: {len(_tires(fl))}\n"
                          + ("aceptar (VAN > 0)" if v > 0 else "rechazar (VAN < 0)"))}


def _ecuaciones_calibradas(p):
    n = int(round(p["n"]))
    cierre = f"{-p['L']:+.0f}\\,(1+r)^{{-{n + 1}}}" if p["L"] else ""
    return [f"$VAN(r) = -{p['I']:.0f} + \\sum_{{t=1}}^{{{n}}} \\frac{{{p['F']:.0f}}}{{(1+r)^t}} {cierre}$",
            f"$VAN({p['r'] / 100:.3f}) = {float(_van(_flujos(p), p['r'] / 100)):.2f}$",
            "TIR: " + (", ".join(f"{100 * x:.2f} %" for x in _tires(_flujos(p))) or "ninguna")]


_P0 = {"I": 600.0, "F": 120.0, "n": 9.0, "L": 0.0, "r": 10.0}


def _v_sydsaeter():
    """Ejemplo 11.7.1 de Sydsæter et al.: −50 000, 30 000, 40 000 tiene TIR de 24,3 %."""
    t = _tires(np.array([-50000.0, 30000.0, 40000.0]))
    return len(t) == 1 and round(100 * t[0], 1) == 24.3, f"TIR = {100 * t[0]:.2f} % (única)"


def _v_brealey():
    """Brealey et al., figura 6.3: −4000, 2000, 4000 tiene TIR de 28 % y VAN de −889 al 50 %."""
    f = np.array([-4000.0, 2000.0, 4000.0])
    t, v = _tires(f), float(_van(f, 0.5))
    return round(100 * t[0]) == 28 and round(v) == -889, f"TIR = {100 * t[0]:.2f} %; VAN(50 %) = {v:.1f}"


def _v_helmsley():
    """Brealey et al., figura 6.4: la mina de Helmsley (−600; 120 nueve años; −150) tiene TIR de −44,0 % y 11,6 %."""
    r = _resultados(dict(_P0, L=150.0))
    return round(r["TIR menor (−100: no hay)"], 1) == -44.0 and round(r["TIR mayor (−100: no hay)"], 1) == 11.6 \
        and r["número de TIR"] == 2, f"TIR = {r['TIR menor (−100: no hay)']:.2f} % y {r['TIR mayor (−100: no hay)']:.2f} %"


def _v_raices():
    """En 500 proyectos al azar el VAN se anula en cada TIR, y no hay más TIR que cambios de signo (Descartes)."""
    rng, peor, de_mas = np.random.default_rng(15), 0.0, 0
    for _ in range(500):
        p = {"I": rng.uniform(200, 1000), "F": rng.uniform(60, 200), "n": float(rng.integers(3, 21)), "L": rng.uniform(-300, 1000)}
        f = _flujos(p)
        t = _tires(f)
        de_mas += len(t) > _cambios(f)
        for x in t:
            escala = float(np.sum(np.abs(f) / (1 + x) ** np.arange(len(f))))
            peor = max(peor, abs(float(_van(f, x))) / escala)
    return peor < 1e-6 and de_mas == 0, f"VAN relativo en las TIR ≤ {peor:.0e}; {de_mas} proyectos con TIR de más"


def _v_unica():
    """Con un solo cambio de signo la TIR es única y aceptar por TIR equivale a aceptar por VAN."""
    rng, malos = np.random.default_rng(16), 0
    for _ in range(500):
        p = {"I": rng.uniform(200, 1000), "F": rng.uniform(60, 200), "n": float(rng.integers(3, 21)), "L": -rng.uniform(0, 300),
             "r": rng.uniform(0, 40)}
        r = _resultados(p)
        malos += r["número de TIR"] != 1 or r["¿VAN y «TIR > costo de capital» coinciden? (1 sí)"] != 1
    return malos == 0, f"{malos} excepciones en 500 proyectos convencionales"


def _v_figura():
    """Figura 6.4: la línea del escenario «mina» es −600 + Σ120/(1+r)^t − 150/(1+r)^10 y los puntos están sobre ella."""
    d = _curvas(dict(_P0, L=150.0))
    z, v, _c = d["lineas"]["VAN según la tasa"]
    ref = np.array([-600 + sum(120 / (1 + r) ** t for t in range(1, 10)) - 150 / (1 + r) ** 10 for r in z / 100])
    e = float(np.max(np.abs(v - ref) / (1 + np.abs(ref))))
    return e < 1e-10 and len(d["puntos"]) == 2, f"desvío relativo máximo {e:.0e}; dos puntos sobre el cero"


MODELO = Modelo(
    id="x14", nivel=9, nombre="VAN y TIR: una tasa, dos tasas o ninguna",
    xlabel="Tasa de descuento (%)", ylabel="Valor actual neto (millones de S/)",
    parametros=[
        Parametro("I", _P0["I"], 200, 1000, 20, "Inversión inicial I", grupo="proyecto", unidad="millones de S/",
                  definicion="lo que se paga hoy"),
        Parametro("F", _P0["F"], 60, 200, 5, "Flujo anual F", grupo="proyecto", unidad="millones de S/",
                  definicion="lo que entra cada año mientras opera"),
        Parametro("n", _P0["n"], 3, 20, 1, "Años de operación n", grupo="proyecto", unidad="años",
                  definicion="cuántos años se cobra el flujo"),
        Parametro("L", _P0["L"], -300, 1000, 25, "Costo de cierre L", grupo="proyecto", unidad="millones de S/",
                  definicion="pago del año n+1 (remediar, desmantelar); negativo si se vende lo que queda"),
        Parametro("r", _P0["r"], 0, 40, 0.5, "Costo de capital r", grupo="mercado", unidad="%",
                  definicion="tasa con que se descuenta: lo que rinde una inversión de riesgo parecido"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un proyecto tiene dos TIR, una por debajo y otra por encima del costo de capital. ¿Se acepta?",
        contexto="Fisher (1930) está entre los pioneros de la regla del valor presente neto. La TIR es la tasa que lo anula, y es "
                 "cómoda porque se compara con el costo de capital; pero si el proyecto obliga a pagar al final (desmantelar, remediar) "
                 "puede haber más de una, o ninguna.",
        autores="Fisher (1930); la mina de Helmsley es de Brealey, Myers y Allen.",
        supuestos=["Flujos ciertos al final de cada año.", "Una sola tasa de descuento para todos los plazos.",
                   "El proyecto se toma o se deja: no hay otro excluyente."],
        variables=[("VAN, TIR", "valor y tasas que lo anulan — endógenas"), ("I, F, n, L", "flujos — exógenas"),
                   ("r", "costo de capital — exógena")],
        ecuaciones=[Ecuacion(r"a_0 + \frac{a_1}{1+r} + \frac{a_2}{(1+r)^2} + \ldots + \frac{a_n}{(1+r)^n} = 0", "tasa interna de retorno",
                             "la tasa que anula el valor presente de todos los flujos",
                             Fuente(9818, "424", 443, "the internal rate of return"), "(11.7.1)", relacion="literal",
                             notacion="a₀ → −I; a₁ … → F; el último → −L"),
                    Ecuacion(r"P_n = \frac{a_1}{1+r} + \frac{a_2}{(1+r)^2} + \ldots + \frac{a_n}{(1+r)^n}", "valor presente",
                             "lo que hay que depositar hoy para cubrir todos los pagos",
                             Fuente(9818, "415", 434, "what is the present value of these n payments"), "(11.5.1)", relacion="literal"),
                    Ecuacion(r"VPN = -600 + \frac{120}{1.116} + \frac{120}{1.116^2} + \ldots + \frac{120}{1.116^9} - \frac{150}{1.116^{10}} = 0", "la mina de Helmsley",
                             "con dos cambios de signo hay dos tasas que anulan el VPN",
                             Fuente(666, "125", 157, "Adviértase que hay dos tasas de descuento que hacen que el VPN"), "s. n.", relacion="literal",
                             notacion="600 → I; 120 → F; 9 → n; 150 → L")],
        derivacion=[r"s = \frac{1}{1+r}: \quad VAN = a_0 + a_1 s + \ldots + a_n s^n",
                    r"\mathrm{TIR} \Leftrightarrow \mathrm{raices\ } s > 0 \mathrm{\ de\ ese\ polinomio}",
                    r"VAN = -I + \frac{F}{r}\,[1 - (1+r)^{-n}] - L\,(1+r)^{-(n+1)}"],
        intuicion="Subir la tasa hace dos cosas: encoge los cobros y encoge también el costo de cierre, que está lejos. Con un "
                  "cierre caro, al principio gana lo segundo y el VAN sube con la tasa; después gana lo primero y baja. La curva es "
                  "una colina que puede cortar el cero dos veces, o no llegar a él.",
        equilibrio="La TIR es el costo de capital al que el proyecto no crea ni destruye valor. La decisión la da el signo del VAN al "
                   "costo de capital vigente.",
        limitaciones=["Calibración ilustrativa; el escenario de la mina es el ejemplo de Brealey, Myers y Allen.",
                      "La TIR no dice cuánto se gana ni sirve para ordenar proyectos de distinto tamaño.",
                      "Sin opciones: la posibilidad de parar o ampliar también vale."],
        evolucion="Descontar cupones en lugar de flujos da el precio de un bono, y su TIR es el rendimiento al vencimiento (x15). La "
                  "inversión de IS-LM (m10) también cae cuando sube la tasa.",
        graficos=[FuenteGrafica("reproduce", Fuente(666, "123", 155, "conectar los puntos con una línea continua y localizar la tasa"),
                                "F I g U R A 6.3", ejes="los mismos", como="la curva con una sola TIR, la de los flujos convencionales"),
                  FuenteGrafica("reproduce", Fuente(666, "125", 157, "La mina de Helmsley Iron tiene dos tasas internas de rendimiento"),
                                "F I g U R A 6.4", ejes="tasa de descuento y VPN, como en la obra",
                                como="la curva del VAN y los puntos en que vale cero; el escenario «mina» es la figura exacta")],
        fuentes=[Fuente(9818, "424", 443, "this equation does not have a unique positive solution", "TIR como raíz de un polinomio"),
                 Fuente(666, "125", 157, "La explicación radica en el doble cambio de signo", "la mina de Helmsley: dos TIR"),
                 Fuente(341, "104", 106, "puede haber varias tasas internas de retorno", "número de TIR y cambios de signo"),
                 Fuente(666, "123", 155, "La forma más fácil de calcular la TIR", "el proyecto de la figura 6.3")],
    ),
    escenarios=[
        Escenario("mina", "cierre de 150 al final (la mina de Helmsley)", {"L": 150.0},
                  "Aparece una segunda TIR, −44 %, sin sentido económico; la que importa baja de 13,7 a 11,6 %.",
                  cadena=["↑L", "dos cambios de signo", "dos TIR", "↓VAN"],
                  fuente=Fuente(666, "125", 157, "La explicación radica en el doble cambio de signo")),
        Escenario("dos_positivas", "inversión de 400, cierre muy caro (725) y costo de capital de 2 %", {"I": 400.0, "L": 725.0, "r": 2.0},
                  "Las dos TIR son positivas: al 2 % el VAN es negativo aunque la TIR mayor lo supere. La regla de la TIR falla.",
                  cadena=["↑L", "VAN(0) < 0", "el VAN sube y luego baja", "TIR > r", "VAN < 0: rechazar"],
                  fuente=Fuente(341, "104", 106, "puede haber varias tasas internas de retorno")),
        Escenario("sin_tir", "cierre de 1000", {"L": 1000.0},
                  "La colina no llega a cero: ninguna tasa hace rentable el proyecto y no hay TIR que informar.",
                  cadena=["↑↑L", "VAN < 0 a toda tasa", "ninguna TIR", "rechazar"],
                  fuente=Fuente(666, "135", 167, "el proyecto podría tener varias o ninguna TIR")),
        Escenario("rescate", "al cierre se recuperan 200 (L = −200)", {"L": -200.0},
                  "Un solo cambio de signo: TIR única y mayor; VAN y TIR vuelven a decir lo mismo.",
                  cadena=["L < 0", "flujos convencionales", "↑ TIR", "↑VAN"],
                  fuente=Fuente(9818, "424", 443, "So there is a unique internal rate of return")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejemplo 11.7.1: 24,3 %", _v_sydsaeter),
        Verificacion("Brealey et al., figura 6.3: 28 % y −889", _v_brealey),
        Verificacion("Brealey et al., figura 6.4: −44,0 % y 11,6 %", _v_helmsley),
        Verificacion("el VAN se anula en cada TIR; cota de Descartes", _v_raices),
        Verificacion("flujos convencionales: TIR única y equivalente al VAN", _v_unica),
        Verificacion("la figura: la curva es el VAN de los flujos", _v_figura),
    ],
)
