"""simuladores/econometria/modelos/nivel_07/r22_heckman.py — selección muestral: el modelo de Heckman (sección VII).

Modelo de selección de Cameron y Trivedi (16.5), con la simulación de Adams (6.4.2) como calibración:
  participación  y₁* = x₁′β₁ + ε₁ = c + d_x(x − ½) + d_z(z − ½) + ε₁        resultado  y₂* = x₂′β₂ + ε₂ = a + b·x + ε₂
y₂ se observa solo si y₁* > 0, y (ε₁, ε₂) son normales con covarianza σ₁₂. Entonces
  E[y₂|x, y₁* > 0] = x₂′β₂ + σ₁₂·λ(x₁′β₁),   λ(z) = φ(z)/Φ(z)
MCO con los que participan omite λ: sesgo de variable omitida. Heckman la estima con un probit y la incluye.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_07.r21_tobit import _Phi, _lam
import config

_N, _NUBE, _A = 8000, 260, 6.0                       # muestra de las estimaciones, puntos dibujados y constante a


@lru_cache(maxsize=2)
def _azar(semilla=_mc.SEMILLA + 22, n=_N):
    rng = np.random.default_rng(semilla)
    return rng.random(n), rng.random(n), rng.standard_normal(n), rng.standard_normal(n)


def _probit(X, d):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        z = X @ b
        q = np.where(d, 1.0, -1.0)
        lam = q * _lam(q * z)
        H = (X * (lam * (lam + z))[:, None]).T @ X
        paso = np.linalg.solve(H, X.T @ lam)
        b = b + paso
        if np.abs(paso).max() < 1e-10:
            break
    return b


def _mco(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)


def _dos_etapas(x, z, d, y):
    """(β₂ de MCO, (a, b, σ₁₂) de Heckman, R² de λ̂ sobre x, β₁ del probit); y solo se usa donde d."""
    X1 = np.column_stack([np.ones_like(x), x - 0.5, z - 0.5])
    g = _probit(X1, d)
    lam = _lam(X1[d] @ g)
    X2 = np.column_stack([np.ones(d.sum()), x[d]])
    r = lam - X2 @ _mco(X2, lam)
    return _mco(X2, y[d]), _mco(np.column_stack([X2, lam]), y[d]), 1 - float(r @ r / np.sum((lam - lam.mean()) ** 2)), g


@lru_cache(maxsize=64)
def _estimar(rho, b, c, dx, dz):
    x, z, e1, u = _azar()
    d = c + dx * (x - 0.5) + dz * (z - 0.5) + e1 > 0
    y = _A + b * x + rho * e1 + math.sqrt(1 - rho ** 2) * u
    return _dos_etapas(x, z, d, y) + (float(d.mean()), d, y)


def _est(p):
    return _estimar(p["rho"], p["b"], p["c"], p["dx"], p["dz"])


def _ind(p, x, z):
    return p["c"] + p["dx"] * (x - 0.5) + p["dz"] * (z - 0.5)


def _resultados(p):
    mco, hk, r2, g, part, d, y = _est(p)
    return {"pendiente de MCO con los que participan": float(mco[1]), "pendiente de Heckman en dos etapas": float(hk[1]),
            "pendiente verdadera b": p["b"], "σ₁₂ estimada (coeficiente de λ)": float(hk[2]), "σ₁₂ verdadera": p["rho"],
            "participan (%)": 100 * part, "R² de λ sobre x": r2,
            "media de λ entre quienes participan": float(np.mean(_lam(np.column_stack([np.ones(d.sum()), _azar()[0][d] - 0.5, _azar()[1][d] - 0.5]) @ g)))}


def _curvas(p):
    mco, hk, r2, g, part, d, y = _est(p)
    x = _azar()[0]
    r = np.linspace(0, 1, 101)
    nube = [(float(a), float(b), "") for a, b, s in zip(x[:_NUBE], y[:_NUBE], d[:_NUBE]) if s]
    return {"lineas": {"media latente $x_2'\\beta_2$": (r, _A + p["b"] * r, config.AZUL2),
                       "media de quienes participan (z fijo)": (r, _A + p["b"] * r + p["rho"] * _lam(_ind(p, r, p["z0"])), config.ROJO),
                       "recta de MCO": (r, mco[0] + mco[1] * r, config.DORADO),
                       "recta de Heckman": (r, hk[0] + hk[1] * r, config.VERDE)},
            "puntos": nube,
            "anotacion": (f"pendiente: verdadera {p['b']:.2f};  MCO {mco[1]:.2f};  Heckman {hk[1]:.2f}\n"
                          f"participan {100 * part:.0f} %;  $\\sigma_{{12}}$ estimada {hk[2]:.2f}\n"
                          f"$R^2$ de $\\lambda$ sobre x: {r2:.2f}")}


def _ecuaciones_calibradas(p):
    i = float(_ind(p, 0.5, p["z0"]))
    return [f"y_1^* = {p['c']:.2f} + {p['dx']:.2f}\\,(x - 0.5) + {p['dz']:.2f}\\,(z - 0.5) + \\varepsilon_1",
            f"y_2^* = {_A:.0f} + {p['b']:.2f}\\,x + \\varepsilon_2, \\quad \\sigma_{{12}} = {p['rho']:.2f}",
            f"x = 0.5, \\; z = {p['z0']:.2f}: \\quad E[y_2|y_1^*>0] = {_A + p['b'] / 2:.2f} + {p['rho']:.2f} \\times {float(_lam(i)):.3f} = {_A + p['b'] / 2 + p['rho'] * float(_lam(i)):.3f}"]


_P0 = {"rho": 0.5, "b": -3.0, "dx": -4.0, "dz": -5.0, "c": 0.0, "z0": 0.5}


def _v_media():
    """(16.37) y (16.38) contra la integración de la normal bivariada: E y V de ε₂ dado ε₁ > −k."""
    peor = 0.0
    t = np.linspace(-10, 10, 400001)
    f = _mc.normal(t) * (t[1] - t[0])
    for rho in (-0.8, 0.3, 0.9):
        for k in (-1.5, 0.0, 1.2):
            w = np.where(t > -k, f, 0.0)
            w = w / w.sum()
            m = rho * float((w * t).sum())
            v = 1 - rho ** 2 + rho ** 2 * float((w * t * t).sum()) - m ** 2
            la = float(_lam(k))
            peor = max(peor, abs(m - rho * la), abs(v - (1 - rho ** 2 * la * (k + la))))
    return peor < 1e-4, f"media σ₁₂λ y varianza σ₂² − σ₁₂²λ(x₁′β₁ + λ): error máximo {peor:.1e}"


def _v_consistencia():
    """Heckman recupera (a, b, σ₁₂) y el probit β₁; medias de 60 muestras de 1 500 con su error estándar."""
    rng = np.random.default_rng(9)
    R = []
    for _ in range(60):
        x, z, e1, u = rng.random(1500), rng.random(1500), rng.standard_normal(1500), rng.standard_normal(1500)
        d = 1.5 - 3 * (x - 0.5) - 5 * (z - 0.5) + e1 > 0
        _m, hk, _r, g = _dos_etapas(x, z, d, 6 - 3 * x + 0.5 * e1 + math.sqrt(0.75) * u)
        R.append(np.r_[hk, g])
    R = np.array(R)
    q = (R.mean(axis=0) - [6, -3, 0.5, 1.5, -3, -5]) / (R.std(axis=0) / math.sqrt(60))
    return np.abs(q[:3]).max() < 4 and np.abs(R.mean(axis=0) - [6, -3, 0.5, 1.5, -3, -5]).max() < 0.1, \
        f"medias {R.mean(axis=0).round(3)}; z de (a, b, σ₁₂) = {q[:3].round(2)}"


def _v_sesgo():
    """El sesgo de MCO es σ₁₂ por la pendiente de λ sobre x entre los que participan (variable omitida, población por malla)."""
    u = (np.arange(400) + 0.5) / 400
    X, Z = np.meshgrid(u, u)
    k = -4 * (X - 0.5) - 5 * (Z - 0.5)
    w = _Phi(k)
    la = _lam(k)
    mx, ml = np.sum(w * X) / w.sum(), np.sum(w * la) / w.sum()
    delta = np.sum(w * (X - mx) * (la - ml)) / np.sum(w * (X - mx) ** 2)
    mco, *_ = _est(_P0)
    ee = 4 / (0.28 * math.sqrt(0.5 * _N))
    return abs(mco[1] + 3 - 0.5 * delta) < ee and abs(delta) > 0.2, \
        f"sesgo de MCO {mco[1] + 3:.3f} frente a σ₁₂·δ = 0,5 × {delta:.3f} = {0.5 * delta:.3f} (± {ee:.2f})"


def _v_independencia():
    """Con σ₁₂ = 0, MCO con los que participan no se sesga; con d_x = 0 tampoco la pendiente, aunque sí la constante."""
    ee = 4 / (0.28 * math.sqrt(0.5 * _N))
    a = _est(dict(_P0, rho=0.0))[0]
    b = _est(dict(_P0, dx=0.0))[0]
    return abs(a[1] + 3) < ee and abs(a[0] - 6) < ee and abs(b[1] + 3) < ee and b[0] - 6 > 0.12, \
        f"σ₁₂ = 0: ({a[0]:.2f}; {a[1]:.2f}); d_x = 0: constante {b[0]:.2f} (verdadera 6), pendiente {b[1]:.2f}"


def _v_exclusion():
    """Sin la variable excluida (d_z = 0), λ es casi lineal en x y la dispersión de Heckman se multiplica."""
    rng = np.random.default_rng(10)
    sd, r2 = [], []
    for dz in (-5.0, 0.0):
        est, rr = [], []
        for _ in range(40):
            x, z, e1, u = rng.random(1000), rng.random(1000), rng.standard_normal(1000), rng.standard_normal(1000)
            d = 0.5 - 3 * (x - 0.5) + dz * (z - 0.5) + e1 > 0
            _m, hk, r, _g = _dos_etapas(x, z, d, 6 - 3 * x + 0.5 * e1 + math.sqrt(0.75) * u)
            est.append(hk[1])
            rr.append(r)
        sd.append(float(np.std(est)))
        r2.append(float(np.mean(rr)))
    return sd[1] > 2 * sd[0] and r2[1] > 0.8 > r2[0], \
        f"desviación de la pendiente {sd[0]:.3f} con z y {sd[1]:.3f} sin z; R² de λ sobre x {r2[0]:.2f} y {r2[1]:.2f}"


_F37 = Fuente(726, "549", 573, "16.1 we obtain", "la media de quienes participan")

MODELO = Modelo(
    id="r22", nivel=7, nombre="Selección muestral: Heckman y la variable omitida que crea la muestra",
    xlabel="Característica (x)", ylabel="Resultado $y_2$",
    parametros=[
        Parametro("rho", _P0["rho"], -0.9, 0.9, 0.1, "Covarianza de los errores σ₁₂", grupo="selección", unidad="—",
                  definicion="cuánto comparten lo no observado de participar y lo no observado del resultado (varianzas unitarias)"),
        Parametro("dx", _P0["dx"], -4, 4, 0.5, "Efecto de x en participar", grupo="selección", unidad="—",
                  definicion="con 0, x no influye en quién entra en la muestra"),
        Parametro("dz", _P0["dz"], -6, 0, 0.5, "Efecto de z (excluida) en participar", grupo="selección", unidad="—",
                  definicion="z mueve la participación pero no el resultado; con 0 no hay variable excluida"),
        Parametro("c", _P0["c"], -1.0, 1.5, 0.1, "Nivel de participación c", grupo="selección", unidad="—",
                  definicion="índice de participación cuando x y z valen ½"),
        Parametro("b", _P0["b"], -4, 4, 0.5, "Efecto de x en el resultado, b", grupo="resultado", unidad="u. de y",
                  definicion="la pendiente que se quiere estimar"),
        Parametro("z0", _P0["z0"], 0, 1, 0.05, "Valor de z en el gráfico", grupo="dónde se mide", unidad="—",
                  definicion="z con que se dibuja la media de quienes participan"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si solo se ve el salario de quien decidió trabajar, ¿por qué la regresión con esa muestra se equivoca aunque el modelo "
                 "sea correcto, y cómo se corrige?",
        contexto="El salario de quien no trabaja no existe en los datos, y quien trabaja no es una muestra al azar: lo no observado que "
                 "empuja a participar puede ser lo mismo que sube el salario. Heckman (1979) mostró que el problema es una variable "
                 "omitida que se puede calcular.",
        autores="Heckman (1979); exposición de Cameron y Trivedi; simulación de Adams.",
        supuestos=["Errores normales conjuntos de varianza uno y covarianza σ₁₂.", "x y z uniformes entre 0 y 1, independientes.",
                   "El resultado se ve solo si el índice de participación es positivo."],
        variables=[("y_2, \\hat\\beta_2, \\hat\\sigma_{12}", "resultado observado y estimaciones — endógenos"),
                   ("x, z", "característica que afecta a los dos procesos y variable que solo afecta a participar — exógenas"),
                   ("a, b, c, d_x, d_z, \\sigma_{12}", "proceso generador — exógenos")],
        ecuaciones=[
            Ecuacion("y_1^* = x_1'\\beta_1 + \\varepsilon_1, \\quad y_2^* = x_2'\\beta_2 + \\varepsilon_2", "las dos ecuaciones latentes",
                     "una decide si se participa; la otra, cuánto",
                     Fuente(726, "547", 571, "The standard model speciﬁes a linear model with"), "(16.31)", relacion="literal"),
            Ecuacion("y_2 = y_2^* \\; si \\; y_1^* > 0", "qué se observa", "sin participación no hay resultado que anotar",
                     Fuente(726, "547", 571, "and a resultant outcome equation that"), "(16.30)", relacion="literal"),
            Ecuacion("\\varepsilon_2 = \\sigma_{12}\\,\\varepsilon_1 + \\xi", "errores relacionados", "la parte del error del resultado que viene de la participación",
                     Fuente(726, "549", 573, "where the random variable ξ is independent of"), "(16.35)", relacion="literal"),
            Ecuacion("E[y_2|x, y_1^*>0] = x_2'\\beta_2 + \\sigma_{12}\\,\\lambda(x_1'\\beta_1)", "media de quienes participan",
                     "la recta verdadera más un término que depende de x: si se omite, sesga",
                     _F37, "(16.37)", relacion="literal"),
            Ecuacion("y_{2i} = x_{2i}'\\beta_2 + \\sigma_{12}\\,\\lambda(x_{1i}'\\hat\\beta_1) + v_i", "dos etapas de Heckman",
                     "un probit da λ; después, MCO con λ como regresor",
                     Fuente(726, "550", 574, "ments the OLS regression by an estimate of the omitted regressor"), "(16.40)", relacion="literal"),
        ],
        derivacion=["E[y_2|x,y_1^*>0] = x_2'\\beta_2 + E[\\varepsilon_2\\,|\\,\\varepsilon_1 > -x_1'\\beta_1]",
                    "= x_2'\\beta_2 + \\sigma_{12}\\,E[\\varepsilon_1\\,|\\,\\varepsilon_1 > -x_1'\\beta_1] = x_2'\\beta_2 + \\sigma_{12}\\,\\lambda(x_1'\\beta_1)",
                    "\\frac{\\partial E[y_2|x,y_1=1]}{\\partial x} = b - \\sigma_{12}\\,\\lambda(\\lambda + x_1'\\beta_1)\\,d_x",
                    "\\mathrm{plim}\\,\\hat b_{MCO} = b + \\sigma_{12}\\,\\frac{Cov(x, \\lambda\\,|\\,y_1=1)}{Var(x\\,|\\,y_1=1)}"],
        intuicion="Con una x que desanima a participar, quienes participan a pesar de tener x alta son los que tenían algo no observado a "
                  "favor; si eso mismo sube su resultado, los de x alta parecen mejores de lo que son y la pendiente se aplana. λ mide "
                  "cuánto hubo que tener a favor: es grande donde participar era improbable.",
        equilibrio="No hay sesgo si los errores no se relacionan (σ₁₂ = 0); y la pendiente tampoco se sesga si x no influye en participar, "
                   "aunque la constante sí.",
        limitaciones=["Sin una variable excluida, la corrección vive de la curvatura de λ, que es casi recta: estimaciones muy imprecisas.",
                      "Supone normalidad; si falla, λ no es la corrección correcta.",
                      "Los errores estándar de la segunda etapa no son los de MCO: aquí solo se muestran los coeficientes.",
                      "Constante 6, pendiente −3, 4 − 5z y covarianza 0,5 son los de Adams; el efecto de x en participar y el nivel base de participación son una calibración ilustrativa."],
        evolucion="Es la variable omitida de r06 creada por la muestra; generaliza el tobit (r21) y usa el probit (r20). Si el programa se "
                  "elige por lo observado, basta emparejar (r34).",
        fuentes=[_F37, Fuente(669, "143", 174, "Selection is modeled as the correlation between the two unobserved terms", "la simulación que se calibra"),
                 Fuente(726, "551", 575, "The model with normally distributed errors is close to unidentiﬁed, however, if ex", "por qué hace falta una variable excluida")],
        graficos=[FuenteGrafica("deriva", _F37, "(16.37)", "x en el horizontal y el resultado en el vertical",
                                "la media latente, la de quienes participan (16.37) con z fijo, y las rectas de MCO y de (16.40) sobre la "
                                "muestra simulada; los puntos son los participantes", [726, 669, 1203, 955, 1208, 455])],
    ),
    escenarios=[
        Escenario("sin_correlacion", "los errores no se relacionan (σ₁₂ = 0)", {"rho": 0.0},
                  "La media de quienes participan coincide con la latente y MCO acierta: la muestra está seleccionada, pero por cosas que no tocan el resultado.",
                  cadena=["σ₁₂ = 0", "E[ε₂|participa] = 0", "nada omitido", "MCO consistente"],
                  fuente=Fuente(726, "549", 573, "regression of y2 on x2 will give a con")),
        Escenario("seleccion_fuerte", "lo no observado pesa mucho más (σ₁₂ = 0,9)", {"rho": 0.9},
                  "La recta de MCO se aplana casi el doble: el término omitido σ₁₂·λ crece con la covarianza. La de Heckman sigue cerca de la verdadera.",
                  cadena=["↑σ₁₂", "↑ término omitido σ₁₂·λ", "↑ sesgo de MCO", "la corrección lo absorbe"],
                  fuente=Fuente(726, "550", 574, "leads to inconsistent estimation of β unless the errors are uncor")),
        Escenario("sin_excluida", "nada más que x decide participar (d_z = 0)", {"dz": 0.0},
                  "λ es casi una recta en x (R² cercano a 1): la segunda etapa no distingue λ de x y la corrección se vuelve muy imprecisa.",
                  cadena=["d_z = 0", "λ función solo de x", "λ casi lineal en x", "multicolinealidad", "↑ varianza de Heckman"],
                  fuente=Fuente(726, "551", 575, "is approximately linear over a wide range of its argument")),
        Escenario("x_no_decide", "x no influye en participar (d_x = 0, c = 1,5)", {"dx": 0.0, "c": 1.5},
                  "Es la simulación de Adams (participar depende de 4 − 5z): λ no depende de x, así que por (16.37) la pendiente con solo los que participan no se sesga; la constante sube, porque quienes participan "
                  "tienen ε₂ mayor en promedio. Adams anota además un cero a quien no participa, y con esos ceros su MCO sí se sesga.",
                  cadena=["d_x = 0", "λ no varía con x", "pendiente sin sesgo", "constante sesgada"],
                  fuente=Fuente(669, "144", 175, "the simulation z only affects whether or not y is censored, while")),
    ],
    verificaciones=[
        Verificacion("media (16.37) y varianza (16.38) de la muestra seleccionada", _v_media),
        Verificacion("Heckman en dos etapas es consistente", _v_consistencia),
        Verificacion("sesgo de MCO = variable omitida λ", _v_sesgo),
        Verificacion("cuándo no hay sesgo", _v_independencia),
        Verificacion("sin variable excluida, λ es casi lineal", _v_exclusion),
    ],
)
