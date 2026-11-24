"""simuladores/econometria/modelos/nivel_07/r21_tobit.py — tobit: censura y truncamiento (sección VII).

El ejemplo simulado de Cameron y Trivedi (16.1): horas deseadas y* = β₁ + β₂·ln w + ε, ε ~ N(0, σ²). Si y* ≤ 0 no se
trabaja: con censura se anota 0; con truncamiento, la persona no está en la muestra.
  latente:    E[y*|x] = x′β
  truncada:   E[y|x, y > 0] = x′β + σ·λ(x′β/σ),  λ(z) = φ(z)/Φ(z)
  censurada:  E[y|x] = Φ(x′β/σ)·x′β + σ·φ(x′β/σ)
MCO sobre lo censurado o lo truncado da una pendiente más plana; el tobit, por máxima verosimilitud, la recupera si el
error es normal y homocedástico.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_N, _NUBE, _M, _S = 4000, 200, 2.75, 0.60            # muestra de las estimaciones, puntos dibujados y ln w ~ N(2,75; 0,60²)
_erfc = np.frompyfunc(math.erfc, 1, 1)


def _Phi(z):
    return 0.5 * np.asarray(_erfc(-np.asarray(z, float) / math.sqrt(2)), float)


def _lam(z):
    """Inversa de la razón de Mills, φ(z)/Φ(z)."""
    return _mc.normal(z) / _Phi(z)


@lru_cache(maxsize=4)
def _azar(semilla=_mc.SEMILLA + 21, n=_N):
    rng = np.random.default_rng(semilla)
    return _M + _S * rng.standard_normal(n), rng.standard_normal(n)


def _desv(p, x):
    """σ_i = σ·exp[h·(ln w − 2,75)]: con h = 0, homocedástico."""
    return p["sigma"] * np.exp(p["het"] * (x - _M))


def _medias(p, x):
    """(latente, truncada, censurada) en ln w = x: las tres de (16.23)."""
    xb, s = p["b1"] + p["b2"] * x, _desv(p, x)
    w = xb / s
    return xb, xb + s * _lam(w), _Phi(w) * xb + s * _mc.normal(w)


def _mco(x, y):
    return float(np.sum((x - x.mean()) * y) / np.sum((x - x.mean()) ** 2)) if len(x) > 2 else 0.0


def _tobit(x, y):
    """(β₁, β₂, σ, puntuación máxima) por Newton en la forma de Olsen (γ = β/σ, θ = 1/σ), globalmente cóncava."""
    d = y > 0
    X = np.column_stack([np.ones_like(x), x])
    u, Xp, yp, X0 = float(np.std(y)) or 1.0, X[d], None, X[~d]
    yp = y[d] / u
    par = np.array([0.0, 0.0, 1.0])
    for _ in range(60):
        g, t = par[:2], par[2]
        e = t * yp - Xp @ g
        z = -(X0 @ g)
        lam = _lam(z)
        grad = np.r_[Xp.T @ e - X0.T @ lam, len(yp) / t - yp @ e]
        dl = lam * (lam + z)
        H = np.zeros((3, 3))
        H[:2, :2] = -(Xp.T @ Xp) - (X0 * dl[:, None]).T @ X0
        H[:2, 2] = H[2, :2] = Xp.T @ yp
        H[2, 2] = -len(yp) / t ** 2 - yp @ yp
        paso = np.linalg.solve(H, grad)
        while par[2] - paso[2] <= 0:
            paso = paso / 2
        par = par - paso
        if np.abs(paso).max() < 1e-11:
            break
    return par[0] / par[2] * u, par[1] / par[2] * u, u / par[2], float(np.abs(grad).max())


@lru_cache(maxsize=64)
def _estimar(b1, b2, sigma, het):
    x, e = _azar()
    p = {"b1": b1, "b2": b2, "sigma": sigma, "het": het}
    ye = b1 + b2 * x + _desv(p, x) * e
    d = ye > 0
    return _mco(x, np.maximum(ye, 0)), _mco(x[d], ye[d]), _tobit(x, np.maximum(ye, 0)), float(1 - d.mean())


def _est(p):
    return _estimar(p["b1"], p["b2"], p["sigma"], p["het"])


def _resultados(p):
    mc, mt, (t1, t2, ts, _g), cen = _est(p)
    x = p["lnw"]
    lat, tru, cns = (float(v) for v in _medias(p, np.array(x)))
    w = lat / float(_desv(p, np.array(x)))
    lam = float(_lam(w))
    return {"horas deseadas E[y*|x]": lat, "horas de quienes trabajan E[y|x, y>0]": tru, "horas de todos E[y|x]": cns,
            "probabilidad de trabajar (%)": 100 * float(_Phi(w)), "censura en la muestra (%)": 100 * cen,
            "pendiente de MCO con datos censurados": mc, "pendiente de MCO con datos truncados": mt,
            "pendiente del tobit": t2, "efecto marginal sobre las horas de todos": float(_Phi(w)) * p["b2"] if p["het"] == 0 else
            float(np.diff(_medias(p, np.array([x - 1e-4, x + 1e-4]))[2])[0] / 2e-4)}


def _curvas(p):
    x, e = _azar()
    r = np.linspace(1.0, 4.5, 141)
    lat, tru, cns = _medias(p, r)
    ye = p["b1"] + p["b2"] * x[:_NUBE] + _desv(p, x[:_NUBE]) * e[:_NUBE]
    dentro = (x[:_NUBE] > 1.0) & (x[:_NUBE] < 4.5)
    mc, mt, (t1, t2, ts, _g), cen = _est(p)
    return {"lineas": {"media truncada ($y>0$)": (r, tru, config.VERDE), "media censurada": (r, cns, config.ROJO),
                       "media latente $x'\\beta$": (r, lat, config.AZUL2)},
            "puntos": [(float(a), float(b), "") for a, b in zip(x[:_NUBE][dentro], ye[dentro])],
            "anotacion": (f"pendiente verdadera {p['b2']:.0f};  censura {100 * cen:.0f} %\n"
                          f"MCO: censurada {mc:.0f};  truncada {mt:.0f}\n"
                          f"tobit: {t2:.0f}")}


def _ecuaciones_calibradas(p):
    x = p["lnw"]
    lat, tru, cns = (float(v) for v in _medias(p, np.array(x)))
    s = float(_desv(p, np.array(x)))
    return [f"y^* = {p['b1']:.0f} + {p['b2']:.0f}\\,\\ln w + \\varepsilon, \\quad \\sigma = {s:.0f}",
            f"\\ln w = {x:.2f}: \\quad x'\\beta = {lat:.0f}, \\quad x'\\beta/\\sigma = {lat / s:.3f}",
            f"E[y|x, y>0] = {lat:.0f} + {s:.0f} \\times {float(_lam(lat / s)):.3f} = {tru:.0f}",
            f"E[y|x] = {float(_Phi(lat / s)):.3f} \\times {lat:.0f} + {s:.0f} \\times {float(_mc.normal(lat / s)):.3f} = {cns:.0f}"]


_P0 = {"b1": -2500.0, "b2": 1000.0, "sigma": 1000.0, "lnw": 2.75, "het": 0.0}


def _v_medias():
    """(16.23) contra la integración numérica de la normal latente, en cinco salarios y dos dispersiones."""
    peor = 0.0
    z = np.linspace(-12, 12, 200001)
    fz = _mc.normal(z) * (z[1] - z[0])
    for s in (1000.0, 400.0):
        p = dict(_P0, sigma=s)
        for x in (1.5, 2.0, 2.5, 3.0, 4.0):
            lat, tru, cns = (float(v) for v in _medias(p, np.array(x)))
            y = lat + s * z
            m, q = float((np.maximum(y, 0) * fz).sum()), float(fz[y > 0].sum())
            peor = max(peor, abs(m - cns), abs(m / q - tru) / 50)
    return peor < 0.05, f"mayor diferencia {peor:.4f} horas (truncada, entre 50 por el salto de la malla)"


def _v_efectos():
    """Los efectos marginales (16.25) contra la derivada numérica de (16.23)."""
    peor = 0.0
    for x in (1.5, 2.5, 3.5):
        h = 1e-4
        a, b = _medias(_P0, np.array(x - h)), _medias(_P0, np.array(x + h))
        w = (_P0["b1"] + _P0["b2"] * x) / _P0["sigma"]
        lam = float(_lam(w))
        num = [float(b[k] - a[k]) / (2 * h) for k in range(3)]
        teo = [1000.0, (1 - w * lam - lam ** 2) * 1000, float(_Phi(w)) * 1000]
        peor = max(peor, max(abs(u - v) for u, v in zip(num, teo)))
    return peor < 1e-2, f"error máximo {peor:.1e} horas por unidad de ln w"


def _v_tobit():
    """El tobit recupera (β₁, β₂, σ) y anula la puntuación; error estándar por 60 muestras de 1 000."""
    rng = np.random.default_rng(5)
    est = []
    for _ in range(60):
        x = _M + _S * rng.standard_normal(1000)
        est.append(_tobit(x, np.maximum(-2500 + 1000 * x + 1000 * rng.standard_normal(1000), 0))[:3])
    est = np.array(est)
    z = (est.mean(axis=0) - [-2500, 1000, 1000]) / (est.std(axis=0) / math.sqrt(60))
    g = _est(_P0)[2][3]
    return np.abs(z).max() < 4 and g < 1e-5, f"medias {est.mean(axis=0).round(0)}; z = {z.round(2)}; puntuación máxima {g:.1e}"


def _v_mco():
    """Con regresor normal, el límite de MCO censurado es β₂·P(y* > 0); y las dos pendientes de MCO son más planas que β₂."""
    mc, mt, _t, cen = _est(_P0)
    q = float(_Phi(250 / math.hypot(1000, 600)))
    ee = 1000 / (_S * math.sqrt(_N))
    return abs(mc - 1000 * q) < 4 * ee and mt < 1000 and mc < 1000, \
        f"MCO censurado {mc:.0f} frente a 1000 × {q:.3f} = {1000 * q:.0f} (± {4 * ee:.0f}); truncado {mt:.0f}"


def _v_heterocedastico():
    """Con σ_i = σ·exp[0,8(ln w − 2,75)], el tobit homocedástico es inconsistente: la diferencia supera 10 errores estándar."""
    t2, ee = _estimar(-2500.0, 1000.0, 1000.0, 0.8)[2][1], 1000 / (_S * math.sqrt(_N))
    return abs(t2 - 1000) > 10 * ee and abs(_est(_P0)[2][1] - 1000) < 4 * ee, \
        f"tobit con heterocedasticidad {t2:.0f}; homocedástico {_est(_P0)[2][1]:.0f}; verdadero 1000 (ee ≈ {ee:.0f})"


_FIG = Fuente(726, "531", 555, "The middle curve", "la figura de las tres medias")

MODELO = Modelo(
    id="r21", nivel=7, nombre="Tobit: lo que cuesta no ver lo negativo",
    xlabel="Logaritmo del salario por hora ($\\ln w$)", ylabel="Horas de trabajo al año",
    parametros=[
        Parametro("lnw", _P0["lnw"], 1.0, 4.5, 0.05, "Salario en que se mide (ln w)", grupo="dónde se mide", unidad="logaritmo",
                  definicion="logaritmo del salario por hora en que se evalúan las tres medias y el efecto marginal"),
        Parametro("sigma", _P0["sigma"], 600, 2000, 50, "Desviación del error σ", grupo="proceso generador", unidad="horas",
                  definicion="dispersión de las horas deseadas en torno a su media"),
        Parametro("b1", _P0["b1"], -3200, -500, 50, "Constante β₁", grupo="proceso generador", unidad="horas",
                  definicion="sube o baja las horas deseadas: cuanto menor, más gente queda en cero"),
        Parametro("b2", _P0["b2"], 600, 1500, 50, "Pendiente β₂", grupo="proceso generador", unidad="horas por unidad de ln w",
                  definicion="cuánto suben las horas deseadas con el logaritmo del salario"),
        Parametro("het", _P0["het"], -1.0, 1.0, 0.1, "Heterocedasticidad h", grupo="proceso generador", unidad="—",
                  definicion="la desviación del error es σ·exp[h(ln w − 2,75)]; con 0 es constante, como supone el tobit"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si quienes desean trabajar cero horas o menos se anotan con cero, o ni siquiera aparecen, ¿qué le pasa a la relación "
                 "entre salario y horas, y se puede recuperar la verdadera?",
        contexto="Tobin (1958) estudió el gasto en bienes durables, donde muchos hogares gastan cero. Es el caso general de las "
                 "soluciones de esquina: horas de trabajo, donaciones, seguros. Amemiya (1973) demostró las propiedades del estimador.",
        autores="Tobin (1958); Amemiya (1973); el ejemplo simulado es de Cameron y Trivedi.",
        supuestos=["Hay una variable latente lineal en los regresores.", "El error es normal y de varianza constante.",
                   "La misma ecuación decide si se trabaja y cuánto (si no, r22)."],
        variables=[("E[y|x], las pendientes", "medias observables y estimaciones — endógenas"),
                   ("\\ln w", "logaritmo del salario, normal de media 2,75 y desviación 0,60"),
                   ("\\beta_1, \\beta_2, \\sigma, h", "proceso generador — exógenos")],
        ecuaciones=[
            Ecuacion("y^* = -2500 + 1000\\,\\ln w + \\varepsilon", "horas deseadas", "la relación que se quiere conocer; puede dar negativo",
                     Fuente(726, "530", 554, "is speciﬁed to be of linear-log form with data-generation process"), "(16.1)", relacion="literal"),
            Ecuacion("\\lambda(z) = \\frac{\\phi(z)}{\\Phi(z)}", "inversa de la razón de Mills", "cuánto sube la media de una normal al quitarle la cola",
                     Fuente(726, "541", 565, "calling it the inverse Mills ratio. From Johnson and"), "(16.22)", relacion="literal"),
            Ecuacion("E[y|x, y>0] = x'\\beta + \\sigma\\lambda(x'\\beta/\\sigma), \\quad E[y|x] = \\Phi(x'\\beta/\\sigma)\\,x'\\beta + \\sigma\\phi(x'\\beta/\\sigma)",
                     "medias truncada y censurada", "curvas, aunque la latente sea recta",
                     Fuente(726, "541", 565, "the conditional means in (16.20) specialize to"), "(16.23)", relacion="literal"),
            Ecuacion("\\frac{\\partial E[y|x]}{\\partial x} = \\Phi(w)\\,\\beta, \\quad \\frac{\\partial E[y|x,y>0]}{\\partial x} = [1 - w\\lambda(w) - \\lambda(w)^2]\\,\\beta",
                     "efectos marginales", "sobre las horas de todos y de quienes trabajan; w = x′β/σ",
                     Fuente(726, "542", 566, "Differentiating each with respect to"), "(16.25)", relacion="literal"),
            Ecuacion("\\ln L_N(\\beta,\\sigma^2) = \\sum_{i=1}^{N}\\left\\{ d_i\\left(-\\frac{1}{2}\\ln 2\\pi - \\frac{1}{2}\\ln\\sigma^2 - \\frac{1}{2\\sigma^2}(y_i - x_i'\\beta)^2\\right) + (1-d_i)\\ln\\left(1 - \\Phi\\left(\\frac{x_i'\\beta}{\\sigma}\\right)\\right)\\right\\}",
                     "verosimilitud del tobit", "lo que el tobit hace máximo: los que trabajan (d = 1) aportan su densidad; los demás, la probabilidad de no trabajar",
                     Fuente(726, "537", 561, "maximizes the censored log-likelihood function"), "(16.15)", relacion="literal"),
            Ecuacion("\\sigma_i^2 = \\exp(z_i'\\gamma)", "heterocedasticidad", "si la dispersión cambia con el salario, el tobit de varianza constante falla",
                     Fuente(726, "538", 562, "Consistent estimation with heteroskedastic normal errors is possible by specifying"), "s. n.", relacion="literal"),
        ],
        derivacion=["y = y^* \\; si \\; y^* > 0: \\quad E[y|x,y>0] = x'\\beta + E[\\varepsilon\\,|\\,\\varepsilon > -x'\\beta]",
                    "E[\\varepsilon|\\varepsilon > -x'\\beta] = \\sigma\\,\\frac{\\phi(x'\\beta/\\sigma)}{\\Phi(x'\\beta/\\sigma)} = \\sigma\\lambda(x'\\beta/\\sigma)",
                    "E[y|x] = Pr[y^*>0]\\,E[y|x,y>0] = \\Phi(w)\\,x'\\beta + \\sigma\\phi(w)",
                    "\\frac{\\partial E[y|x]}{\\partial x} = \\phi(w)\\,w\\,\\beta + \\Phi(w)\\,\\beta - w\\,\\phi(w)\\,\\beta = \\Phi(w)\\,\\beta",
                    "\\sigma_i^2 = e^{z_i'\\gamma}, \\quad z_i'\\gamma = 2\\ln\\sigma + 2h(\\ln w_i - 2.75) \\Rightarrow \\sigma_i = \\sigma\\,e^{h(\\ln w_i - 2.75)}"],
        intuicion="Entre quienes ganan poco, muchos desean trabajar cero o menos. Al poner ceros en lugar de negativos, la media sube por "
                  "la izquierda; al borrarlos, sube más todavía. Por la derecha casi nadie se censura y las tres medias coinciden. La recta "
                  "ajustada a lo que se ve es, por eso, más plana que la verdadera.",
        equilibrio="La media truncada está siempre sobre la censurada, y esta sobre la latente. Las tres se juntan cuando la probabilidad "
                   "de censura es casi cero.",
        limitaciones=["Si el error no es normal o no es homocedástico, el tobit es inconsistente (muévase h).",
                      "Supone que el mismo mecanismo decide si se participa y cuánto.",
                      "Un cero por decisión y un cero por falta de registro no son lo mismo: lo que interesa cambia.",
                      "Calibración de los autores; la variación de los parámetros y la forma de h son ilustrativas."],
        evolucion="Si otra ecuación decide quién participa, es el modelo de selección (r22). El sí o no solo es el probit (r20); se estima "
                  "por máxima verosimilitud (r19).",
        fuentes=[_FIG, Fuente(726, "538", 562, "either heteroskedastic or nonnormal the MLE is inconsistent", "la debilidad del tobit"),
                 Fuente(726, "536", 560, "The censored normal regression model, or Tobit model, is one with censoring", "definición del modelo")],
        graficos=[FuenteGrafica("reproduce", _FIG, "Figure 16.1", "logaritmo del salario en el horizontal y medias condicionales de las horas en el vertical",
                                "la nube de 200 valores latentes y las tres medias: latente, censurada y truncada")],
    ),
    escenarios=[
        Escenario("mas_censura", "la constante baja a −3 200: más gente desea cero horas", {"b1": -3200.0},
                  "La mayoría queda en cero y la pendiente de MCO con datos censurados se aplana mucho; el tobit sigue cerca de 1 000.",
                  cadena=["↓β₁", "↑ probabilidad de censura", "↑ ceros a salarios bajos", "↓ pendiente de MCO"],
                  fuente=Fuente(726, "531", 555, "lead to inconsistent estimation of the slope parameter, since by vi")),
        Escenario("salario_alto", "se mide en un salario alto (ln w = 4,5)", {"lnw": 4.5},
                  "Casi nadie desea cero horas: las tres medias coinciden y el efecto marginal observable se acerca a β₂.",
                  cadena=["↑ln w", "↓ probabilidad de censura", "medias casi iguales", "efecto marginal → β₂"],
                  fuente=Fuente(726, "531", 555, "impact for high wages, since then few observations on")),
        Escenario("heterocedastico", "la dispersión crece con el salario (h = 0,8)", {"het": 0.8},
                  "El tobit, que supone varianza constante, ya no recupera 1 000 aunque la muestra sea grande: con censura, la forma de la varianza "
                  "entra en la media.",
                  cadena=["σ depende de ln w", "E[d] ≠ Φ(x′β/σ)", "ecuaciones de verosimilitud mal puestas", "tobit inconsistente"],
                  fuente=Fuente(726, "538", 562, "with heteroskedastic errors the estimator is inconsistent")),
    ],
    verificaciones=[
        Verificacion("medias (16.23) contra integración numérica", _v_medias),
        Verificacion("efectos marginales (16.25)", _v_efectos),
        Verificacion("el tobit recupera los parámetros", _v_tobit),
        Verificacion("MCO censurado → β₂·P(y* > 0)", _v_mco),
        Verificacion("inconsistencia del tobit con heterocedasticidad", _v_heterocedastico),
    ],
)
