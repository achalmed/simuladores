"""simuladores/estadistica/modelos/nivel_20/e229_ridge_lasso.py — regresión ridge, lasso y red elástica (sección XX).

Dos predictores de norma uno y correlación r; β̂ son los coeficientes de mínimos cuadrados y G = [[1, r], [r, 1]]:
  RSS(β) = RSS(β̂) + (β − β̂)ᵀ G (β − β̂)
  ridge: RSS + λ Σβ²      lasso: RSS + λ Σ|β|      red elástica: RSS + λ Σ[αβ² + (1 − α)|β|]
Con r = 0 es el caso sencillo de James, Witten, Hastie y Tibshirani: β^R = β̂/(1 + λ) y β^L = umbral blando de λ/2.
Reúne los temas e229 (ridge) y e230 (lasso y red elástica) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def umbral(v, t):
    """Umbral blando: sgn(v)·máx(|v| − t, 0)."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def ajustar(b1, b2, r, lam, alfa, vueltas=400):
    """Minimiza RSS + λ Σ[αβ² + (1 − α)|β|] por descenso por coordenadas."""
    g1, g2 = b1 + r * b2, r * b1 + b2                              # G·β̂
    u = v = 0.0
    t, d = lam * (1 - alfa) / 2, 1 + lam * alfa
    for _ in range(vueltas):
        un = g1 - r * v
        un = math.copysign(max(abs(un) - t, 0.0), un) / d
        vn = g2 - r * un
        vn = math.copysign(max(abs(vn) - t, 0.0), vn) / d
        if abs(un - u) + abs(vn - v) < 1e-15:
            u, v = un, vn
            break
        u, v = un, vn
    return u + 0.0, v + 0.0


def exceso(u, v, b1, b2, r):
    """RSS(β) − RSS(β̂)."""
    a, b = u - b1, v - b2
    return a * a + 2 * r * a * b + b * b


def penalizacion(u, v, alfa):
    return alfa * (u * u + v * v) + (1 - alfa) * (abs(u) + abs(v))


def _region(s, alfa, n=181):
    """Frontera de αΣβ² + (1 − α)Σ|β| ≤ s: en cada dirección, el radio que la alcanza."""
    th = np.linspace(0, 2 * np.pi, n)
    c, d = np.cos(th), np.sin(th)
    q = (1 - alfa) * (np.abs(c) + np.abs(d))
    rad = s / q if alfa < 1e-9 else (-q + np.sqrt(q * q + 4 * alfa * s)) / (2 * alfa)
    return rad * c, rad * d


def _elipse(k, b1, b2, r, n=121):
    """Puntos con RSS − RSS(β̂) = k."""
    th = np.linspace(0, 2 * np.pi, n)
    a, b = np.cos(th) * math.sqrt(k / (1 + r)), np.sin(th) * math.sqrt(k / (1 - r))       # ejes propios (1, 1) y (1, −1)
    return b1 + (a + b) / math.sqrt(2), b2 + (a - b) / math.sqrt(2)


def _leer(p):
    return p["b1"], p["b2"], p["r"], p["lam"], p["alfa"]


def _resultados(p):
    b1, b2, r, lam, alfa = _leer(p)
    R, L, E = ajustar(b1, b2, r, lam, 1.0), ajustar(b1, b2, r, lam, 0.0), ajustar(b1, b2, r, lam, alfa)
    return {"β₁ ridge": R[0], "β₂ ridge": R[1], "β₁ lasso": L[0], "β₂ lasso": L[1], "β₁ con la mezcla α": E[0], "β₂ con la mezcla α": E[1],
            "aumento de la RSS con la mezcla": exceso(*E, b1, b2, r), "presupuesto s que le corresponde": penalizacion(*E, alfa)}


def _curvas(p):
    b1, b2, r, lam, alfa = _leer(p)
    q = _resultados(p)
    if p["vista"] < 0.5:
        y = np.linspace(-1.6, 1.6, 321)
        return {"lineas": {"mínimos cuadrados": (y, y, config.GRIS), "ridge": (y, y / (1 + lam), config.AZUL2), "lasso": (y, umbral(y, lam / 2), config.ROJO)},
                "anotacion": f"λ = {lam:g}\nridge: se multiplica por {1 / (1 + lam):.3f}\nlasso: se quitan {lam / 2:g} y se corta en cero"}
    u, v = q["β₁ con la mezcla α"], q["β₂ con la mezcla α"]
    k = max(exceso(u, v, b1, b2, r), 1e-4)
    ex, ey = [], []
    for m in (0.1, 0.3, 0.6, 1.0):
        x, y = _elipse(m * k, b1, b2, r)
        ex += [x, [np.nan]]
        ey += [y, [np.nan]]
    s = max(q["presupuesto s que le corresponde"], 1e-4)
    return {"lineas": {"contornos de la RSS": (np.concatenate(ex), np.concatenate(ey), config.ROJO), "región permitida": (*_region(s, alfa), config.AZUL2)},
            "puntos": [(b1, b2, "$\\hat{\\beta}$"), (u, v, "penalizada")],
            "anotacion": f"λ = {lam:g},  α = {alfa:g}\npenalizada: ({u:.3f}, {v:.3f})"}


def _ecuaciones_calibradas(p):
    b1, b2, r, lam, alfa = _leer(p)
    q = _resultados(p)
    return [f"\\hat\\beta = ({b1:g},\\; {b2:g}), \\qquad r = {r:g}, \\qquad \\lambda = {lam:g}",
            f"\\hat\\beta^R = ({q['β₁ ridge']:.4f},\\; {q['β₂ ridge']:.4f}), \\qquad \\hat\\beta^L = ({q['β₁ lasso']:.4f},\\; {q['β₂ lasso']:.4f})",
            f"\\alpha = {alfa:g}: \\quad ({q['β₁ con la mezcla α']:.4f},\\; {q['β₂ con la mezcla α']:.4f})",
            f"r = 0: \\quad \\hat\\beta_j^R = y_j / {1 + lam:g}, \\qquad \\hat\\beta_j^L = sgn(y_j)\\,(|y_j| - {lam / 2:g})_+"]


_P0 = {"lam": 0.8, "b1": 0.9, "b2": 1.4, "r": -0.7, "alfa": 0.0, "vista": 0.0}


def _v_especial():
    """(6.14) y (6.15): con r = 0 el descenso por coordenadas da y/(1 + λ) y el umbral blando; y minimizando en una malla sale lo mismo."""
    peor, malla = 0.0, 0.0
    g = np.linspace(-3, 3, 60001)
    for lam in (0.2, 0.8, 2.5):
        for y in (-1.4, -0.3, 0.05, 0.9, 1.6):
            R, L = ajustar(y, 0.7, 0.0, lam, 1.0)[0], ajustar(y, 0.7, 0.0, lam, 0.0)[0]
            peor = max(peor, abs(R - y / (1 + lam)), abs(L - float(umbral(y, lam / 2))))
            malla = max(malla, abs(g[np.argmin((y - g) ** 2 + lam * g * g)] - R), abs(g[np.argmin((y - g) ** 2 + lam * np.abs(g))] - L))
    return peor < 1e-12 and malla < 1.1e-4, f"15 casos: fórmulas exactas (error {peor:.0e}) y mínimos de la malla a {malla:.0e}"


def _v_matriz():
    """(3.44): ridge = (XᵀX + λI)⁻¹Xᵀy, con una X de verdad de 30 filas y dos columnas de norma uno y correlación r."""
    g, peor = np.random.default_rng(229), 0.0
    for r in (-0.7, 0.0, 0.9):
        Q, _t = np.linalg.qr(g.standard_normal((30, 2)))
        X = Q @ np.array([[1.0, r], [0.0, math.sqrt(1 - r * r)]])
        y = X @ [0.6, 1.4] + 0.3 * g.standard_normal(30)
        b = np.linalg.solve(X.T @ X, X.T @ y)
        for lam in (0.1, 1.0, 5.0):
            R = np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ y)
            peor = max(peor, float(np.abs(R - ajustar(b[0], b[1], r, lam, 1.0)).max()))
            rss = lambda w: float(((y - X @ w) ** 2).sum())
            peor = max(peor, abs(rss(R) - rss(b) - exceso(R[0], R[1], b[0], b[1], r)))
    return peor < 1e-10, f"nueve ajustes con datos simulados: mismos coeficientes y misma RSS (error máximo {peor:.0e})"


def _v_optimo():
    """Ningún punto de una malla fina da menos RSS + λ·penalización, en cinco mezclas y tres correlaciones."""
    e, peor = np.linspace(-2.5, 2.5, 1001), 0.0
    U, V = np.meshgrid(e, e, indexing="ij")
    for r in (-0.8, 0.3, 0.9):
        for a in (0.0, 0.2, 0.5, 0.8, 1.0):
            u, v = ajustar(0.6, 1.4, r, 0.8, a)
            F_ = exceso(U, V, 0.6, 1.4, r) + 0.8 * (a * (U * U + V * V) + (1 - a) * (np.abs(U) + np.abs(V)))
            mio = exceso(u, v, 0.6, 1.4, r) + 0.8 * penalizacion(u, v, a)
            peor = max(peor, mio - float(F_.min()))
    return peor < 1e-9, f"15 problemas y un millón de puntos en cada uno: la mayor ventaja de la malla es {peor:.0e}"


def _v_restriccion():
    """(6.8) y (6.9): en la frontera de la región de presupuesto s, el punto de menor RSS es la estimación penalizada."""
    peor = 0.0
    for r, a in ((-0.7, 0.0), (-0.7, 1.0), (0.5, 0.2)):
        u, v = ajustar(0.6, 1.4, r, 0.8, a)
        x, y = _region(penalizacion(u, v, a), a, 200001)
        i = int(np.argmin(exceso(x, y, 0.6, 1.4, r)))
        peor = max(peor, math.hypot(x[i] - u, y[i] - v))
    return peor < 2e-3, f"tres regiones (rombo, círculo y red elástica): el primer contacto queda a {peor:.0e} de la estimación"


def _v_seleccion():
    """El lasso anula coeficientes; ridge no: sobre 2000 β̂ al azar, con la misma λ. Y al crecer λ la suma |β| del lasso no crece."""
    g = np.random.default_rng(68)
    B, r = g.uniform(-1.5, 1.5, (2000, 2)), g.uniform(-0.9, 0.9, 2000)
    cl = sum(min(abs(np.array(ajustar(b[0], b[1], t, 0.8, 0.0)))) == 0 for b, t in zip(B, r))
    cr = sum(min(abs(np.array(ajustar(b[0], b[1], t, 0.8, 1.0)))) < 1e-9 for b, t in zip(B, r))
    s = [sum(map(abs, ajustar(0.6, 1.4, -0.7, lam, 0.0))) for lam in np.linspace(0, 3, 31)]
    return cl > 400 and cr == 0 and all(a >= b - 1e-12 for a, b in zip(s, s[1:])), f"el lasso deja algún cero en {cl} de 2000; ridge, en {cr}"


def _v_bayes():
    """Ridge es la moda a posteriori con previa normal y lasso con previa de Laplace: se maximiza la posteriori en una malla."""
    e = np.linspace(-2, 2, 2001)
    U, V = np.meshgrid(e, e, indexing="ij")
    s2, lam, r = 0.5, 0.8, -0.7
    lv = -exceso(U, V, 0.6, 1.4, r) / (2 * s2)
    n = np.unravel_index(int(np.argmax(lv - (U ** 2 + V ** 2) / (2 * s2 / lam))), U.shape)
    l = np.unravel_index(int(np.argmax(lv - (np.abs(U) + np.abs(V)) * lam / (2 * s2))), U.shape)
    d = max(math.hypot(e[n[0]] - ajustar(0.6, 1.4, r, lam, 1.0)[0], e[n[1]] - ajustar(0.6, 1.4, r, lam, 1.0)[1]),
            math.hypot(e[l[0]] - ajustar(0.6, 1.4, r, lam, 0.0)[0], e[l[1]] - ajustar(0.6, 1.4, r, lam, 0.0)[1]))
    return d < 3e-3, f"modas de las dos posterioris a {d:.0e} de ridge y lasso"


MODELO = Modelo(
    id="e229", nivel=20, nombre="Encoger coeficientes: ridge, lasso y red elástica",
    xlabel="Coeficiente de mínimos cuadrados $y_j$ (o $\\beta_1$)", ylabel="Coeficiente estimado (o $\\beta_2$)",
    parametros=[
        Parametro("lam", _P0["lam"], 0.05, 3.0, 0.05, "Penalización λ", grupo="penalización", unidad="", definicion="cuánto cuesta que los coeficientes sean grandes"),
        Parametro("alfa", _P0["alfa"], 0, 1, 0.1, "Mezcla α (0 lasso, 1 ridge)", grupo="penalización", unidad="", definicion="parte cuadrática de la penalización: 0 es lasso, 1 es ridge y en medio, red elástica"),
        Parametro("b1", _P0["b1"], -1.5, 1.5, 0.1, "Coeficiente de mínimos cuadrados 1", grupo="datos", unidad="", definicion="primer coeficiente sin penalizar"),
        Parametro("b2", _P0["b2"], -1.5, 1.5, 0.1, "Coeficiente de mínimos cuadrados 2", grupo="datos", unidad="", definicion="segundo coeficiente sin penalizar"),
        Parametro("r", _P0["r"], -0.9, 0.9, 0.1, "Correlación de los predictores r", grupo="datos", unidad="", definicion="correlación entre los dos predictores"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 fórmulas, 1 regiones)", grupo="gráfico", unidad="",
                  definicion="con 0, cómo encoge cada método un coeficiente (predictores ortogonales); con 1, los contornos de la RSS y la región permitida"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se castiga que los coeficientes sean grandes, ¿se hacen todos más pequeños o algunos desaparecen?",
        contexto="Encoger los coeficientes hacia cero baja la varianza del ajuste a cambio de un poco de sesgo. Según la forma del castigo, el método solo encoge o además elige variables.",
        autores="Exposición de James, Witten, Hastie y Tibshirani (2023), sección 6.2; la red elástica es de Zou y Hastie (2005), según Hastie, Tibshirani y Friedman (2008).",
        supuestos=["Los dos predictores tienen norma uno.", "No hay término independiente.", "La penalización λ está dada."],
        variables=[("β̂", "coeficientes de mínimos cuadrados — exógenos"), ("λ, α", "penalización y mezcla — exógenas"), ("β^R, β^L", "estimaciones ridge y lasso — endógenas"), ("s", "presupuesto equivalente — endógeno")],
        ecuaciones=[
            Ecuacion("\\min_\\beta\\; RSS + \\lambda\\,\\sum_{j=1}^{p}\\beta_j^2", "ridge", "ajustar bien y no tener coeficientes grandes, a la vez",
                     Fuente(9795, "237", 248, "Ridge regression is very similar to least squares", "ridge"), "(6.5)", relacion="literal"),
            Ecuacion("\\min_\\beta\\; RSS + \\lambda\\,\\sum_{j=1}^{p}|\\beta_j|", "lasso", "cambia el cuadrado por el valor absoluto",
                     Fuente(9795, "242", 253, "the lasso and ridge regression have", "lasso"), "(6.7)", relacion="literal"),
            Ecuacion("\\min_\\beta\\; RSS \\quad \\text{con} \\quad \\sum_j|\\beta_j| \\leq s \\quad (\\text{lasso}) \\quad \\text{o} \\quad \\sum_j\\beta_j^2 \\leq s \\quad (\\text{ridge})", "con presupuesto", "la misma solución, dicha como un límite al tamaño de los coeficientes",
                     Fuente(9795, "243", 254, "for every value of", "presupuesto"), "(6.8)", relacion="literal", notacion="la del lasso es la (6.8) y la de ridge, la (6.9), en la misma página"),
            Ecuacion("\\hat\\beta_j^R = \\frac{y_j}{1+\\lambda}", "ridge con predictores ortogonales", "todos se encogen en la misma proporción",
                     Fuente(9795, "248", 259, "One can show that in this setting, the ridge regression esti", "ridge ortogonal"), "(6.14)", relacion="literal"),
            Ecuacion("\\hat\\beta_j^L = y_j - \\frac{\\lambda}{2} \\;(y_j > \\frac{\\lambda}{2}), \\quad y_j + \\frac{\\lambda}{2} \\;(y_j < -\\frac{\\lambda}{2}), \\quad 0 \\;(|y_j| \\leq \\frac{\\lambda}{2})", "lasso con predictores ortogonales",
                     "a todos se les quita lo mismo, y los pequeños quedan en cero",
                     Fuente(9795, "248", 259, "and the lasso estimates take the form", "lasso ortogonal"), "(6.15)", relacion="literal"),
            Ecuacion("\\hat\\beta^{ridge} = (X^{T}X + \\lambda\\,I)^{-1}\\,X^{T}y", "ridge en general", "sumar λ a la diagonal estabiliza la inversa",
                     Fuente(9796, "64", 83, "the choice of quadratic pe", "ridge general"), "(3.44)", relacion="literal"),
            Ecuacion("\\lambda\\,\\sum_{j=1}^{p}\\left(\\alpha\\,\\beta_j^2 + (1-\\alpha)\\,|\\beta_j|\\right)", "red elástica", "un término medio: elige variables como el lasso y encoge juntas las correlacionadas como ridge",
                     Fuente(9796, "73", 92, "a different compromise between ridge and lasso", "red elástica"), "(3.54)", relacion="literal")],
        derivacion=["RSS(\\beta) = RSS(\\hat\\beta) + (\\beta - \\hat\\beta)^{T}\\,X^{T}X\\,(\\beta - \\hat\\beta)",
                    "X^{T}X = I \\quad \\Rightarrow \\quad \\text{cada } \\beta_j \\text{ por separado:} \\quad (y_j - \\beta_j)^2 + \\lambda\\,\\beta_j^2",
                    "-2\\,(y_j - \\beta_j) + 2\\,\\lambda\\,\\beta_j = 0 \\quad \\Rightarrow \\quad \\beta_j = \\frac{y_j}{1+\\lambda}",
                    "\\text{lasso, con } \\beta_j > 0: \\quad -2\\,(y_j - \\beta_j) + \\lambda = 0 \\quad \\Rightarrow \\quad \\beta_j = y_j - \\frac{\\lambda}{2}",
                    "|y_j| \\leq \\frac{\\lambda}{2} \\quad \\Rightarrow \\quad \\beta_j = 0"],
        intuicion="Las elipses crecen desde β̂ hasta tocar la región permitida. El círculo no tiene esquinas y el contacto cae casi siempre fuera de los ejes; el rombo las tiene justo sobre los "
                  "ejes, y ahí un coeficiente vale cero.",
        equilibrio="λ = 0 da mínimos cuadrados y λ muy grande, todos los coeficientes cero. Ridge es la moda a posteriori con previa normal; lasso, con previa de Laplace.",
        limitaciones=["El valor de λ se elige por validación cruzada, que aquí no se hace.", "Las estimaciones tienen sesgo: los errores estándar corrientes no valen.",
                      "Depende de la escala de los predictores: hay que tipificarlos.", "Los coeficientes de partida son ilustrativos."],
        evolucion="El compromiso que se busca es el de e226; la validación cruzada que elige λ también está allí. La regresión bayesiana con previa normal, en econometría (r39); "
                  "la multicolinealidad, en r10.",
        fuentes=[Fuente(9795, "245", 256, "However, the lasso constraint has corners at each of the axes", "las esquinas"),
                 Fuente(9795, "248", 259, "the lasso shrinks each least squares coe", "dos formas de encoger"),
                 Fuente(9795, "250", 261, "double-exponential (Laplace) distribution with mean zero", "lectura bayesiana"),
                 Fuente(9796, "73", 92, "The elastic-net selects variables like", "red elástica")],
        graficos=[FuenteGrafica("reproduce", Fuente(9795, "248", 259, "The ridge regression and lasso coe", "cómo encoge cada uno"),
                                "FIGURE 6.10", "y_j en el horizontal y coeficiente estimado en el vertical", "los dos paneles en los mismos ejes: la recta de mínimos cuadrados, la de ridge y la quebrada del lasso"),
                  FuenteGrafica("reproduce", Fuente(9795, "245", 256, "Contours of the error and constraint functions for the lasso", "contornos y regiones"),
                                "FIGURE 6.7", "β₁ en el horizontal y β₂ en el vertical",
                                "los contornos de la RSS y la región permitida: el rombo del lasso (α = 0) o el círculo de ridge (α = 1); con α en medio, el contorno de la red elástica de la figura 3.13 de Hastie, Tibshirani y Friedman")],
    ),
    escenarios=[
        Escenario("lasso_regiones", "el rombo del lasso", {"vista": 1.0},
                  "La elipse toca el rombo en la esquina del eje vertical: β₁ queda en cero exacto y el modelo se queda con una variable.",
                  cadena=["presupuesto |β₁| + |β₂| ≤ s", "región con esquinas", "contacto en una esquina", "β₁ = 0"],
                  fuente=Fuente(9795, "245", 256, "the ellipse will often intersect the constraint region at an axis", "lasso")),
        Escenario("ridge_regiones", "el círculo de ridge", {"vista": 1.0, "alfa": 1.0},
                  "El círculo no tiene esquinas: el contacto cae fuera de los ejes y los dos coeficientes siguen vivos, encogidos.",
                  cadena=["presupuesto β₁² + β₂² ≤ s", "región redonda", "contacto fuera de los ejes", "ningún coeficiente es cero"],
                  fuente=Fuente(9795, "244", 255, "this intersection will not generally occur on", "ridge")),
        Escenario("red_elastica", "red elástica con α = 0,2", {"vista": 1.0, "alfa": 0.2},
                  "La región es un rombo de lados curvos: conserva las esquinas, así que también puede anular coeficientes.",
                  cadena=["mezcla de cuadrado y valor absoluto", "lados curvos y esquinas", "puede anular", "encoge juntas las correlacionadas"],
                  fuente=Fuente(9796, "73", 92, "visually very similar, the elastic-net has sharp", "red elástica")),
        Escenario("mas_penalizacion", "una penalización mayor (λ = 2)", {"lam": 2.0},
                  "Ridge divide entre 3; el lasso anula todo lo que no pase de 1 en valor absoluto.",
                  cadena=["↑λ", "ridge encoge más la pendiente", "↑ zona de ceros del lasso", "modelos más sencillos"],
                  fuente=Fuente(9795, "242", 253, "when the tuning parameter", "λ grande")),
    ],
    verificaciones=[
        Verificacion("el caso sencillo: (6.14) y (6.15)", _v_especial),
        Verificacion("ridge por la fórmula matricial", _v_matriz),
        Verificacion("óptimo en una malla", _v_optimo),
        Verificacion("penalizar o limitar es lo mismo", _v_restriccion),
        Verificacion("el lasso anula y ridge no", _v_seleccion),
        Verificacion("lectura bayesiana", _v_bayes),
    ],
)
