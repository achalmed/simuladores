"""simuladores/estadistica/modelos/nivel_19/e217_confusion_puerta_trasera.py — confusión, intervención y paradoja de Simpson (sección XIX).

El ejemplo de Wasserman (sección 16.4): tratamiento X, resultado Y y sexo Z, con Z → X, Z → Y, X → Y.
  observar:   E(Y | X = x) = Σ_z E(Y | X = x, Z = z) P(Z = z | X = x)
  intervenir: E(Y | X := x) = Σ_z E(Y | X = x, Z = z) P(Z = z)          (se borra la flecha Z → X)
Reúne los temas e130 (correlación y causalidad), e216 (grafos causales), e217 y e224 (Simpson) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def conjunta(p):
    """P(X = x, Y = y, Z = z) como arreglo [x, y, z], de la factorización f(z) f(x|z) f(y|x, z)."""
    J = np.zeros((2, 2, 2))
    for z in (0, 1):
        fz = p["pz"] if z else 1 - p["pz"]
        for x in (0, 1):
            e = p["e1"] if z else p["e0"]
            fx = e if x else 1 - e
            q = (p["y1"] if z else p["y0"]) + x * (p["d1"] if z else p["d0"])
            J[x, 1, z], J[x, 0, z] = fz * fx * q, fz * fx * (1 - q)
    return J


def observar(J):
    """[P(Y = 1 | X = 0), P(Y = 1 | X = 1)]."""
    m = J.sum(2)
    return m[:, 1] / m.sum(1)


def por_grupo(J):
    """[x, z] → P(Y = 1 | X = x, Z = z)."""
    return J[:, 1, :] / J.sum(1)


def intervenir(J):
    """[P(Y = 1 | X := 0), P(Y = 1 | X := 1)]: la fórmula de ajuste (16.7)."""
    return por_grupo(J) @ J.sum((0, 1))


def _resultados(p):
    J = conjunta(p)
    o, a, g = observar(J), intervenir(J), por_grupo(J)
    return {"diferencia observada": float(o[1] - o[0]), "efecto causal (ajustado)": float(a[1] - a[0]), "efecto con Z = 1": float(g[1, 1] - g[0, 1]),
            "efecto con Z = 0": float(g[1, 0] - g[0, 0]), "sesgo de confusión": float((o[1] - o[0]) - (a[1] - a[0])),
            "P(Z = 1 | X = 1)": float(J[1, :, 1].sum() / J[1].sum()), "P(Z = 1 | X = 0)": float(J[0, :, 1].sum() / J[0].sum())}


def _curvas(p):
    J = conjunta(p)
    o, a, g, r = observar(J), intervenir(J), por_grupo(J), _resultados(p)
    x = np.array([0.0, 1.0])
    return {"lineas": {"$Z = 0$": (x, g[:, 0], config.VERDE), "$Z = 1$": (x, g[:, 1], config.DORADO),
                       "lo observado $P(Y=1|X=x)$": (x, o, config.ROJO), "al intervenir $P(Y=1|X:=x)$": (x, a, config.AZUL2)},
            "anotacion": (f"diferencia observada: {r['diferencia observada']:+.3f}\n"
                          f"efecto causal: {r['efecto causal (ajustado)']:+.3f}\n"
                          f"sesgo de confusión: {r['sesgo de confusión']:+.3f}")}


def _ecuaciones_calibradas(p):
    J = conjunta(p)
    g, o, a, r = por_grupo(J), observar(J), intervenir(J), _resultados(p)
    w, w1 = p["pz"], r["P(Z = 1 | X = 1)"]
    return [f"P(Y=1|X=1) = {g[1, 1]:.2f}\\,({w1:.3f}) + {g[1, 0]:.2f}\\,({1 - w1:.3f}) = {o[1]:.4f}",
            f"P(Y=1|X:=1) = {g[1, 1]:.2f}\\,({w:.2f}) + {g[1, 0]:.2f}\\,({1 - w:.2f}) = {a[1]:.4f}",
            f"P(Y=1|X=1) - P(Y=1|X=0) = {r['diferencia observada']:+.4f}",
            f"P(Y=1|X:=1) - P(Y=1|X:=0) = {r['efecto causal (ajustado)']:+.4f}"]


_P0 = {"pz": 0.5, "e1": 0.75, "e0": 0.25, "y0": 0.7, "y1": 0.3, "d0": 0.1, "d1": 0.1}


def _v_tabla():
    """La tabla de Wasserman, entrada a entrada, y sus tres diferencias: −0,1 en total y +0,1 en cada sexo."""
    J, r = conjunta(_P0), _resultados(_P0)
    t = np.array([[[.1125, .0875], [.2625, .0375]], [[.0250, .2250], [.1000, .1500]]])            # [x][y][z]
    ok = np.allclose(J, t, atol=1e-12) and np.allclose(J.sum(2), [[.20, .30], [.25, .25]])
    ok = ok and np.allclose([r["diferencia observada"], r["efecto con Z = 1"], r["efecto con Z = 0"]], [-0.1, 0.1, 0.1])
    return bool(ok), f"ocho probabilidades iguales a la tabla; diferencia observada {r['diferencia observada']:+.2f} y {r['efecto con Z = 1']:+.2f} en cada grupo"


def _v_simular_intervencion():
    """Simular el programa sin la línea de X (X := 1) y con ella: 400 000 casos, con probabilidades sin simetrías."""
    p = dict(_P0, pz=0.35, e1=0.8, e0=0.3, d1=-0.1, d0=0.15)
    J, g, n, peor = conjunta(p), np.random.default_rng(217), 400000, 0.0
    z = g.random(n) < p["pz"]
    for x in (0, 1):
        q = np.where(z, p["y1"] + x * p["d1"], p["y0"] + x * p["d0"])
        f = float(np.mean(g.random(n) < q))
        v = float(intervenir(J)[x])
        peor = max(peor, abs(f - v) / math.sqrt(v * (1 - v) / n))
    X = g.random(n) < np.where(z, p["e1"], p["e0"])
    Y = g.random(n) < np.where(z, p["y1"] + X * p["d1"], p["y0"] + X * p["d0"])
    for x in (0, 1):
        v, m = float(observar(J)[x]), int(np.sum(X == x))
        peor = max(peor, abs(float(Y[X == x].mean()) - v) / math.sqrt(v * (1 - v) / m))
    return peor < 4, f"observar e intervenir, simulados, quedan a {peor:.1f} errores estándar como mucho de la fórmula"


def _v_sin_paradoja():
    """Si el efecto es positivo en los dos grupos, el efecto causal lo es siempre; la diferencia observada, no (5000 modelos al azar)."""
    g, malos, simpson = np.random.default_rng(16), 0, 0
    for _ in range(5000):
        u = g.random(5)
        p = {"pz": 0.1 + 0.8 * u[0], "e1": 0.1 + 0.8 * u[1], "e0": 0.1 + 0.8 * u[2], "y0": 0.2 + 0.6 * u[3], "y1": 0.2 + 0.6 * u[4], "d0": 0.1, "d1": 0.05}
        r = _resultados(p)
        malos += r["efecto causal (ajustado)"] <= 0
        simpson += r["diferencia observada"] < 0
    return malos == 0 and simpson > 100, f"efecto causal positivo en los 5000; la diferencia observada fue negativa en {simpson}"


def _v_aleatorizar():
    """Si X no depende de Z (e1 = e0) o Z no afecta a Y, observar e intervenir dan lo mismo."""
    peor = 0.0
    for c in ({"e1": 0.4, "e0": 0.4}, {"y0": 0.5, "y1": 0.5}, {"e1": 0.6, "e0": 0.6, "d1": -0.2, "pz": 0.8}):
        J = conjunta(dict(_P0, **c))
        peor = max(peor, float(np.abs(observar(J) - intervenir(J)).max()))
    return peor < 1e-12, f"sin flecha Z → X o sin flecha Z → Y no hay sesgo (diferencia máxima {peor:.0e})"


def _v_ejercicio8():
    """Ejercicio 8 del capítulo 17: X ~ Bernoulli(1/2), Y y Z logísticas. P(Z=1|Y=1) y P(Z=1|Y:=1), por fórmula y por simulación."""
    s = lambda t: 1 / (1 + math.exp(-t))
    pasiva = sum(0.5 * s(4 * x - 2) * s(2 * (x + 1) - 2) for x in (0, 1)) / sum(0.5 * s(4 * x - 2) for x in (0, 1))
    activa = sum(0.5 * s(2 * (x + 1) - 2) for x in (0, 1))
    g, n = np.random.default_rng(178), 400000
    X = g.random(n) < 0.5
    Y = g.random(n) < np.where(X, s(2), s(-2))
    Z = g.random(n) < np.where(X, np.where(Y, s(2), s(0)), np.where(Y, s(0), s(-2)))
    Zi = g.random(n) < np.where(X, s(2), s(0))
    e1, e2 = float(Z[Y].mean()), float(Zi.mean())
    return abs(e1 - pasiva) < 4 * math.sqrt(0.25 / Y.sum()) and abs(e2 - activa) < 4 * math.sqrt(0.25 / n) and pasiva > activa + 0.1, \
        f"P(Z=1|Y=1) = {pasiva:.4f} (simulada {e1:.4f}) y P(Z=1|Y:=1) = {activa:.4f} (simulada {e2:.4f})"


def _v_gaussiano():
    """Ejercicio 9: con X no observada, E(Z|Y=y) = [β + αγ/(1 + α²)] y, pero E(Z|Y:=y) = βy; con β = 0 hay correlación sin causa."""
    g, n, a, b, c = np.random.default_rng(179), 400000, 1.0, 0.0, 2.0
    X = g.standard_normal(n)
    Y = a * X + g.standard_normal(n)
    Z = b * Y + c * X + g.standard_normal(n)
    obs = float(np.cov(Y, Z)[0, 1] / Y.var())
    Yr = a + g.standard_normal(n)                                   # Y aleatorizada
    Zr = b * Yr + c * X + g.standard_normal(n)
    ale = float(np.cov(Yr, Zr)[0, 1] / Yr.var())
    v = b + a * c / (1 + a * a)
    return abs(obs - v) < 0.012 and abs(ale - b) < 0.015, f"pendiente observada {obs:.3f} (fórmula {v:.3f}) con efecto causal 0; al aleatorizar, {ale:.3f}"


MODELO = Modelo(
    id="e217", nivel=19, nombre="Confusión: observar no es intervenir",
    xlabel="Tratamiento $x$ (0 = no, 1 = sí)", ylabel="Probabilidad de $Y = 1$",
    parametros=[
        Parametro("pz", _P0["pz"], 0.1, 0.9, 0.05, "Proporción con Z = 1", grupo="confusora", unidad="", definicion="parte de la población con Z = 1 (en la obra, los hombres)"),
        Parametro("e1", _P0["e1"], 0.05, 0.95, 0.05, "Se trata si Z = 1", grupo="confusora", unidad="", definicion="probabilidad de recibir el tratamiento cuando Z = 1"),
        Parametro("e0", _P0["e0"], 0.05, 0.95, 0.05, "Se trata si Z = 0", grupo="confusora", unidad="", definicion="probabilidad de recibir el tratamiento cuando Z = 0"),
        Parametro("y0", _P0["y0"], 0.2, 0.8, 0.05, "P(Y = 1) sin tratar, Z = 0", grupo="resultado", unidad="", definicion="probabilidad del buen resultado sin tratamiento en el grupo Z = 0"),
        Parametro("y1", _P0["y1"], 0.2, 0.8, 0.05, "P(Y = 1) sin tratar, Z = 1", grupo="resultado", unidad="", definicion="probabilidad del buen resultado sin tratamiento en el grupo Z = 1"),
        Parametro("d0", _P0["d0"], -0.2, 0.2, 0.05, "Efecto en Z = 0", grupo="resultado", unidad="", definicion="cuánto sube esa probabilidad con el tratamiento en el grupo Z = 0"),
        Parametro("d1", _P0["d1"], -0.2, 0.2, 0.05, "Efecto en Z = 1", grupo="resultado", unidad="", definicion="cuánto sube esa probabilidad con el tratamiento en el grupo Z = 1"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="A los tratados les va peor que a los no tratados; a los hombres tratados les va mejor, y a las mujeres tratadas, también. ¿Sirve el tratamiento?",
        contexto="Que dos variables vayan juntas no dice qué pasaría si se moviera una. Cuando una tercera variable decide a la vez quién se trata y cómo le va, hay un camino entre "
                 "tratamiento y resultado que entra por la puerta trasera.",
        autores="Ejemplo y exposición de Wasserman (2003), capítulos 16 y 17; la puerta trasera es de Pearl, citado por Adams.",
        supuestos=["Z es la única variable con flechas hacia X y hacia Y.", "Z se observa.", "En los dos grupos hay tratados y no tratados."],
        variables=[("X, Y, Z", "tratamiento, resultado y confusora"), ("P(Z)", "reparto de la confusora — exógeno"), ("P(X = 1|Z)", "quién se trata — exógeno"),
                   ("P(Y = 1|X = x)", "lo observado — endógeno"), ("P(Y = 1|X := x)", "lo que pasaría al intervenir — endógeno")],
        ecuaciones=[
            Ecuacion("\\alpha = E(Y|X=1) - E(Y|X=0)", "asociación", "lo que se ve al comparar tratados y no tratados",
                     Fuente(250, "255", 271, "Summary of the Counterfactual Model", "asociación"), "s. n.", relacion="literal"),
            Ecuacion("E(Y|X=x) = \\int E(Y|X=x,\\, Z=z)\\,dF_{Z|X}(z|x)", "lo observado", "cada grupo pesa según lo frecuente que es entre los que tienen X = x",
                     Fuente(250, "259", 275, "It is useful to compare equation", "lo observado"), "16.7 Remark", relacion="literal"),
            Ecuacion("\\theta(x) = \\int E(Y|X=x,\\, Z=z)\\,dF_Z(z)", "efecto ajustado", "cada grupo pesa según lo frecuente que es en la población: se cierra la puerta trasera",
                     Fuente(250, "257", 273, "then a consistent estimate of", "ajuste"), "(16.7)", relacion="literal", notacion="la obra imprime además un dz que sobra junto a dF_Z(z)"),
            Ecuacion("f^*(v) = \\frac{f(v)}{f(x|\\pi_X)}", "intervención en el grafo", "fijar X borra las flechas que llegan a X y quita su término de la distribución",
                     Fuente(250, "274", 290, "by removing all arrows pointing into", "intervención"), "s. n.", relacion="algebra",
                     pasos="la obra dice que f* se obtiene quitando el término f(x|π_X) de f(v), que es un producto de términos: quitarlo es dividir entre él"),
            Ecuacion("\\theta = E(C_1) - E(C_0) = \\sum_z \\left[P(Y=1|X=1,Z=z) - P(Y=1|X=0,Z=z)\\right] P(Z=z)", "efecto causal medio", "la media de los efectos de los grupos: no puede ser negativa si todos son positivos",
                     Fuente(250, "261", 277, "so treatment is beneﬁcial overall", "efecto medio"), "s. n.", relacion="algebra",
                     pasos="se resta (16.7) en x = 1 y en x = 0, con Z e Y binarias: la integral es una suma y la esperanza, una probabilidad")],
        derivacion=["f(x,y,z) = f(z)\\,f(x|z)\\,f(y|x,z)",
                    "\\text{al fijar } X := x: \\quad f^*(y,z) = f(z)\\,f(y|x,z)",
                    "P(Y=1|X:=x) = \\sum_z f(z)\\,P(Y=1|x,z)",
                    "P(Y=1|X=x) = \\sum_z f(z|x)\\,P(Y=1|x,z), \\qquad f(z|x) = \\frac{f(z)\\,f(x|z)}{f(x)}",
                    "f(x|z) = f(x) \\;\\text{ para todo } z \\quad \\Rightarrow \\quad P(Y=1|X=x) = P(Y=1|X:=x)"],
        intuicion="En la base los hombres se tratan tres veces más y les va peor con o sin tratamiento. Entre los tratados abundan los hombres, y por eso su media es baja. Al dar a cada sexo su "
                  "peso en la población, el efecto de 0,1 reaparece.",
        equilibrio="Si el tratamiento se sortea, la flecha de Z a X desaparece y lo observado es el efecto causal.",
        limitaciones=["Si la confusora no se observa, el efecto no se puede calcular con X e Y.", "El grafo correcto no sale de los datos: viene de lo que se sabe del problema.",
                      "Aunque se ajuste, puede quedar otra confusora que no se midió."],
        evolucion="Los resultados potenciales y el puntaje de propensión están en econometría (r33 y r34); la variable omitida en una regresión, en r06. La tercera variable en una "
                  "correlación, en e125.",
        fuentes=[Fuente(250, "260", 276, "The problem is with", "la paradoja"),
                 Fuente(250, "274", 290, "Active conditioning is used to answer a causal question like", "intervenir"),
                 Fuente(250, "275", 291, "a confounding variable Z is a variable with arrows into", "confusora"),
                 Fuente(669, "27", 58, "call this a backdoor relationship", "puerta trasera")],
        graficos=[FuenteGrafica("deriva", Fuente(250, "257", 273, "then a consistent estimate of", "ajuste"),
                                "(16.7)", "tratamiento en el horizontal y probabilidad de Y = 1 en el vertical",
                                "cuatro segmentos entre x = 0 y x = 1: P(Y = 1|x, z) de cada grupo, la observada y la ajustada, con las probabilidades de la tabla de la obra",
                                busqueda=[250, 669, 728, 11187])],
    ),
    escenarios=[
        Escenario("sorteo", "el tratamiento se sortea", {"e1": 0.5, "e0": 0.5},
                  "Al cortar la flecha de Z a X, los tratados y los no tratados se parecen: lo observado sube a +0,1, el efecto causal.",
                  cadena=["se asigna al azar", "X independiente de Z", "los grupos pesan igual en tratados y no tratados", "observado = causal"],
                  fuente=Fuente(250, "275", 291, "In a randomized study, the arrow between", "sorteo")),
        Escenario("sin_efecto", "un tratamiento que no hace nada", {"d0": 0.0, "d1": 0.0},
                  "El efecto causal es cero y, aun así, a los tratados les va peor en 0,2: toda la diferencia es confusión.",
                  cadena=["efecto nulo en cada grupo", "los tratados son sobre todo Z = 1", "a Z = 1 le va peor", "asociación sin causa"],
                  fuente=Fuente(250, "254", 270, "we cannot use the association", "asociación sin causa")),
        Escenario("mas_confusion", "casi solo se trata el grupo Z = 1", {"e1": 0.95, "e0": 0.05},
                  "Cuanto más decide Z quién se trata, más se parece la comparación a comparar grupos: la diferencia observada baja aún más y el efecto causal no se mueve.",
                  cadena=["↑ dependencia de X y Z", "tratados ≈ grupo Z = 1", "↑ sesgo de confusión", "efecto causal igual"],
                  fuente=Fuente(250, "257", 273, "because the potential", "estudio observacional")),
    ],
    verificaciones=[
        Verificacion("la tabla de la paradoja de Simpson", _v_tabla),
        Verificacion("simular la intervención", _v_simular_intervencion),
        Verificacion("el efecto causal no puede invertirse", _v_sin_paradoja),
        Verificacion("sin una de las flechas no hay sesgo", _v_aleatorizar),
        Verificacion("ejercicio 8: condicionar e intervenir", _v_ejercicio8),
        Verificacion("ejercicio 9: versión gaussiana", _v_gaussiano),
    ],
)
