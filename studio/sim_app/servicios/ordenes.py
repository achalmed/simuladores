"""studio/sim_app/servicios/ordenes.py — las órdenes de la calculadora que dan números, funciones, listas o textos: álgebra, cálculo, matrices, listas, estadística, inferencia, azar, finanzas y números enteros.

Cada orden se registra con su forma en español (la que muestra la ayuda) y sus otros nombres, los de GeoGebra en español y en inglés. Las que
ligan una variable (`arbol=True`) reciben el árbol sin evaluar. Lo simbólico es de SymPy, con un tope de tiempo; las colas de las
distribuciones, de `probabilidad`. Límite: el azar se repite con la misma semilla de la hoja, para que mover un deslizador no lo cambie.
"""
from __future__ import annotations

import ast
import math
import statistics as st
from collections import Counter

import numpy as np
import sympy as sp

from sim_app.servicios import numerico as num
from sim_app.servicios import probabilidad as prob
from sim_app.servicios.lenguaje import T, VARIABLES, X, Y, Z, ErrorHoja, Objeto, a_matriz, analizar, cifra, de_matriz, es_matriz, orden, plano, simbolo

_F = sp.Float
_LIBRES = set(VARIABLES.values())


# --- ayudas ------------------------------------------------------------------------------------------------------
def _simb(trabajo, que: str):
    r = num.con_tope(trabajo)
    if r is None or (isinstance(r, sp.Basic) and r.has(sp.Integral, sp.Limit)):
        raise ErrorHoja(f"{que}: no hay una fórmula cerrada, o tarda demasiado")
    return r


def _nums(c, v) -> list[float]:
    if not isinstance(v, list) or not v:
        raise ErrorHoja("Aquí va una lista con números: {1, 2, 3}")
    return [c.n(q) for q in v]


def _xy(c, a, b=None):
    """Dos listas, o una lista de puntos, como arreglos."""
    if b is None:
        ps = [c.p(q) for q in a]
        return np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
    x, y = np.array(_nums(c, a)), np.array(_nums(c, b))
    if len(x) != len(y):
        raise ErrorHoja("Las dos listas deben tener el mismo largo")
    return x, y


def _var(e, n=None):
    """La variable de una expresión: la que se nombra, o x si aparece, o la única que hay."""
    if n is not None:
        if not isinstance(n, sp.Symbol):
            raise ErrorHoja("Aquí va el nombre de una variable")
        return n
    return next((v for v in (X, T, Y, Z) if v in e.free_symbols), X)


def _lado(v):
    return v.lhs - v.rhs if isinstance(v, sp.Eq) else v


def _nombres(nodo) -> list[str]:
    """Los nombres que lista un árbol: k, o {k, x, y}."""
    ns = nodo.elts if isinstance(nodo, (ast.Set, ast.Tuple)) else [nodo]
    if not all(isinstance(q, ast.Name) for q in ns):
        raise ErrorHoja("Aquí van los nombres de las incógnitas: x, o {x, y}")
    return [q.id for q in ns]


def _con_simbolos(c, nombres):
    return c.con(**{n: VARIABLES.get(n) or simbolo(n) for n in nombres}), [VARIABLES.get(n) or simbolo(n) for n in nombres]


def _punto_o_num(v):
    return tuple(v) if isinstance(v, (tuple, list, sp.Tuple)) else v


# --- cálculo -----------------------------------------------------------------------------------------------------
@orden("Derivada(f, x, 1)", "Derivative", "DerivadaN", "NDerivative")
def _derivada(c, f, v=None, k=None):
    if v is not None and not isinstance(v, sp.Symbol):
        v, k = None, v
    if isinstance(f, tuple):
        return tuple(sp.diff(q, T, c.ent(k) if k is not None else 1) for q in f)
    f = c.expr(f)
    return sp.diff(f, _var(f, v), min(c.ent(k) if k is not None else 1, 10))


@orden("DerivadaImplícita(x^2 + y^2 - 4)", "ImplicitDerivative")
def _implicita(c, f):
    e = _lado(f)
    return sp.simplify(-sp.diff(e, X) / sp.diff(e, Y))


@orden("DerivadaParamétrica((cos(t), sin(t)))", "ParametricDerivative")
def _parametrica(c, p):
    return (p[0], sp.simplify(sp.diff(p[1], T) / sp.diff(p[0], T)))


@orden("Integral(f, a, b)", "IntegralN", "NIntegral", "IntegralSimbólica", "IntegralSymbolic")
def _integral(c, f, a=None, b=None, d=None):
    if isinstance(a, sp.Symbol) and a in _LIBRES:
        v, a, b = a, b, d
    else:
        f = c.expr(f)
        v = _var(f)
    if a is None:
        return _simb(lambda: sp.integrate(f, v), "Integral")
    e = c.fijo(f).subs(v, X)
    return Objeto("area", expr=_F(num.area(e, c.n(a), c.n(b))["integral"]), datos={"f": e, "a": c.n(a), "b": c.n(b), "g": None})


@orden("IntegralEntre(f, g, a, b)", "IntegralBetween")
def _entre(c, f, g, a, b):
    f, g = c.fijo(f), c.fijo(g)
    return Objeto("area", expr=_F(num.area(f, c.n(a), c.n(b), g)["integral"]), datos={"f": f, "a": c.n(a), "b": c.n(b), "g": g})


def _sumas(nombre, uso, elegir, *otros):
    @orden(uso, *otros)
    def f(c, f, a, b, n):
        a, b, n = c.n(a), c.n(b), c.ent(n)
        if not 1 <= n <= 2000:
            raise ErrorHoja("El número de rectángulos va de 1 a 2 000")
        g, h = num.numerica(c.fijo(f), X), (b - a) / n
        cajas = []
        for i in range(n):
            x0 = a + i * h
            cajas.append((x0, x0 + h, elegir(g, x0, h)))
        total = sum((q[2] if not isinstance(q[2], tuple) else sum(q[2]) / 2) * h for q in cajas)
        return Objeto("rectangulos", expr=_F(total), datos={"cajas": cajas})


_malla = lambda g, x, h: g(np.linspace(x, x + h, 40))
_sumas("inferior", "SumaInferior(f, a, b, 10)", lambda g, x, h: float(np.nanmin(_malla(g, x, h))), "LowerSum")
_sumas("superior", "SumaSuperior(f, a, b, 10)", lambda g, x, h: float(np.nanmax(_malla(g, x, h))), "UpperSum")
_sumas("izquierda", "SumaIzquierda(f, a, b, 10)", lambda g, x, h: float(g(np.array([x]))[0]), "LeftSum")
_sumas("rect", "SumaRectángulos(f, a, b, 10)", lambda g, x, h: float(g(np.array([x + h / 2]))[0]), "RectangleSum")
_sumas("trapecio", "SumaTrapezoidal(f, a, b, 10)", lambda g, x, h: tuple(map(float, g(np.array([x, x + h])))), "TrapezoidalSum")


@orden("Límite(f, a)", "Limit")
def _limite(c, f, a, lado="+-"):
    r = _simb(lambda: sp.limit(f, _var(f), a, lado) if a not in (sp.oo, -sp.oo) else sp.limit(f, _var(f), a), "Límite")
    return r


orden("LímiteDerecha(f, a)", "LimitAbove")(lambda c, f, a: _limite(c, f, a, "+"))
orden("LímiteIzquierda(f, a)", "LimitBelow")(lambda c, f, a: _limite(c, f, a, "-"))


@orden("Taylor(f, 0, 3)", "TaylorSeries", "PolinomioTaylor", "TaylorPolynomial")
def _taylor(c, f, a, n):
    n = c.ent(n)
    if not 0 <= n <= 12:
        raise ErrorHoja("El orden de Taylor va de 0 a 12")
    v = _var(f)
    return sum((sp.diff(f, v, k).subs(v, a) * (v - a) ** k / sp.factorial(k) for k in range(n + 1)), sp.Integer(0))


@orden("ResuelveEDO(y - x, 0, 1)", "SolveODE", "ResuelveNEDO", "NSolveODE")
def _edo(c, f, x0=None, y0=None, *_mas):
    if x0 is None:
        g = sp.Function("g")
        r = _simb(lambda: sp.dsolve(sp.Eq(g(X).diff(X), f.subs(Y, g(X))), g(X)), "ResuelveEDO")
        r = r[0] if isinstance(r, list) else r
        return r.rhs.subs(sp.Symbol("C1"), sp.Integer(1))                  # la constante, en 1: con (x0, y0) sale la que pasa por el punto
    if isinstance(x0, tuple):
        x0, y0 = x0
    v = c.hoja.vista if c.hoja else (-10, 10, -7, 7)
    xs, ys = num.trayectoria(c.fijo(f), c.n(x0), c.n(y0), v[0], v[1])
    return Objeto("poligonal", datos={"v": list(zip(xs, ys))})


@orden("Laplace(f)")
def _laplace(c, f):
    t, s = sp.Symbol("t", positive=True), sp.Symbol("s", positive=True)
    return _simb(lambda: sp.laplace_transform(f.subs({X: t, T: t}), t, s, noconds=True), "Laplace").subs(s, X)


@orden("LaplaceInversa(F)", "InverseLaplace")
def _laplace_inv(c, f):
    t, s = sp.Symbol("t", positive=True), sp.Symbol("s", positive=True)
    return _simb(lambda: sp.inverse_laplace_transform(f.subs(X, s), s, t), "LaplaceInversa").subs(t, X)


@orden("Longitud(f, a, b)", "Length", "Largo")
def _longitud(c, o, a=None, b=None):
    if isinstance(o, list):
        return sp.Integer(len(o))
    if isinstance(o, str):
        return sp.Integer(len(o))
    if a is None:
        if isinstance(o, tuple):
            return sp.sqrt(sum((q**2 for q in o), sp.Integer(0)))
        return _F(c.n(o))
    d = sp.sqrt(1 + sp.diff(o, X) ** 2) if isinstance(o, sp.Expr) else sp.sqrt(sum(sp.diff(q, T) ** 2 for q in o)).subs(T, X)
    return _F(num.area(c.fijo(d), c.n(a), c.n(b))["integral"])


@orden("Curvatura(A, f)", "Curvature")
def _curvatura(c, p, f):
    x = p[0]
    return (sp.diff(f, X, 2) / (1 + sp.diff(f, X) ** 2) ** sp.Rational(3, 2)).subs(X, x)


@orden("Asíntota(f)", "Asymptote")
def _asintotas(c, f):
    f = c.fijo(f)
    salida = []
    d = _simb(lambda: sp.denom(sp.together(f)), "Asíntota")
    if d.has(X):
        for r in _simb(lambda: sp.solveset(d, X, sp.S.Reals), "Asíntota") if d.is_polynomial(X) else []:
            if sp.limit(sp.Abs(f), X, r) == sp.oo:
                salida.append(sp.Eq(X, r, evaluate=False))
    for lado in (sp.oo, -sp.oo):
        m = _simb(lambda: sp.limit(f / X, X, lado), "Asíntota")
        if m.is_finite:
            n = _simb(lambda: sp.limit(f - m * X, X, lado), "Asíntota")
            if n.is_finite and sp.simplify(f - m * X - n) != 0 and sp.Eq(Y, m * X + n, evaluate=False) not in salida:
                salida.append(sp.Eq(Y, m * X + n, evaluate=False))
    return salida


@orden("DiscontinuidadEvitable(f)", "RemovableDiscontinuity")
def _evitable(c, f):
    f = c.fijo(f)
    return [(r, sp.limit(f, X, r)) for r in sp.solveset(sp.denom(sp.together(f)), X, sp.S.Reals) if sp.limit(f, X, r).is_finite]


def _de_funcion(uso, que, *otros):
    @orden(uso, *otros)
    def f(c, f, a=None, b=None):
        v = c.hoja.vista if c.hoja else (-10, 10)
        e = c.fijo(c.expr(f))
        lim = (c.n(a), c.n(b)) if b is not None else (min(v[0], -50.0), max(v[1], 50.0)) if e.is_polynomial(X) else (v[0], v[1])
        ps = [(_F(p["x"]), _F(p["y"])) for p in que(e, *lim)]
        return ps[0] if len(ps) == 1 else ps


_de_funcion("Raíz(f)", num.raices, "Root", "Raíces", "Roots")
_de_funcion("Extremo(f)", num.extremos, "Extremum")
_de_funcion("PuntoInflexión(f)", num.inflexiones, "TurningPoint", "InflectionPoint")


# --- álgebra -----------------------------------------------------------------------------------------------------
def _sencilla(uso, f, *otros):
    @orden(uso, *otros)
    def g(c, e):
        if isinstance(e, list):
            return [g(c, q) for q in e]
        if isinstance(e, sp.Eq):
            return sp.Eq(g(c, e.lhs), g(c, e.rhs), evaluate=False)
        return _simb(lambda: f(c.expr(e)), uso.split("(")[0])


_sencilla("Simplifica(x^2/x)", sp.simplify, "Simplify")
_sencilla("Desarrolla((x + 1)^3)", sp.expand, "Expand")
_sencilla("FraccionesParciales(1/(x^2 - 1))", lambda e: sp.apart(e, _var(e)), "PartialFractions")
_sencilla("Numerador(f)", lambda e: sp.numer(sp.together(e)), "Numerator")
_sencilla("Denominador(f)", lambda e: sp.denom(sp.together(e)), "Denominator")
_sencilla("TrigSimplifica(f)", sp.trigsimp, "TrigSimplify")
_sencilla("TrigDesarrolla(f)", lambda e: sp.expand_trig(e), "TrigExpand")
_sencilla("TrigCombina(f)", lambda e: sp.trigsimp(sp.fu(e)), "TrigCombine")
_sencilla("Racionaliza(1/sqrt(2))", lambda e: sp.nsimplify(e, rational=True) if e.has(sp.Float) else sp.radsimp(e), "Rationalize")
_sencilla("FactorC(x^2 + 1)", lambda e: sp.factor(e, extension=sp.I), "CFactor", "FactorizaCI", "CIFactor")
_sencilla("FactorizaI(x^2 - 2)", lambda e: sp.prod([(_var(e) - r) ** m for r, m in sp.roots(e, _var(e)).items()]) * sp.LC(e, _var(e)), "IFactor")


@orden("Factoriza(x^2 - 1)", "Factor")
def _factor(c, e):
    e = c.expr(e)
    if e.is_Integer:
        return " · ".join(f"{b}" + (f"^{k}" if k > 1 else "") for b, k in sp.factorint(int(e)).items()) or str(e)
    return sp.factor(e)


@orden("CompletaCuadrado(x^2 + 4x)", "CompleteSquare")
def _cuadrado(c, e):
    a, b, k = sp.Poly(e, X).all_coeffs()
    return a * (X + b / (2 * a)) ** 2 + sp.nsimplify(k - b**2 / (4 * a))


@orden("Coeficientes(x^2 - 1)", "Coefficients")
def _coef(c, e):
    return list(sp.Poly(_lado(e), _var(_lado(e))).all_coeffs())


orden("Grado(x^3 + 1)", "Degree")(lambda c, e: sp.Integer(sp.degree(e, _var(e))))
orden("PrimerMiembro(x + 1 = 2)", "LeftSide")(lambda c, e: e.lhs)
orden("SegundoMiembro(x + 1 = 2)", "RightSide", "Lateral", "QuadricSide")(lambda c, e: e.rhs)
orden("ComúnDenominador(1/2, 1/3)", "CommonDenominator")(lambda c, a, b: sp.lcm(sp.denom(sp.together(a)), sp.denom(sp.together(b))))
orden("Inversa(f)", "Invert", "InversaN", "NInvert")(lambda c, f: _inversa(c, f))
orden("Sustituye(x^2, x, 3)", "Substitute")(lambda c, e, v, w: _lado(e).subs(v, w) if not isinstance(e, sp.Eq) else e.subs(v, w))
orden("Evalúa(1/2 + 1/3)", "Evaluate")(lambda c, e: sp.simplify(c.fijo(e)) if isinstance(e, sp.Expr) else e)
orden("EstáFactorizado(f)", "IsFactored")(lambda c, e: sp.factor(e) == e)
orden("EsCuadráticaCanónica((x - 1)^2 + 2)", "IsVertexForm")(lambda c, e: sp.degree(e, X) == 2 and not any(sp.degree(q, X) == 1 for q in sp.Add.make_args(e)))


def _inversa(c, f):
    if es_matriz(f):
        m = a_matriz(f)
        if m.det() == 0:
            raise ErrorHoja("Esa matriz no tiene inversa: su determinante es 0")
        return de_matriz(m.inv())
    y = sp.Dummy("y", real=True)
    r = _simb(lambda: sp.solve(sp.Eq(f, y), X), "Inversa")
    if not r:
        raise ErrorHoja("No encuentro la inversa de esa función")
    return sp.simplify(r[-1].subs(y, X))


@orden("ValorNumérico(pi, 5)", "Numeric")
def _numerico(c, e, k=None):
    if isinstance(e, list):
        return [_numerico(c, q, k) for q in e]
    return sp.N(c.fijo(e), c.ent(k)) if k is not None else sp.N(c.fijo(e))


@orden("Polinomio({(0, 1), (1, 3), (2, 7)})", "Polynomial")
def _polinomio(c, a, *mas):
    ps = a if isinstance(a, list) else [a, *mas]
    if len(ps) == 1 and isinstance(ps[0], sp.Expr):
        return sp.expand(ps[0])
    return sp.expand(sp.interpolate([(sp.nsimplify(p[0]), sp.nsimplify(p[1])) for p in ps], X))


_RESUELTOS: dict = {}                                     # lo ya resuelto: una hoja se relee al mover un deslizador


def _sin_formula(ecs, vs) -> bool:
    """¿El sistema de polinomios acaba en uno de grado mayor que 2 que no se factoriza? Entonces SymPy tardaría en balde."""
    if len(ecs) != len(vs) or not all(q.is_polynomial(*vs) and not q.free_symbols - set(vs) for q in ecs):
        return False
    g = num.con_tope(lambda: sp.groebner([sp.nsimplify(q) for q in ecs], *vs, order="lex"), 1.5)
    if g is None:
        return True
    return any(len(p.free_symbols) == 1 and any(sp.degree(f, *p.free_symbols) > 2 for f, _k in sp.factor_list(p)[1]) for p in g.exprs)


def _sistema(ecs, vs) -> list[tuple]:
    """Las soluciones reales de un sistema, con números: por su base de Groebner si es de polinomios; si no, Newton desde muchos puntos."""
    clave = ("n", tuple(map(sp.srepr, ecs)), tuple(vs))
    if clave not in _RESUELTOS:
        r = _triangular(ecs, vs) if all(q.is_polynomial(*vs) for q in ecs) else None
        _RESUELTOS[clave] = _newton(ecs, vs) if r is None else r
    return _RESUELTOS[clave]


def _triangular(ecs, vs):
    """Las soluciones reales de un sistema de polinomios, variable por variable desde la última; None si hay infinitas o tarda."""
    g = num.con_tope(lambda: sp.groebner([sp.nsimplify(q, rational=True) for q in ecs], *vs, order="lex"), 2.0)
    if g is None or not g.is_zero_dimensional:
        return None
    parciales = [{}]
    for i in range(len(vs) - 1, -1, -1):
        siguen, ps = [], [p for p in g.exprs if p.has(vs[i]) and not p.free_symbols & set(vs[:i])]
        for s in parciales:
            raices = None
            for p in ps:
                q = sp.Poly(p.subs(s), vs[i])
                k = q.all_coeffs()
                while k and abs(k[0]) < 1e-9:                  # un coeficiente que se anula en esta rama baja el grado
                    k = k[1:]
                if len(k) < 2:
                    continue
                r = [float(z.real) for z in np.roots([float(v) for v in k]) if abs(z.imag) < 1e-6 * (1 + abs(z))]
                raices = r if raices is None else [a for a in raices if any(abs(a - b) < 1e-5 * (1 + abs(a)) for b in r)]
            siguen += [{**s, vs[i]: r} for r in raices or []]
        parciales = siguen
    F, salida = sp.lambdify(vs, ecs, "math"), []
    for s in parciales:
        p = np.array([0.0 if abs(s[v]) < 1e-9 else s[v] for v in vs])
        if np.abs(F(*p)).max() < 1e-6 * (1 + np.abs(p).max() ** 2) and not any(np.allclose(p, q, atol=1e-6) for q in salida):
            salida.append(p)
    return [tuple(_F(float(q)) for q in p) for p in sorted(salida, key=lambda q: tuple(np.round(q, 9)))]


def _newton(ecs, vs) -> list[tuple]:
    F = sp.lambdify(vs, ecs, "math")
    J = sp.lambdify(vs, [[sp.diff(e, v) for v in vs] for e in ecs], "math")
    rng, halladas = np.random.default_rng(0), []
    for k in range(240):
        p = rng.uniform(-1, 1, len(vs)) * (2 if k % 3 == 0 else 6 if k % 3 == 1 else 20)
        try:
            for _ in range(60):
                d = np.linalg.lstsq(np.array(J(*p), float), np.array(F(*p), float), rcond=None)[0]
                p = p - d
                if np.abs(d).max() < 1e-13 * (1 + np.abs(p).max()):
                    break
            if np.abs(p).max() < 1e5 and np.abs(F(*p)).max() < 1e-9 * (1 + np.abs(p).max()) and np.linalg.matrix_rank(np.array(J(*p), float), 1e-9) == len(vs) and not any(np.allclose(p, q, atol=1e-6) for q in halladas):
                halladas.append(np.where(np.abs(p) < 1e-10, 0.0, p))
        except (ZeroDivisionError, OverflowError, ValueError, np.linalg.LinAlgError):
            continue
    return [tuple(_F(float(q)) for q in p) for p in sorted(halladas, key=lambda q: tuple(np.round(q, 9)))]


def _soluciones(c, nodos, reales=True, numerica=False):
    """Las soluciones de una ecuación o de un sistema; las incógnitas pueden ser letras que no existen en la hoja."""
    if len(nodos) > 1 and isinstance(nodos[1], (ast.Name, ast.Set, ast.Tuple)) and not (isinstance(nodos[1], ast.Name) and nodos[1].id in c.en):
        c2, vs = _con_simbolos(c, _nombres(nodos[1]))
    else:
        c2, vs = c, None
    e = c2.ver(nodos[0])
    ecs = [_lado(q) for q in (e if isinstance(e, list) else [e])]
    if any(isinstance(q, (bool, str, tuple)) for q in ecs):
        raise ErrorHoja("Aquí va una ecuación: x^2 = 4")
    if vs is None:
        libres = set().union(*[q.free_symbols for q in ecs]) & _LIBRES
        vs = [v for v in (X, Y, Z, T) if v in libres] or [X]
        if len(ecs) == 1 and not isinstance(e, list):
            vs = vs[:1]
    if numerica:
        ecs = [c.fijo(q) for q in ecs]
        if len(vs) == 1:
            v = c.hoja.vista if c.hoja else (-10, 10)
            return vs, [(_F(r),) for r in num.ceros(ecs[0].subs(vs[0], X), min(v[0], -100.0), max(v[1], 100.0))]
        return vs, _sistema(ecs, vs)
    dominio = {v: sp.Symbol(v.name) for v in vs} if not reales else {}
    ecs2, vs2 = [q.subs(dominio) for q in ecs], [dominio.get(v, v) for v in vs]
    clave = (tuple(map(sp.srepr, ecs2)), tuple(vs2))
    if clave not in _RESUELTOS:
        if len(_RESUELTOS) > 300:
            _RESUELTOS.clear()
        _RESUELTOS[clave] = None if len(vs) > 1 and _sin_formula(ecs2, vs2) else num.con_tope(lambda: sp.solve(ecs2, vs2, dict=True), 3.0)
    r = _RESUELTOS[clave]
    if r is None:                                              # sin fórmula: con números, si no queda ninguna letra suelta
        if not reales or set().union(*[c.fijo(q).free_symbols for q in ecs]) - set(vs):
            raise ErrorHoja("Resuelve: no hay una fórmula cerrada, o tarda demasiado")
        return _soluciones(c, nodos, numerica=True) if len(vs) == 1 else (vs, _sistema(ecs2 if not c.parametros() else [c.fijo(q) for q in ecs], vs))
    filas = []
    for s in r:
        t = tuple(s.get(v, v) for v in vs2)
        if reales and any(q.is_real is False or (q.is_number and abs(complex(q.evalf()).imag) > 1e-9) for q in t):
            continue
        filas.append(tuple(sp.re(q.evalf()) if reales and q.is_number and q.has(sp.I) else q for q in t))
    filas.sort(key=lambda t: [float(q) if q.is_number and q.is_real else 0.0 for q in t])
    return vs, filas


@orden("Resuelve(x^2 = 4)", "Solve", "Resolver", "ResuelveCúbica", "SolveCubic", "ResuelveCuártica", "SolveQuartic", "GraficaResuelve", "PlotSolve", arbol=True)
def _resuelve(c, *nodos):
    vs, filas = _soluciones(c, nodos)
    if not filas:
        return []
    ec = lambda t: [sp.Eq(v, q, evaluate=False) for v, q in zip(vs, t)]
    return [ec(t)[0] for t in filas] if len(vs) == 1 else ec(filas[0]) if len(filas) == 1 else [ec(t) for t in filas]


def _solo_valores(par):
    vs, filas = par
    return [t[0] if len(vs) == 1 else (tuple(t) if len(t) in (2, 3) else list(t)) for t in filas]


orden("Soluciones(x^2 = 4)", "Solutions", arbol=True)(lambda c, *n: _solo_valores(_soluciones(c, n)))
orden("SolucionesN(cos(x) = x)", "NSolutions", arbol=True)(lambda c, *n: _solo_valores(_soluciones(c, n[:2], numerica=True)))
orden("SolucionesC(x^2 = -1)", "CSolutions", arbol=True)(lambda c, *n: _solo_valores(_soluciones(c, n, reales=False)))


def _como_ecuaciones(par):
    vs, filas = par
    r = [[sp.Eq(v, q, evaluate=False) for v, q in zip(vs, t)] for t in filas]
    return [q[0] for q in r] if len(vs) == 1 else r


orden("ResoluciónN(cos(x) = x)", "NSolve", arbol=True)(lambda c, *n: _como_ecuaciones(_soluciones(c, n[:2], numerica=True)))
orden("ResoluciónC(x^2 = -1)", "CSolve", arbol=True)(lambda c, *n: _como_ecuaciones(_soluciones(c, n, reales=False)))
orden("RaízCompleja(x^2 + 1)", "ComplexRoot", arbol=True)(lambda c, *n: [(sp.re(q), sp.im(q)) for q in _solo_valores(_soluciones(c, n, reales=False))])


@orden("Eliminación({x + t = 1, y - t = 0}, {t})", "Eliminate", arbol=True)
def _elimina(c, sistema, vs):
    c2, quitar = _con_simbolos(c, _nombres(vs))
    ecs = [_lado(q) for q in c2.ver(sistema)]
    quedan = sorted(set().union(*[e.free_symbols for e in ecs]) - set(quitar), key=str)
    g = _simb(lambda: sp.groebner(ecs, *quitar, *quedan, order="lex"), "Eliminación")
    return [e for e in g.exprs if not e.free_symbols & set(quitar)]


def _grobner(uso, orden_, *otros):
    @orden(uso, *otros)
    def f(c, ecs):
        es = [_lado(q) for q in ecs]
        vs = sorted(set().union(*[e.free_symbols for e in es]), key=str)
        return list(_simb(lambda: sp.groebner(es, *vs, order=orden_), "Groebner").exprs)


_grobner("GroebnerLex({x + y = 1, x - y = 0})", "lex")
_grobner("GroebnerDegRevLex({x + y = 1, x - y = 0})", "grevlex")
_grobner("GroebnerLexDeg({x + y = 1, x - y = 0})", "grlex")


@orden("Maximiza(f, a, b)", "Maximize")
def _maximiza(c, f, a, b, signo=1):
    e, a, b = c.fijo(f), c.n(a), c.n(b)
    xs = [a, b, *[p["x"] for p in num.extremos(e, a, b)]]
    g = num.numerica(e, X)
    ys = g(np.array(xs))
    return _F(xs[int(np.nanargmax(signo * ys))])


orden("Minimiza(f, a, b)", "Minimize")(lambda c, f, a, b: _maximiza(c, f, a, b, -1))


# --- enteros -----------------------------------------------------------------------------------------------------
def _enteros(c, vs):
    return [c.ent(q) for q in (vs[0] if len(vs) == 1 and isinstance(vs[0], list) else vs)]


orden("MCD(12, 18)", "GCD")(lambda c, *v: sp.gcd(*v) if len(v) == 2 and any(q.free_symbols for q in v) else sp.Integer(math.gcd(*_enteros(c, v))))
orden("MCM(4, 6)", "LCM")(lambda c, *v: sp.lcm(*v) if len(v) == 2 and any(q.free_symbols for q in v) else sp.Integer(math.lcm(*_enteros(c, v))))
orden("MCDAmpliado(240, 46)", "ExtendedGCD")(lambda c, a, b: (lambda r: [sp.Integer(r[0]), sp.Integer(r[1]), sp.Integer(r[2])])(sp.gcdex(c.ent(a), c.ent(b))))
orden("Resto(17, 5)", "Mod")(lambda c, a, b: sp.rem(a, b, X) if (a.free_symbols | b.free_symbols) & {X} else c.fijo(a) - c.fijo(b) * sp.floor(c.fijo(a) / c.fijo(b)))
orden("Cociente(17, 5)", "Div")(lambda c, a, b: sp.quo(a, b, X) if (a.free_symbols | b.free_symbols) & {X} else sp.floor(c.fijo(a) / c.fijo(b)))
orden("División(x^2 - 1, x + 2)", "Division")(lambda c, a, b: list(sp.div(a, b, X)) if (a.free_symbols | b.free_symbols) & {X} else [sp.Integer(q) for q in divmod(c.ent(a), c.ent(b))])
orden("Divisores(28)", "Divisors")(lambda c, n: sp.Integer(sp.divisor_count(c.ent(n))))
orden("ListaDivisores(28)", "DivisorsList")(lambda c, n: [sp.Integer(q) for q in sp.divisors(c.ent(n))])
orden("SumaDivisores(28)", "DivisorsSum")(lambda c, n: sp.Integer(sum(sp.divisors(c.ent(n)))))
orden("FactoresPrimos(360)", "PrimeFactors")(lambda c, n: [sp.Integer(p) for p, k in sp.factorint(c.ent(n)).items() for _ in range(k)])
orden("Factores(x^2 - 1)", "Factors")(lambda c, e: [[sp.Integer(p), sp.Integer(k)] for p, k in sp.factorint(int(e)).items()] if e.is_Integer else [[p, sp.Integer(k)] for p, k in sp.factor_list(e)[1]])
orden("PrimoSiguiente(100)", "NextPrime")(lambda c, n: sp.Integer(sp.nextprime(c.ent(n))))
orden("PrimoAnterior(100)", "PreviousPrime")(lambda c, n: sp.Integer(sp.prevprime(c.ent(n))))
orden("EsPrimo(97)", "IsPrime")(lambda c, n: bool(sp.isprime(c.ent(n))))
orden("EsEntero(3)", "IsInteger")(lambda c, n: abs(c.n(n) - round(c.n(n))) < 1e-9)
orden("ExponenteModular(3, 100, 7)", "ModularExponent")(lambda c, a, b, m: sp.Integer(pow(c.ent(a), c.ent(b), c.ent(m))))
orden("NúmeroCombinatorio(5, 2)", "nCr", "BinomialCoefficient")(lambda c, n, k: sp.binomial(n, k))
orden("DesdeBase(\"FF\", 16)", "FromBase")(lambda c, s, b: sp.Integer(int(s, c.ent(b))))


@orden("ABase(255, 16)", "ToBase")
def _a_base(c, n, b):
    n, b, s = c.ent(n), c.ent(b), ""
    if not 2 <= b <= 36:
        raise ErrorHoja("La base va de 2 a 36")
    m = abs(n)
    while m:
        m, r = divmod(m, b)
        s = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[r] + s
    return ("-" if n < 0 else "") + (s or "0")


@orden("FracciónContinua(pi, 5)", "ContinuedFraction")
def _continua(c, v, k=None):
    r, x = [], c.fijo(v)
    for q in sp.continued_fraction_iterator(x):
        r.append(str(q))
        if len(r) >= (c.ent(k) if k is not None else 8):
            break
    return "[" + r[0] + ("; " + ", ".join(r[1:]) if len(r) > 1 else "") + "]"


# --- textos ------------------------------------------------------------------------------------------------------
def _fraccion(c, v):
    q = sp.nsimplify(c.fijo(v), rational=True, tolerance=1e-10)
    return q


orden("TextoFracción(0.75)", "FractionText")(lambda c, v: str(_fraccion(c, v)))
orden("NúmeroMixto(7/2)", "MixedNumber")(lambda c, v: (lambda q: f"{int(q)} {abs(q - int(q))}" if abs(q) > 1 and q.q > 1 else str(q))(_fraccion(c, v)))
orden("TextoIrracional(1.41421356)", "SurdText")(lambda c, v: str(sp.nsimplify(c.fijo(v), [sp.sqrt(2), sp.sqrt(3), sp.sqrt(5), sp.pi], tolerance=1e-7)))
orden("NotaciónCientífica(12345)", "ScientificText")(lambda c, v, k=None: (lambda s: f"{s[0]} · 10^{int(s[1])}")(f"{c.n(v):.{c.ent(k) - 1 if k is not None else 4}e}".split("e")))
orden("FórmulaTexto(f)", "LaTeX")(lambda c, v, *_: "$" + c.escribir(v, latex=True) + "$")
orden("Ordinal(3)")(lambda c, n: f"{c.ent(n)}.º")
orden("CódigoLetra(\"A\")", "LetterToUnicode")(lambda c, s: sp.Integer(ord(s[0])))
orden("LetraDeCódigo(65)", "UnicodeToLetter")(lambda c, n: chr(c.ent(n)))
orden("CódigoTexto(\"hola\")", "TextToUnicode")(lambda c, s: [sp.Integer(ord(q)) for q in s])
orden("TextoDeCódigo({72, 105})", "UnicodeToText")(lambda c, v: "".join(chr(c.ent(q)) for q in v))
orden("TextoANúmero(\"2/3\")", "ParseToNumber")(lambda c, s: c.expr(analizar(s)))
orden("TextoAFunción(\"x^2\")", "ParseToFunction")(lambda c, s: c.expr(analizar(s)))
orden("Separa(\"a,b\", \",\")", "Split")(lambda c, s, sep=" ": s.split(sep))
orden("ReemplazaTodo(\"hola\", \"o\", \"a\")", "ReplaceAll")(lambda c, s, a, b: s.replace(a, b))
orden("Nombre(A)", "Name", arbol=True)(lambda c, n: n.id)


@orden("TablaTexto({{1, 2}, {3, 4}})", "TableText")
def _tabla_texto(c, m, *mas):
    filas = m if m and isinstance(m[0], list) else [m]
    if mas and isinstance(mas[0], list):
        filas = [*filas, *[q for q in mas if isinstance(q, list)]]
        if any("v" in q for q in mas if isinstance(q, str)):
            filas = [list(f) for f in zip(*filas)]
    return Objeto("tabla", datos={"filas": [[c.escribir(q).replace("$", "") for q in f] for f in filas]})


# --- listas ------------------------------------------------------------------------------------------------------
@orden("Secuencia(k^2, k, 1, 5)", "Sequence", arbol=True)
def _secuencia(c, e, v=None, a=None, b=None, paso=None):
    if v is None or a is None:
        lo, hi = (1, c.ent(c.ver(e))) if v is None else (c.ent(c.ver(e)), c.ent(c.ver(v)))
        return [sp.Integer(q) for q in range(lo, hi + 1)][:5000]
    lo, hi = c.fijo(c.expr(a)), c.fijo(c.expr(b))
    h = c.fijo(c.expr(paso)) if paso is not None else sp.Integer(1)
    n = math.floor(float((hi - lo) / h) + 1e-9) + 1 if h != 0 else 0
    if n > 5000:
        raise ErrorHoja("La secuencia pasa de 5 000 elementos")
    k = _nombres(v)[0]
    return [c.con(**{k: lo + i * h}).ver(e) for i in range(max(0, n))]


def _i(c, v, n, k):
    k = c.ent(k)
    k = n + k + 1 if k < 0 else k
    if not 1 <= k <= n:
        raise ErrorHoja(f"La lista tiene {n} elementos y se pidió el {k}")
    return k - 1


@orden("Elemento({4, 5, 6}, 2)", "Element")
def _elemento(c, v, *ks):
    for k in ks:
        v = v[_i(c, v, len(v), k)] if isinstance(v, (list, str)) else v if _i(c, v, 1, k) == 0 else v       # el único punto de un corte es su elemento 1
    return v


orden("Primero({4, 5, 6})", "First")(lambda c, v, n=None: v[:c.ent(n) if n is not None else 1])
orden("Último({4, 5, 6})", "Last")(lambda c, v, n=None: v[-(c.ent(n) if n is not None else 1):])
orden("Extrae({4, 5, 6}, 1, 2)", "Take")(lambda c, v, a, b=None: v[c.ent(a) - 1:c.ent(b) if b is not None else None])
orden("Añade({1, 2}, 3)", "Append")(lambda c, a, b: [*a, b] if isinstance(a, list) else [a, *b])
orden("Encadena({1}, {2})", "Join")(lambda c, *v: [q for l in (v[0] if len(v) == 1 else v) for q in (l if isinstance(l, list) else [l])])
orden("Intercala(9, {1, 2}, 2)", "Insert")(lambda c, q, v, i: (lambda k: [*v[:k], *(q if isinstance(q, list) else [q]), *v[k:]])(c.ent(i) - 1))
orden("Invierte({1, 2, 3})", "Reverse")(lambda c, v: v[::-1])
orden("Aplana({1, {2, 3}})", "Flatten")(lambda c, v: [r for q in v for r in (_plana(q))])
orden("Unión({1, 2}, {2, 3})", "Union")(lambda c, a, b: _unicos(c, [*a, *b]))
orden("Intersección({1, 2}, {2, 3})", "Intersection")(lambda c, a, b: [q for q in _unicos(c, a) if any(c.iguales(q, r) for r in b)])
orden("Elimina({1, 2, 3}, {2})", "Remove")(lambda c, a, b: _resta(c, a, b))
orden("EliminaIndefinidos({1, si(1 > 2, 3)})", "RemoveUndefined")(lambda c, v: [q for q in v if q is not sp.nan and q != sp.nan])
orden("ÍndiceDe(5, {4, 5, 6})", "IndexOf")(lambda c, q, v: next((sp.Integer(i + 1) for i, r in enumerate(v) if (r == q if isinstance(q, str) else c.iguales(q, r))), sp.nan))
orden("Producto({1, 2, 3})", "Product")(lambda c, v: sp.prod(v))
orden("ListaPuntos({{1, 2}, {3, 4}})", "PointList")(lambda c, v: [tuple(q) for q in v])
orden("ListaRaíces({1, 2})", "RootList")(lambda c, v: [(q, sp.Integer(0)) for q in v])
orden("EstáDefinido(A)", "Defined")(lambda c, v: v is not sp.nan)
orden("Columna(A1)", "Column", arbol=True)(lambda c, n: sp.Integer(sum((ord(q) - 64) * 26**i for i, q in enumerate(reversed("".join(filter(str.isalpha, n.id)))))))
orden("Fila(A1)", "Row", arbol=True)(lambda c, n: sp.Integer(int("".join(filter(str.isdigit, n.id)))))


def _plana(q):
    return [r for s in q for r in _plana(s)] if isinstance(q, list) else [q]


def _unicos(c, v):
    r = []
    for q in v:
        if not any(c.iguales(q, s) for s in r):
            r.append(q)
    return r


def _resta(c, a, b):
    a = list(a)
    for q in b:
        i = next((i for i, r in enumerate(a) if c.iguales(q, r)), None)
        if i is not None:
            a.pop(i)
    return a


@orden("Único({2, 1, 2})", "Unique")
def _unico(c, v):
    u = _unicos(c, v)
    return sorted(u, key=c.n) if all(isinstance(q, sp.Expr) for q in u) else u


@orden("Ordena({3, 1, 2})", "Sort")
def _ordena(c, v, claves=None):
    if claves is not None:
        return [q for _k, _i, q in sorted((c.n(k), i, q) for i, (k, q) in enumerate(zip(claves, v)))]
    return sorted(v) if v and isinstance(v[0], str) else sorted(v, key=lambda q: c.p(q) if isinstance(q, tuple) else c.n(q))


@orden("OrdinalAjustado({3, 1, 3})", "TiedRank")
def _rangos(c, v):
    x = _nums(c, v)
    return [sp.Rational(2 * sum(q < p for q in x) + sum(q == p for q in x) + 1, 2) for p in x]


orden("ListaOrdinal({3, 1, 2})", "OrdinalRank")(lambda c, v: (lambda x: [sp.Integer(1 + sum((q, j) < (p, i) for j, q in enumerate(x))) for i, p in enumerate(x)])(_nums(c, v)))


def _con_condicion(c, nodos):
    """(lista, función que dice si un elemento cumple): CuentaSi(x < 3, lista) o CuentaSi(cond, k, lista)."""
    k = _nombres(nodos[1])[0] if len(nodos) == 3 else "x"
    v = c.ver(nodos[-1])
    if not isinstance(v, list):
        raise ErrorHoja("Aquí va una lista")
    return v, lambda q: c.cierto(c.con(**{k: q}).ver(nodos[0]))


orden("CuentaSi(x > 2, {1, 2, 3})", "CountIf", arbol=True)(lambda c, *n: (lambda v, f: sp.Integer(sum(map(f, v))))(*_con_condicion(c, n)))
orden("ConservaSi(x > 2, {1, 2, 3})", "KeepIf", arbol=True)(lambda c, *n: (lambda v, f: [q for q in v if f(q)])(*_con_condicion(c, n)))


@orden("Zip(a + b, a, {1, 2}, b, {3, 4})", "ComponeListas", arbol=True)
def _zip(c, e, *pares):
    ks = [_nombres(q)[0] for q in pares[::2]]
    return [c.con(**dict(zip(ks, fila))).ver(e) for fila in zip(*[c.ver(q) for q in pares[1::2]])]


@orden("ListaIteración(x/2 + 1, 1, 5)", "IterationList", arbol=True)
def _iteracion(c, e, *r):
    if isinstance(r[0], ast.Name) and len(r) == 3:
        k, ini, n = _nombres(r[0])[0], c.ver(r[1]), c.ver(r[2])
        ini = ini[0] if isinstance(ini, list) else ini
    else:
        k, ini, n = "x", c.ver(r[0]), c.ver(r[1])
    n = c.ent(n)
    if not 0 <= n <= 1000:
        raise ErrorHoja("La iteración va de 0 a 1 000 pasos")
    v = [ini]
    for _ in range(n):
        q = c.con(**{k: v[-1]}).ver(e)
        v.append(q if isinstance(q, tuple) else sp.nsimplify(q) if q.is_Rational else _F(c.n(q)) if q.is_number else q)
    return v


orden("Iteración(x/2 + 1, 1, 5)", "Iteration", arbol=True)(lambda c, *n: _iteracion(c, *n)[-1])


@orden("Suma({1, 2, 3})", "Sum", arbol=True)
def _suma(c, e, *r):
    if len(r) == 3:                                            # Suma(expresión, k, desde, hasta)
        c2, (k,) = _con_simbolos(c, _nombres(r[0]))
        f, a, b = c2.expr(e), c.expr(r[1]), c.expr(r[2])
        return _simb(lambda: sp.simplify(sp.summation(f, (k, a, b))), "Suma")
    v = c.ver(e)
    v = v[:c.ent(c.ver(r[0]))] if r else v
    if v and isinstance(v[0], str):
        return "".join(map(c.escribir, v))
    t = v[0] if v else sp.Integer(0)
    for q in v[1:]:
        t = c.operar(ast.Add(), t, q)
    return t


# --- matrices ----------------------------------------------------------------------------------------------------
orden("Determinante({{1, 2}, {3, 4}})", "Determinant")(lambda c, m: sp.simplify(a_matriz(m).det()))
orden("Traspone({{1, 2}, {3, 4}})", "Transpose")(lambda c, m: de_matriz(a_matriz(m).T))
orden("RangoMatriz({{1, 2}, {2, 4}})", "MatrixRank")(lambda c, m: sp.Integer(a_matriz(m).rank()))
orden("Identidad(3)", "Identity")(lambda c, n: de_matriz(sp.eye(c.ent(n))))
orden("EscalonadaReducida({{1, 2, 3}, {4, 5, 6}})", "ReducedRowEchelonForm")(lambda c, m: de_matriz(a_matriz(m).rref()[0]))
orden("Dimensión({{1, 2}, {3, 4}})", "Dimension")(lambda c, v: [sp.Integer(len(v)), sp.Integer(len(v[0]))] if es_matriz(v) else sp.Integer(len(v)))
orden("ValoresPropios({{2, 0}, {0, 3}})", "Eigenvalues")(lambda c, m: [q for q, k in _simb(lambda: a_matriz(m).eigenvals(), "ValoresPropios").items() for _ in range(k)])
orden("VectoresPropios({{2, 0}, {0, 3}})", "Eigenvectors")(lambda c, m: de_matriz(sp.Matrix.hstack(*[v for _q, _k, vs in _simb(lambda: a_matriz(m).eigenvects(), "VectoresPropios") for v in vs])))
orden("PolinomioCaracterístico({{1, 2}, {3, 4}})", "CharacteristicPolynomial")(lambda c, m: a_matriz(m).charpoly(X).as_expr())
orden("DescomposiciónLU({{1, 2}, {3, 4}})", "LUDecomposition")(lambda c, m: [de_matriz(q) for q in a_matriz(m).LUdecomposition()[:2]])
orden("DescomposiciónQR({{1, 2}, {3, 4}})", "QRDecomposition")(lambda c, m: [de_matriz(q) for q in a_matriz(m).QRdecomposition()])
orden("DiagonalizaciónJordan({{1, 2}, {3, 4}})", "JordanDiagonalization")(lambda c, m: [de_matriz(q) for q in _simb(lambda: a_matriz(m).jordan_form(), "Jordan")])
orden("DVS({{1, 2}, {3, 4}})", "SVD")(lambda c, m: (lambda u, s, v: [de_matriz(sp.Matrix(q.round(12).tolist())) for q in (u, np.diag(s), v.T)])(*np.linalg.svd(np.array(a_matriz(m).evalf().tolist(), float), full_matrices=False)))
orden("ProductoEscalar((1, 2), (3, 4))", "Dot")(lambda c, a, b: sum((p * q for p, q in zip(a, b)), sp.Integer(0)))


@orden("PolinomioMínimo({{1, 2}, {3, 4}})", "MinimalPolynomial")
def _minimo(c, m):
    m = a_matriz(m)
    p = m.charpoly(X).as_expr()
    for f, k in sp.factor_list(p)[1]:
        for _ in range(k - 1):
            q = sp.quo(p, f, X)
            v = sp.zeros(m.rows)
            for a in sp.Poly(q, X).all_coeffs():
                v = v * m + a * sp.eye(m.rows)
            if v.expand().is_zero_matrix:
                p = q
    return p


@orden("ProductoVectorial((1, 0, 0), (0, 1, 0))", "Cross")
def _cruz(c, a, b):
    if len(a) == 2:
        return a[0] * b[1] - a[1] * b[0]
    return tuple(sp.Matrix(a).cross(sp.Matrix(b)))


# --- estadística -------------------------------------------------------------------------------------------------
def _datos(uso, f, *otros):
    @orden(uso, *otros)
    def g(c, v, *pesos):
        if isinstance(v, (sp.Expr, tuple)):
            v, pesos = [v, *pesos], ()
        if v and isinstance(v[0], tuple):
            ps = [c.p(q) for q in v]
            return tuple(_F(f([p[i] for p in ps])) for i in (0, 1))
        x = _nums(c, v)
        if pesos and isinstance(pesos[0], list):
            x = [q for q, k in zip(x, pesos[0]) for _ in range(c.ent(k))]
        r = f(x)
        return [_F(q) for q in r] if isinstance(r, list) else sp.nsimplify(r) if float(r).is_integer() else _F(r)


def _cuartil(x, q):
    """Los cuartiles de GeoGebra: la mediana de cada mitad, sin el dato central."""
    x, n = sorted(x), len(x)
    m = x[:n // 2] if q == 1 else x[(n + 1) // 2:]
    return st.median(m or x)


_datos("Media({1, 2, 3})", st.fmean, "Mean", "Promedio")
_datos("Mediana({1, 2, 3})", st.median, "Median")
_datos("Moda({1, 2, 2})", lambda x: [q for q in st.multimode(x)] if max(Counter(x).values()) > 1 else [], "Mode")
_datos("DE({1, 2, 3})", st.pstdev, "SD", "stdevp")
_datos("DEmuestral({1, 2, 3})", st.stdev, "SampleSD", "stdev")
_datos("Varianza({1, 2, 3})", st.pvariance, "Variance")
_datos("VarianzaMuestral({1, 2, 3})", st.variance, "SampleVariance")
_datos("Cuartil1({1, 2, 3, 4})", lambda x: _cuartil(x, 1), "Q1")
_datos("Cuartil3({1, 2, 3, 4})", lambda x: _cuartil(x, 3), "Q3")
_datos("MediaGeométrica({1, 2, 4})", st.geometric_mean, "GeometricMean")
_datos("MediaArmónica({1, 2, 4})", st.harmonic_mean, "HarmonicMean")
_datos("MediaCuadrática({1, 2, 4})", lambda x: math.sqrt(st.fmean([q * q for q in x])), "RootMeanSquare")
_datos("DM({1, 2, 6})", lambda x: st.fmean([abs(q - st.fmean(x)) for q in x]), "MAD")
_datos("SigmaXX({1, 2, 3})", lambda x: sum(q * q for q in x))
_datos("Asimetría({1, 2, 6})", lambda x: st.fmean([((q - st.fmean(x)) / st.pstdev(x)) ** 3 for q in x]), "Skewness")
_datos("Curtosis({1, 2, 6})", lambda x: st.fmean([((q - st.fmean(x)) / st.pstdev(x)) ** 4 for q in x]) - 3, "Kurtosis")
orden("Percentil({1, 2, 3, 4}, 0.9)", "Percentile")(lambda c, v, p: _F(np.percentile(_nums(c, v), 100 * c.n(p))))


@orden("Máximo({1, 5, 3})", "Max")
def _max(c, *v, f=max):
    if len(v) >= 3 and isinstance(v[0], sp.Expr) and v[0].free_symbols & {X}:
        ps = num.extremos(c.fijo(v[0]), c.n(v[1]), c.n(v[2]))
        ps = [p for p in ps if p["que"] == ("máximo" if f is max else "mínimo")]
        if not ps:
            raise ErrorHoja("No hay ese extremo en el intervalo")
        return (_F(ps[0]["x"]), _F(ps[0]["y"]))
    q = v[0] if len(v) == 1 and isinstance(v[0], list) else list(v)
    if any(isinstance(e, sp.Expr) and e.free_symbols & _LIBRES for e in q):
        return (sp.Max if f is max else sp.Min)(*q)
    return f(q, key=c.n)


orden("Mínimo({1, 5, 3})", "Min")(lambda c, *v: _max(c, *v, f=min))
orden("CoeficienteCorrelación({1, 2, 3}, {2, 4, 5})", "PMCC", "CorrelationCoefficient")(lambda c, a, b=None: _F(np.corrcoef(*_xy(c, a, b))[0, 1]))
orden("Covarianza({1, 2, 3}, {2, 4, 5})", "Covariance")(lambda c, a, b=None: _F(np.cov(*_xy(c, a, b), bias=True)[0, 1]))
orden("Spearman({1, 2, 3}, {2, 4, 5})")(lambda c, a, b=None: _F(np.corrcoef(*[[float(q) for q in _rangos(c, [_F(p) for p in v])] for v in _xy(c, a, b)])[0, 1]))
_par = lambda uso, f, *o: orden(uso, *o)(lambda c, a, b=None: _F(f(*_xy(c, a, b))))
_par("MediaX({(1, 2), (3, 4)})", lambda x, y: x.mean(), "MeanX")
_par("MediaY({(1, 2), (3, 4)})", lambda x, y: y.mean(), "MeanY")
_par("DEx({(1, 2), (3, 4)})", lambda x, y: x.std(), "SDX")
_par("DEy({(1, 2), (3, 4)})", lambda x, y: y.std(), "SDY")
_par("DExMuestral({(1, 2), (3, 4)})", lambda x, y: x.std(ddof=1), "SampleSDX")
_par("DEyMuestral({(1, 2), (3, 4)})", lambda x, y: y.std(ddof=1), "SampleSDY")
_par("SigmaXY({(1, 2), (3, 4)})", lambda x, y: (x * y).sum())
_par("SigmaYY({(1, 2), (3, 4)})", lambda x, y: (y * y).sum())
_par("Sxx({(1, 2), (3, 4)})", lambda x, y: ((x - x.mean()) ** 2).sum())
_par("Sxy({(1, 2), (3, 4)})", lambda x, y: ((x - x.mean()) * (y - y.mean())).sum())
_par("Syy({(1, 2), (3, 4)})", lambda x, y: ((y - y.mean()) ** 2).sum())


@orden("Frecuencia({1, 1, 2})", "Frequency")
def _frecuencia(c, a, b=None):
    if b is None:
        return [sp.Integer(sum(c.iguales(q, r) for r in a)) for q in _unico(c, a)]
    cortes, x = _nums(c, a), _nums(c, b)
    return [sp.Integer(sum(p <= q < s or (s == cortes[-1] and q == s) for q in x)) for p, s in zip(cortes, cortes[1:])]


orden("Clases({1, 2, 3, 9}, 4)", "Classes")(lambda c, v, n: (lambda x, k: [_F(min(x) + i * (max(x) - min(x)) / k) for i in range(k + 1)])(_nums(c, v), c.ent(n)))


@orden("TablaFrecuencias({1, 1, 2})", "FrequencyTable")
def _tabla_frec(c, v):
    u = _unico(c, v)
    return Objeto("tabla", datos={"filas": [["valor", "frecuencia"], *[[c.escribir(q), str(n)] for q, n in zip(u, _frecuencia(c, v))]]})


@orden("TablaContingencia({\"a\", \"b\", \"a\"}, {\"x\", \"y\", \"y\"})", "ContingencyTable")
def _contingencia(c, a, b):
    a, b = [c.escribir(q) for q in a], [c.escribir(q) for q in b]
    fs, cs, k = sorted(set(a)), sorted(set(b)), Counter(zip(a, b))
    return Objeto("tabla", datos={"filas": [["", *cs, "total"], *[[f, *[str(k[f, q]) for q in cs], str(sum(k[f, q] for q in cs))] for f in fs],
                                            ["total", *[str(sum(k[f, q] for f in fs)) for q in cs], str(len(a))]]})


@orden("DiagramaTalloHojas({12, 15, 21})", "StemPlot")
def _tallo(c, v):
    x = sorted(round(q) for q in _nums(c, v))
    g = {}
    for q in x:
        g.setdefault(q // 10, []).append(str(q % 10))
    return Objeto("tabla", datos={"filas": [["tallo", "hojas"], *[[str(k), " ".join(h)] for k, h in g.items()]]})


# --- curvas ajustadas ---------------------------------------------------------------------------------------------
def _lm(f, p, x, y, vueltas=400):
    """Mínimos cuadrados no lineales (Levenberg-Marquardt) con derivadas numéricas."""
    p, lam = np.array(p, float), 1e-2
    sse = lambda q: float(((y - f(x, *q)) ** 2).sum())
    s = sse(p)
    for _ in range(vueltas):
        J = np.empty((len(x), len(p)))
        for j in range(len(p)):
            h = 1e-6 * max(1e-3, abs(p[j]))
            q = p.copy()
            q[j] += h
            J[:, j] = (f(x, *q) - f(x, *p)) / h
        A, g = J.T @ J, J.T @ (y - f(x, *p))
        q = p + np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
        s2 = sse(q)
        if s2 < s:
            hecho = s - s2 < 1e-14 * max(s, 1e-30)
            p, s, lam = q, s2, lam / 5
            if hecho:
                break
        else:
            lam *= 4
            if lam > 1e12:
                break
    return p


def _ajuste(uso, f, *otros):
    @orden(uso, *otros)
    def g(c, v, *r):
        x, y = _xy(c, v, r[0]) if r and isinstance(r[0], list) and r[0] and isinstance(v[0], sp.Expr) else _xy(c, v)
        with np.errstate(all="ignore"):
            return f(c, x, y, *r)


def _polinomica(c, x, y, k):
    k = c.ent(k)
    if not 1 <= k < len(set(x)):
        raise ErrorHoja(f"El grado va de 1 a {len(set(x)) - 1} con esos puntos")
    return sum((_F(q) * X ** (k - i) for i, q in enumerate(np.polyfit(x, y, k))), sp.Integer(0))


def _log(c, x, y):
    if (x <= 0).any():
        raise ErrorHoja("Los x deben ser positivos")
    b, a = np.polyfit(np.log(x), y, 1)
    return _F(a) + _F(b) * sp.log(X)


def _exponencial(c, x, y, base=False):
    if (y <= 0).any():
        raise ErrorHoja("Los y deben ser positivos")
    b, a = np.polyfit(x, np.log(y), 1)
    return _F(math.exp(a)) * (_F(math.exp(b)) ** X if base else sp.exp(_F(b) * X))


def _potencia(c, x, y):
    if (x <= 0).any() or (y <= 0).any():
        raise ErrorHoja("Los x y los y deben ser positivos")
    b, a = np.polyfit(np.log(x), np.log(y), 1)
    return _F(math.exp(a)) * X ** _F(b)


def _logistico(c, x, y):
    s = 1 if y[np.argmax(x)] >= y[np.argmin(x)] else -1
    a, b, k = _lm(lambda u, a, b, k: a / (1 + b * np.exp(-k * u)), [y.max() * 1.05, math.exp(s * 4 * np.median(x) / np.ptp(x)), s * 4 / np.ptp(x)], x, y)
    return _F(a) / (1 + _F(b) * sp.exp(-_F(k) * X))


def _seno(c, x, y):
    o, m = np.argsort(x), np.linspace(x.min(), x.max(), 256)
    w = 2 * np.pi * (int(np.argmax(np.abs(np.fft.rfft(np.interp(m, x[o], y[o]) - y.mean()))[1:])) + 1) / np.ptp(x)
    a, b, w, d = _lm(lambda u, a, b, w, d: a + b * np.sin(w * u + d), [y.mean(), np.ptp(y) / 2, w, 0.0], x, y)
    return _F(a) + _F(b) * sp.sin(_F(w) * X + _F(d))


_ajuste("AjusteLineal({(1, 2), (2, 3), (3, 5)})", lambda c, x, y, *r: _polinomica(c, x, y, sp.Integer(1)), "FitLineY", "FitLine")
_ajuste("AjustePolinómico({(1, 2), (2, 3), (3, 5)}, 2)", lambda c, x, y, *r: _polinomica(c, x, y, r[-1]), "FitPoly")
_ajuste("AjusteLog({(1, 2), (2, 3), (3, 5)})", lambda c, x, y, *r: _log(c, x, y), "FitLog")
_ajuste("AjusteExp({(1, 2), (2, 3), (3, 5)})", lambda c, x, y, *r: _exponencial(c, x, y), "FitExp")
_ajuste("AjusteBaseExp({(1, 2), (2, 3), (3, 5)})", lambda c, x, y, *r: _exponencial(c, x, y, True), "FitGrowth")
_ajuste("AjustePotencia({(1, 2), (2, 3), (3, 5)})", lambda c, x, y, *r: _potencia(c, x, y), "FitPow")
_ajuste("AjusteLogístico({(1, 1), (2, 3), (3, 7), (4, 9)})", lambda c, x, y, *r: _logistico(c, x, y), "FitLogistic")
_ajuste("AjusteSeno({(0, 0), (1, 1), (2, 0), (3, -1), (4, 0)})", lambda c, x, y, *r: _seno(c, x, y), "FitSin")


@orden("AjusteRectaX({(1, 2), (2, 3), (3, 5)})", "FitLineX")
def _recta_x(c, v):
    x, y = _xy(c, v)
    b, a = np.polyfit(y, x, 1)
    return (X - _F(a)) / _F(b)


@orden("Ajusta({(1, 2), (2, 3), (3, 5)}, {1, x})", "Fit")
def _fit(c, v, fs):
    x, y = _xy(c, v)
    if isinstance(fs, list):
        A = np.column_stack([num.numerica(c.fijo(f), X)(x) for f in fs])
        return sum((_F(b) * f for b, f in zip(np.linalg.lstsq(A, y, rcond=None)[0], fs)), sp.Integer(0))
    ps = [p for p in c.parametros() if p in fs.free_symbols]                 # los parámetros de la hoja son la partida
    f = sp.lambdify([X, *ps], fs, "numpy")
    r = _lm(lambda u, *q: np.broadcast_to(f(u, *q), u.shape), [float(c.parametros()[p]) for p in ps], x, y)
    return fs.subs({p: _F(q) for p, q in zip(ps, r)})


_residuos = lambda c, v, f: (lambda x, y: y - num.numerica(c.fijo(f), X)(x))(*_xy(c, v))
orden("SumaErroresCuadrados({(1, 2), (2, 3)}, x + 1)", "SumSquaredErrors")(lambda c, v, f: _F((_residuos(c, v, f) ** 2).sum()))
orden("RCuadrado({(1, 2), (2, 3), (3, 5)}, x + 1)", "RSquare")(lambda c, v, f: _F(1 - (_residuos(c, v, f) ** 2).sum() / ((lambda y: ((y - y.mean()) ** 2).sum())(_xy(c, v)[1]))))
orden("DiagramaResidual({(1, 2), (2, 3), (3, 5)}, x + 1)", "ResidualPlot")(lambda c, v, f: [(_F(a), _F(b)) for a, b in zip(_xy(c, v)[0], _residuos(c, v, f))])


@orden("Spline({(0, 0), (1, 1), (2, 0)})")
def _spline(c, v, *_):
    x, y = _xy(c, v)
    return sp.interpolating_spline(3 if len(x) > 3 else len(x) - 1, X, [sp.nsimplify(q) for q in x], [sp.nsimplify(q) for q in y])


# --- inferencia ---------------------------------------------------------------------------------------------------
def _cola(z, cola, acum):
    """El p de un estadístico según la hipótesis alternativa («<», «>» o «≠»)."""
    F = acum(z)
    return F if cola == "<" else 1 - F if cola == ">" else 2 * min(F, 1 - F)


_z = lambda z: prob.acumulada("normal", z, [0, 1])
_t = lambda gl: lambda t: prob.acumulada("t", t, [gl])
_CUALES = {"<": "<", ">": ">", "!=": "≠", "≠": "≠", "<>": "≠"}


def _resumen(c, v):
    """(n, media, desviación) de una lista, o de media, desviación y n sueltos."""
    if isinstance(v[0], list):
        x = _nums(c, v[0])
        return (len(x), st.fmean(x), st.stdev(x)), list(v[1:])
    return (c.ent(v[2]), c.n(v[0]), c.n(v[1])), list(v[3:])


def _prueba(p, z):
    return [_F(p), _F(z)]


@orden("TestMediaT({1, 2, 3}, 2, \"≠\")", "TTest")
def _ttest(c, *v):
    (n, m, s), (mu, cola) = _resumen(c, v)
    t = (m - c.n(mu)) / (s / math.sqrt(n))
    return _prueba(_cola(t, _CUALES[cola], _t(n - 1)), t)


@orden("TestMediaZ({1, 2, 3}, 1, 2, \"≠\")", "ZMeanTest")
def _ztest(c, a, s, mu, cola, *r):
    if r:
        n, m, mu, cola = c.ent(mu), c.n(a), cola, r[0]
    else:
        n, m = len(a), st.fmean(_nums(c, a))
    z = (m - c.n(mu)) / (c.n(s) / math.sqrt(n))
    return _prueba(_cola(z, _CUALES[cola], _z), z)


def _dos(c, v):
    a, r = _resumen(c, v)
    b, r = _resumen(c, r)
    return a, b, r


def _welch(a, b, juntas):
    (n1, m1, s1), (n2, m2, s2) = a, b
    if juntas:
        gl = n1 + n2 - 2
        return m1 - m2, math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / gl * (1 / n1 + 1 / n2)), gl
    u, w = s1**2 / n1, s2**2 / n2
    return m1 - m2, math.sqrt(u + w), (u + w) ** 2 / (u**2 / (n1 - 1) + w**2 / (n2 - 1))


@orden("TestMediasT({1, 2, 3}, {2, 3, 5}, \"≠\", false)", "TTest2")
def _ttest2(c, *v):
    a, b, r = _dos(c, v)
    d, ee, gl = _welch(a, b, len(r) > 1 and c.cierto(r[1]))
    return _prueba(_cola(d / ee, _CUALES[r[0]], _t(gl)), d / ee)


orden("TestApareadasT({1, 2, 3}, {2, 3, 5}, \"≠\")", "TTestPaired")(lambda c, a, b, cola: _ttest(c, [_F(p - q) for p, q in zip(_nums(c, a), _nums(c, b))], sp.Integer(0), cola))


@orden("TestProporciónZ(0.6, 100, 0.5, \"≠\")", "ZProportionTest")
def _zprop(c, p, n, p0, cola):
    p, n, p0 = c.n(p), c.n(n), c.n(p0)
    z = (p - p0) / math.sqrt(p0 * (1 - p0) / n)
    return _prueba(_cola(z, _CUALES[cola], _z), z)


@orden("TestProporcionesZ(0.6, 100, 0.5, 90, \"≠\")", "ZProportion2Test")
def _zprop2(c, p1, n1, p2, n2, cola):
    p1, n1, p2, n2 = map(c.n, (p1, n1, p2, n2))
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    z = (p1 - p2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return _prueba(_cola(z, _CUALES[cola], _z), z)


@orden("TestMediasZ({1, 2, 3}, 1, {2, 3, 5}, 1, \"≠\")", "ZMean2Test")
def _zmeans(c, a, s1, b, s2, cola):
    x, y = _nums(c, a), _nums(c, b)
    z = (st.fmean(x) - st.fmean(y)) / math.sqrt(c.n(s1) ** 2 / len(x) + c.n(s2) ** 2 / len(y))
    return _prueba(_cola(z, _CUALES[cola], _z), z)


_ic = lambda m, h: [_F(m - h), _F(m + h)]
_qz = lambda conf: prob.cuantil("normal", (1 + conf) / 2, [0, 1])
_qt = lambda conf, gl: prob.cuantil("t", (1 + conf) / 2, [gl])
orden("IntervaloMediaT({1, 2, 3}, 0.95)", "TMeanEstimate")(lambda c, *v: (lambda r: _ic(r[0][1], _qt(c.n(r[1][0]), r[0][0] - 1) * r[0][2] / math.sqrt(r[0][0])))(_resumen(c, v)))
orden("IntervaloMediasT({1, 2, 3}, {2, 3, 5}, 0.95, false)", "TMean2Estimate")(
    lambda c, *v: (lambda a, b, r: (lambda d, ee, gl: _ic(d, _qt(c.n(r[0]), gl) * ee))(*_welch(a, b, len(r) > 1 and c.cierto(r[1]))))(*_dos(c, v)))
orden("IntervaloMediaZ({1, 2, 3}, 1, 0.95)", "ZMeanEstimate")(lambda c, a, s, conf, *r: _ic(c.n(a), _qz(c.n(r[0])) * c.n(s) / math.sqrt(c.n(conf))) if r else _ic(st.fmean(_nums(c, a)), _qz(c.n(conf)) * c.n(s) / math.sqrt(len(a))))
orden("IntervaloMediasZ({1, 2, 3}, {2, 3, 5}, 1, 1, 0.95)", "ZMean2Estimate")(
    lambda c, a, b, s1, s2, conf: _ic(st.fmean(_nums(c, a)) - st.fmean(_nums(c, b)), _qz(c.n(conf)) * math.sqrt(c.n(s1) ** 2 / len(a) + c.n(s2) ** 2 / len(b))))
orden("IntervaloProporciónZ(0.6, 100, 0.95)", "ZProportionEstimate")(lambda c, p, n, conf: _ic(c.n(p), _qz(c.n(conf)) * math.sqrt(c.n(p) * (1 - c.n(p)) / c.n(n))))
orden("IntervaloProporcionesZ(0.6, 100, 0.5, 90, 0.95)", "ZProportion2Estimate")(
    lambda c, p, n, q, m, conf: _ic(c.n(p) - c.n(q), _qz(c.n(conf)) * math.sqrt(c.n(p) * (1 - c.n(p)) / c.n(n) + c.n(q) * (1 - c.n(q)) / c.n(m))))


@orden("ANOVA({1, 2, 3}, {2, 3, 5}, {4, 5, 6})")
def _anova(c, *v):
    gs = [_nums(c, q) for q in v]
    n, k, m = sum(map(len, gs)), len(gs), st.fmean([q for g in gs for q in g])
    entre = sum(len(g) * (st.fmean(g) - m) ** 2 for g in gs) / (k - 1)
    dentro = sum((q - st.fmean(g)) ** 2 for g in gs for q in g) / (n - k)
    return _prueba(1 - prob.acumulada("f", entre / dentro, [k - 1, n - k]), entre / dentro)


@orden("TestChiCuadrado({{10, 20}, {20, 10}})", "ChiSquaredTest")
def _ji(c, o, e=None):
    m = np.array([[c.n(q) for q in f] for f in o]) if es_matriz(o) else np.array(_nums(c, o))
    if e is not None:
        esp = np.array([[c.n(q) for q in f] for f in e]) if es_matriz(e) else np.array(_nums(c, e))
        gl = (m.shape[0] - 1) * (m.shape[1] - 1) if m.ndim == 2 else m.size - 1
    else:
        esp, gl = np.outer(m.sum(1), m.sum(0)) / m.sum(), (m.shape[0] - 1) * (m.shape[1] - 1)
    x = float(((m - esp) ** 2 / esp).sum())
    return _prueba(1 - prob.acumulada("ji2", x, [gl]), x)


# --- distribuciones como órdenes: Normal(μ, σ, x) da P(X ≤ x); sin x, la función acumulada en la malla -------------
def _distribucion(uso, ident, *otros, inversa=()):
    k = len(prob.D[ident][1])

    @orden(uso, *otros)
    def f(c, *v):
        ps = [c.n(q) for q in v[:k]]
        ps = [int(q) if p["entero"] and q == int(q) else q for p, q in zip(prob.D[ident][1], ps)]
        if prob.validar(ident, ps):
            raise ErrorHoja(prob.validar(ident, ps))
        r = list(v[k:])
        if not r or (isinstance(r[0], sp.Symbol) and r[0] == X) or isinstance(r[0], bool):
            acum = bool(r) and isinstance(r[-1], bool) and r[-1]
            return Objeto("distribucion", datos={"id": ident, "valores": ps, "acumulada": acum})
        x = c.n(r[0])
        if prob.D[ident][2]:
            return _F(prob.acumulada(ident, x, ps) if len(r) > 1 and c.cierto(r[1]) else prob.densidad(ident, x, ps))
        return _F(prob.densidad(ident, x, ps) if len(r) > 1 and not c.cierto(r[1]) else prob.acumulada(ident, x, ps))
    if inversa:
        orden(inversa[0], *inversa[1:])(lambda c, *v: _F(prob.cuantil(ident, c.n(v[k]), [c.ent(q) if p["entero"] else c.n(q) for p, q in zip(prob.D[ident][1], v)])))


_distribucion("Normal(0, 1, 1.96)", "normal", inversa=("NormalInversa(0, 1, 0.975)", "InverseNormal"))
_distribucion("DistribuciónT(10, 2)", "t", "TDistribution", inversa=("DistribuciónTInversa(10, 0.975)", "InverseTDistribution"))
_distribucion("ChiCuadrado(5, 3)", "ji2", "ChiSquared", inversa=("ChiCuadradoInversa(5, 0.95)", "InverseChiSquared"))
_distribucion("DistribuciónF(3, 30, 2)", "f", "FDistribution", inversa=("DistribuciónFInversa(3, 30, 0.95)", "InverseFDistribution"))
_distribucion("Exponencial(1, 2)", "exponencial", "Exponential", inversa=("ExponencialInversa(1, 0.5)", "InverseExponential"))
_distribucion("Uniforme(0, 1, 0.5)", "uniforme", "Uniform")
_distribucion("Gamma(2, 1, 3)", "gamma", inversa=("GammaInversa(2, 1, 0.5)", "InverseGamma"))
_distribucion("LogNormal(0, 1, 2)", "lognormal", inversa=("LogNormalInversa(0, 1, 0.5)", "InverseLogNormal"))
_distribucion("Weibull(2, 1, 1)", "weibull", inversa=("WeibullInversa(2, 1, 0.5)", "InverseWeibull"))
_distribucion("Logística(0, 1, 1)", "logistica", "Logistic", inversa=("LogísticaInversa(0, 1, 0.5)", "InverseLogistic"))
_distribucion("DistribuciónBinomial(20, 0.4, 8, true)", "binomial", "BinomialDist", "Binomial", inversa=("BinomialInversa(20, 0.4, 0.5)", "InverseBinomial"))
_distribucion("Poisson(4, 3, true)", "poisson", inversa=("PoissonInversa(4, 0.5)", "InversePoisson"))
_distribucion("Hipergeométrica(50, 20, 10, 4, true)", "hipergeometrica", "HyperGeometric", inversa=("HipergeométricaInversa(50, 20, 10, 0.5)", "InverseHyperGeometric"))
orden("Bernoulli(0.3, 1)")(lambda c, p, k=sp.Integer(1): p if c.cierto(k if isinstance(k, bool) else c.ent(k) == 1) else 1 - p)
orden("Cauchy(0, 1, 2)")(lambda c, m, s, x: sp.Rational(1, 2) + sp.atan((x - m) / s) / sp.pi)
orden("CauchyInversa(0, 1, 0.75)", "InverseCauchy")(lambda c, m, s, p: m + s * sp.tan(sp.pi * (p - sp.Rational(1, 2))))
orden("Triangular(0, 10, 5, 4)")(lambda c, a, b, m, x: sp.Piecewise((0, x < a), ((x - a) ** 2 / ((b - a) * (m - a)), x < m), (1 - (b - x) ** 2 / ((b - a) * (b - m)), x < b), (1, True)))
orden("Erlang(2, 1, 3)")(lambda c, k, r, x: 1 - sum((sp.exp(-r * x) * (r * x) ** i / sp.factorial(i) for i in range(c.ent(k))), sp.Integer(0)))
orden("Pascal(3, 0.5, 2, true)")(lambda c, n, p, k, ac=False: (lambda g: sum((g(i) for i in range(c.ent(k) + 1)), sp.Integer(0)) if ac else g(c.ent(k)))(lambda i: sp.binomial(c.ent(n) + i - 1, i) * p**n * (1 - p) ** i))
orden("Zipf(10, 1, 3, false)")(lambda c, n, s, k, ac=False: (lambda h, g: sum((g(i) for i in range(1, c.ent(k) + 1)), sp.Integer(0)) / h if ac else g(c.ent(k)) / h)(
    sum((sp.Integer(i) ** -s for i in range(1, c.ent(n) + 1)), sp.Integer(0)), lambda i: sp.Integer(i) ** -s))


def _inversa_discreta(c, p, g, tope):
    s, k = 0.0, 0
    while k < tope:
        s += c.n(g(k))
        if s >= c.n(p) * (1 - 1e-12):
            return sp.Integer(k)
        k += 1
    raise ErrorHoja("La probabilidad va entre 0 y 1")


orden("PascalInversa(3, 0.5, 0.5)", "InversePascal")(lambda c, n, p, q: _inversa_discreta(c, q, lambda i: sp.binomial(c.ent(n) + i - 1, i) * p**n * (1 - p) ** i, 100000))
orden("ZipfInversa(10, 1, 0.5)", "InverseZipf")(lambda c, n, s, q: _inversa_discreta(c, q * sum((sp.Integer(i) ** -s for i in range(1, c.ent(n) + 1)), sp.Integer(0)), lambda i: sp.Integer(i) ** -s if i else sp.Integer(0), c.ent(n) + 1))


# --- azar: con la semilla de la hoja, el mismo resultado hasta que se pide otro -------------------------------------
def _azar(c):
    return c.hoja.azar() if c.hoja else np.random.default_rng(1)


orden("AleatorioEntre(1, 6)", "RandomBetween", "Random", "Aleatorio")(lambda c, a, b, n=None: (lambda r: [sp.Integer(int(q)) for q in r] if n is not None else sp.Integer(int(r[0])))(_azar(c).integers(c.ent(a), c.ent(b) + 1, c.ent(n) if n is not None else 1)))
orden("UniformeAleatorio(0, 1)", "RandomUniform")(lambda c, a, b, n=None: (lambda r: [_F(q) for q in r] if n is not None else _F(r[0]))(_azar(c).uniform(c.n(a), c.n(b), c.ent(n) if n is not None else 1)))
orden("NormalAleatorio(0, 1)", "RandomNormal")(lambda c, m, s, n=None: (lambda r: [_F(q) for q in r] if n is not None else _F(r[0]))(_azar(c).normal(c.n(m), c.n(s), c.ent(n) if n is not None else 1)))
orden("BinomialAleatorio(10, 0.5)", "RandomBinomial")(lambda c, n, p: sp.Integer(int(_azar(c).binomial(c.ent(n), c.n(p)))))
orden("PoissonAleatorio(3)", "RandomPoisson")(lambda c, m: sp.Integer(int(_azar(c).poisson(c.n(m)))))
orden("AleatorioDiscreto({1, 2}, {0.3, 0.7})", "RandomDiscrete")(lambda c, v, p: v[int(_azar(c).choice(len(v), p=(lambda q: q / q.sum())(np.array(_nums(c, p)))))])
orden("ElementoAleatorio({1, 2, 3})", "RandomElement")(lambda c, v: v[int(_azar(c).integers(len(v)))])
orden("Muestra({1, 2, 3, 4}, 2)", "Sample")(lambda c, v, n, rep=True: [v[int(i)] for i in _azar(c).choice(len(v), c.ent(n), replace=c.cierto(rep))])
orden("Mezcla({1, 2, 3})", "Shuffle")(lambda c, v: [v[int(i)] for i in _azar(c).permutation(len(v))])
orden("PolinomioAleatorio(2, -3, 3)", "RandomPolynomial")(lambda c, n, a, b: sum((sp.Integer(int(q)) * X**i for i, q in enumerate(_azar(c).integers(c.ent(a), c.ent(b) + 1, c.ent(n) + 1))), sp.Integer(0)))


# --- finanzas: tasa por periodo; lo que se recibe es positivo y lo que se paga, negativo -----------------------------
def _finanza(c, v):
    v = [c.n(q) for q in v]
    return v


@orden("Pago(0.01, 12, 1000, 0, 0)", "Payment")
def _pago(c, i, n, va, vf=sp.Integer(0), t=sp.Integer(0)):
    i, n, va, vf, t = _finanza(c, (i, n, va, vf, t))
    return _F(-(va + vf) / n if i == 0 else -(va * (1 + i) ** n + vf) * i / ((1 + i * t) * ((1 + i) ** n - 1)))


@orden("ValorActual(0.01, 12, -100, 0, 0)", "PresentValue")
def _va(c, i, n, p, vf=sp.Integer(0), t=sp.Integer(0)):
    i, n, p, vf, t = _finanza(c, (i, n, p, vf, t))
    return _F(-(p * n + vf) if i == 0 else -(p * (1 + i * t) * ((1 + i) ** n - 1) / i + vf) / (1 + i) ** n)


@orden("ValorFuturo(0.01, 12, -100, 0, 0)", "FutureValue")
def _vf(c, i, n, p, va=sp.Integer(0), t=sp.Integer(0)):
    i, n, p, va, t = _finanza(c, (i, n, p, va, t))
    return _F(-(p * n + va) if i == 0 else -(va * (1 + i) ** n + p * (1 + i * t) * ((1 + i) ** n - 1) / i))


@orden("Períodos(0.01, -100, 1000, 0, 0)", "Periods")
def _periodos(c, i, p, va, vf=sp.Integer(0), t=sp.Integer(0)):
    i, p, va, vf, t = _finanza(c, (i, p, va, vf, t))
    q = p * (1 + i * t)
    return _F(-(va + vf) / p if i == 0 else math.log((q - vf * i) / (q + va * i)) / math.log(1 + i))


@orden("Tasa(12, -100, 1000, 0, 0)", "Rate")
def _tasa(c, n, p, va, vf=sp.Integer(0), t=sp.Integer(0)):
    n, p, va, vf, t = _finanza(c, (n, p, va, vf, t))
    f = lambda i: va + p * n + vf if abs(i) < 1e-12 else va * (1 + i) ** n + p * (1 + i * t) * ((1 + i) ** n - 1) / i + vf
    xs = np.concatenate([np.linspace(-0.9, -1e-4, 400), np.linspace(1e-4, 5, 4000)])
    ys = np.array([f(q) for q in xs])
    k = [j for j in np.flatnonzero(np.sign(ys[:-1]) != np.sign(ys[1:]))]
    if not k:
        raise ErrorHoja("No hay una tasa que cuadre esos flujos")
    j = min(k, key=lambda q: abs(xs[q]))
    return _F(num.afinar(f, float(xs[j]), float(xs[j + 1])))


@orden("VAN(0.1, {-100, 60, 60})", "NPV")
def _van(c, i, v):
    return sum((q / (1 + i) ** k for k, q in enumerate(v)), sp.Integer(0))


@orden("TIR({-100, 60, 60})", "IRR")
def _tir(c, v):
    f = _nums(c, v)
    g = lambda i: sum(q / (1 + i) ** k for k, q in enumerate(f))
    xs = np.linspace(-0.95, 10, 8000)
    ys = np.array([g(q) for q in xs])
    k = np.flatnonzero(np.sign(ys[:-1]) != np.sign(ys[1:]))
    if not len(k):
        raise ErrorHoja("Esos flujos no tienen tasa interna de retorno")
    j = min(k, key=lambda q: abs(xs[q]))
    return _F(num.afinar(g, float(xs[j]), float(xs[j + 1])))
