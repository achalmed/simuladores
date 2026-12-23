"""studio/sim_app/servicios/calculadora.py — la hoja de la calculadora gráfica: lo que se escribe («f(x) = a x^2 + 1», «x^2 + y^2 = 4», «A = (1, 2)», «y' = y - x») se entiende, se dibuja y se calcula.

Objetivo: la entrada algebraica de GeoGebra dentro del studio: funciones, parámetros con deslizador, curvas implícitas y paramétricas, curvas de
  nivel, campos de direcciones, puntos y construcciones, y sobre ellas raíces, extremos, intersecciones, tangente, área y cálculo simbólico.
Método: cada línea se normaliza (potencia, producto implícito), se analiza con `ast` y se traduce a SymPy por lista blanca; lo que falta por
  definir se vuelve un parámetro. El dibujo muestrea con numpy y corta donde hay una asíntota; lo implícito, con contourpy. Las raíces y los
  extremos se buscan por cambio de signo y se afinan por bisección sobre la expresión, no sobre la malla.
Fundamento: doc-técnica (SymPy, contourpy) y decisión de diseño (docs/decisiones.md, 2026-12-23).
Alternativa: `sympy.sympify` del texto. Se descarta: usa `eval` y ejecutaría lo que traiga una hoja ajena.
Límite: dos dimensiones; una variable independiente por función; las raíces dobles se hallan como extremos que tocan el eje; no hay lugar
  geométrico, hoja de cálculo ni demostración automática. La calculadora explora: un resultado suyo no es un modelo verificado del laboratorio.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from sim_app.servicios.calculadora_datos import EJEMPLOS, ROLES, SIMBOLICO  # noqa: F401

X, Y, T = sp.Symbol("x", real=True), sp.Symbol("y", real=True), sp.Symbol("t", real=True)
VARIABLES = {"x": X, "y": Y, "t": T}
CONSTANTES = {"pi": sp.pi, "π": sp.pi, "e": sp.E}
FUNCIONES = {"exp": sp.exp, "ln": sp.log, "log": sp.log, "log10": lambda v: sp.log(v, 10), "sqrt": sp.sqrt, "raiz": sp.sqrt, "abs": sp.Abs, "sin": sp.sin, "sen": sp.sin,
             "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "sign": sp.sign,
             "floor": sp.floor, "ceil": sp.ceiling, "min": sp.Min, "max": sp.Max, "si": lambda c, a, b=sp.nan: sp.Piecewise((a, c), (b, True))}
COMANDOS = ("Derivada", "Integral", "Tangente", "Taylor", "Segmento", "Recta", "Circunferencia", "Poligono", "Polígono")
_COMPARAR = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge}
MUESTRAS = 1200


class ErrorHoja(ValueError):
    """La línea no se entiende o no se puede calcular; el mensaje va a la ventana."""


def normalizar(texto: str) -> str:
    """La línea en notación de Python: ^, ·, −, ≤, f'(x) y el producto implícito (2x, 2(x+1), (x+1)(x-1), 3 sin(x), a x)."""
    t = str(texto).strip()
    for a, b in (("^", "**"), ("·", "*"), ("×", "*"), ("−", "-"), ("≤", "<="), ("≥", ">="), ("²", "**2"), ("³", "**3")):
        t = t.replace(a, b)
    t = re.sub(r"\b([A-Za-z]\w*)('+)\s*\(", lambda m: f"D{len(m.group(2))}_{m.group(1)}(", t)
    t = re.sub(r"(?<![\w.])(\d+\.?\d*|\.\d+)\s*(?![eE][-+]?\d)(?=[^\W\d]|\()", r"\1*", t)
    t = re.sub(r"\)\s*(?=[\w(])", ")*", t)
    return re.sub(r"(?<=\w)\s+(?=[\w(])", "*", t)


@dataclass
class Objeto:
    """Una línea ya entendida. `clase`: parametro · funcion · vertical · implicita · parametrica · nivel · campo · punto · trazo."""
    clase: str
    nombre: str = ""
    expr: object = None                                   # SymPy; en un punto o paramétrica, (x, y); en un trazo, una lista de vértices
    cerrado: bool = False
    libre: bool = False                                   # un punto de coordenadas escritas: se puede arrastrar


@dataclass
class Hoja:
    """Las líneas de la hoja y sus parámetros. `calcular()` las entiende en orden y deja objetos, errores y parámetros nuevos."""
    lineas: list = field(default_factory=list)            # [{texto, visible, rol}]
    rangos: dict = field(default_factory=dict)            # parámetro: [mín, máx, paso]
    objetos: list = field(default_factory=list)
    errores: list = field(default_factory=list)

    # --- editar
    def agregar(self, texto: str) -> int:
        self.lineas.append({"texto": texto.strip(), "visible": True, "rol": ROLES[sum(1 for q in self.lineas if not _es_parametro(q["texto"])) % len(ROLES)]})
        self.calcular()
        return len(self.lineas) - 1

    def fijar_parametro(self, nombre: str, valor: float) -> None:
        for q in self.lineas:
            m = _es_parametro(q["texto"])
            if m and m.group(1) == nombre:
                q["texto"] = f"{nombre} = {valor:.10g}"
        self.calcular()

    def valores(self) -> dict:
        return {o.nombre: float(o.expr) for o in self.objetos if o and o.clase == "parametro"}

    def rango(self, nombre: str) -> list:
        v = self.valores().get(nombre, 1.0)
        if self.rangos.get(nombre) or abs(v) <= 5:
            return self.rangos.get(nombre) or [-5.0, 5.0, 0.05]
        pot = 10.0 ** math.floor(math.log10(abs(v)))
        tope = next(f * pot for f in (2, 5, 10, 20) if f * pot >= 1.5 * abs(v))         # un valor grande: de 0 a un tope redondo
        return [0.0, tope, tope / 200] if v > 0 else [-tope, 0.0, tope / 200]

    # --- entender
    def calcular(self) -> None:
        """Entiende todas las líneas; un nombre sin definir se añade como parámetro con valor 1 (como en GeoGebra)."""
        for _vuelta in range(12):
            try:
                self._leer()
                return
            except _Falta as f:
                self.lineas.append({"texto": f"{f.args[0]} = 1", "visible": True, "rol": "gris"})
        raise ErrorHoja("Hay demasiados nombres sin definir en una sola línea")

    def _leer(self) -> None:
        n = len(self.lineas)
        self.objetos, self.errores = [None] * n, [""] * n
        definidos = {}
        for q in self.lineas:
            m = re.match(r"\s*([^\W\d]\w*)\s*(\(\s*[xt]\s*\))?\s*=(?!=)", q["texto"])
            if m and m.group(1) not in VARIABLES:
                definidos[m.group(1)] = definidos.get(m.group(1), 0) + 1
        entorno, pendientes = {}, list(range(n))
        while pendientes:                                  # el orden de las líneas no importa: se resuelven las que ya se pueden
            quedan = []
            for i in pendientes:
                texto = self.lineas[i]["texto"]
                if not texto.strip():
                    continue
                try:
                    o = _entender(texto, entorno, definidos)
                    if o.nombre and definidos.get(o.nombre, 0) > 1 and o.nombre in entorno:
                        raise ErrorHoja(f"«{o.nombre}» ya está definido en otra línea")
                    self.objetos[i] = o
                    if o.nombre:
                        entorno[o.nombre] = o
                except _Espera:
                    quedan.append(i)
                except ErrorHoja as e:
                    self.errores[i] = str(e)
                    m = re.match(r"\s*([^\W\d]\w*)", texto)
                    if m:
                        definidos.pop(m.group(1), None) if m.group(1) not in entorno else None
                        definidos.setdefault("\0" + m.group(1), 1)            # para no convertir en parámetro lo que falló
            if len(quedan) == len(pendientes):
                for i in quedan:
                    self.errores[i] = "Depende de sí misma o de una línea con error"
                return
            pendientes = quedan

    # --- funciones por nombre
    def funciones(self) -> list[tuple[str, int]]:
        """(nombre visible, línea) de las funciones de x, para elegirlas en las herramientas."""
        return [(o.nombre or f"línea {i + 1}", i) for i, o in enumerate(self.objetos) if o and o.clase == "funcion"]

    def expresion(self, i: int, con_valores: bool = True):
        o = self.objetos[i] if 0 <= i < len(self.objetos) else None
        if o is None or o.clase != "funcion":
            raise ErrorHoja("Elige una función de x")
        return o.expr.subs(self._sustituir()) if con_valores else o.expr

    def _sustituir(self) -> dict:
        return {_simbolo(k): v for k, v in self.valores().items()}

    # --- guardar
    def a_json(self) -> str:
        return json.dumps({"esquema": 1, "lineas": self.lineas, "rangos": self.rangos}, ensure_ascii=False, indent=1)

    @classmethod
    def de_json(cls, texto: str) -> "Hoja":
        d = json.loads(texto)
        if not isinstance(d, dict) or d.get("esquema") != 1 or not isinstance(d.get("lineas"), list):
            raise ErrorHoja("Ese archivo no es una hoja de la calculadora")
        h = cls([{"texto": str(q["texto"]), "visible": bool(q.get("visible", True)), "rol": q["rol"] if q.get("rol") in (*ROLES, "gris") else "azul"} for q in d["lineas"]],
                {str(k): [float(x) for x in v][:3] for k, v in (d.get("rangos") or {}).items() if len(v) == 3})
        h.calcular()
        return h

    # --- dibujar
    def dibujo(self, xmin: float, xmax: float, ymin: float, ymax: float) -> dict:
        """Lo que pinta `PlanoXY`: lineas [{x, y, rol, nombre, linea}] con cortes en None, puntos, campo y rellenos."""
        d = {"lineas": [], "puntos": [], "campo": [], "rellenos": []}
        val = self._sustituir()
        for i, (q, o) in enumerate(zip(self.lineas, self.objetos)):
            if o is None or not q["visible"] or o.clase == "parametro":
                continue
            base = {"rol": q["rol"], "nombre": o.nombre or q["texto"], "linea": i}
            try:
                if o.clase == "funcion":
                    xs = np.linspace(xmin, xmax, MUESTRAS)
                    ys = _cortar(xs, _numerica(o.expr.subs(val), X)(xs), ymax - ymin, o.expr.subs(val))
                    d["lineas"].append({**base, "x": _lista(xs), "y": _lista(ys)})
                elif o.clase == "vertical":
                    v = float(o.expr.subs(val))
                    d["lineas"].append({**base, "x": [v, v], "y": [ymin, ymax]})
                elif o.clase == "parametrica":
                    ts = np.linspace(0, 2 * np.pi, MUESTRAS)
                    d["lineas"].append({**base, "x": _lista(_numerica(o.expr[0].subs(val), T)(ts)), "y": _lista(_numerica(o.expr[1].subs(val), T)(ts))})
                elif o.clase in ("implicita", "nivel"):
                    d["lineas"] += _contornos(o.expr.subs(val), (xmin, xmax, ymin, ymax), base, o.clase == "nivel")
                elif o.clase == "campo":
                    d["campo"].append({**base, "tramos": _campo(o.expr.subs(val), (xmin, xmax, ymin, ymax))})
                elif o.clase == "punto":
                    x, y = (float(c.subs(val)) for c in o.expr)
                    d["puntos"].append({**base, "nombre": o.nombre, "x": x, "y": y, "libre": o.libre})
                elif o.clase == "trazo":
                    ps = [(float(a.subs(val)), float(b.subs(val))) for a, b in o.expr]
                    if o.cerrado:
                        ps.append(ps[0])
                        d["rellenos"].append({"rol": q["rol"], "x": [p[0] for p in ps], "y": [p[1] for p in ps]})
                    d["lineas"].append({**base, "x": [p[0] for p in ps], "y": [p[1] for p in ps]})
            except (TypeError, ValueError, ZeroDivisionError, OverflowError) as e:
                self.errores[i] = str(e) if isinstance(e, ErrorHoja) else "No se puede calcular con estos valores"
        return d


class _Falta(Exception):
    """Un nombre que no define ninguna línea: se añade como parámetro."""


class _Espera(Exception):
    """Un nombre que define otra línea que aún no se ha leído."""


def _es_parametro(texto: str):
    return re.match(r"\s*([^\W\d]\w*)\s*=\s*([-+−]?\s*(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$", texto) if not re.match(r"\s*[xyzt]\s*=", texto) else None


def _simbolo(nombre: str):
    return sp.Symbol(nombre, real=True)


def _lista(v) -> list:
    return [float(q) if math.isfinite(q) else None for q in np.asarray(v, float)]


def _numerica(expr, *variables):
    """La expresión como función de numpy; lo complejo y lo infinito, NaN."""
    sobran = expr.free_symbols - set(variables)
    if sobran:
        raise ErrorHoja("Falta el valor de " + ", ".join(sorted(map(str, sobran))))
    f = sp.lambdify(variables, expr, modules=["numpy", {"Abs": np.abs}])

    def g(*vs):
        vs = [np.asarray(v, dtype=complex) for v in vs]
        with np.errstate(all="ignore"):
            try:
                r = np.asarray(f(*vs), dtype=complex)
            except TypeError:                              # floor, Min, Max, sign, Piecewise: solo admiten reales
                r = np.asarray(f(*[v.real for v in vs]), dtype=complex)
        r = np.broadcast_to(r, np.broadcast_shapes(*[v.shape for v in vs]))
        return np.where((np.abs(r.imag) > 1e-9 * (1 + np.abs(r.real))) | ~np.isfinite(r.real), np.nan, r.real)
    return g


def _cortar(xs, ys, alto, expr):
    """NaN en el punto donde la curva salta de un lado al otro (tan x, 1/x): una asíntota no se une."""
    ys = ys.copy()
    salto = np.abs(np.diff(ys)) > 2 * alto
    cruza = np.sign(ys[:-1]) != np.sign(ys[1:])
    ys[:-1][salto & cruza] = np.nan
    if expr.has(sp.floor, sp.ceiling, sp.sign, sp.Piecewise):      # un escalón tampoco
        d = np.abs(np.diff(ys))
        tipico = np.nanmedian(d) if np.isfinite(d).any() else 0
        ys[:-1][d > max(50 * tipico, alto / 40)] = np.nan
    return ys


def _contornos(expr, caja, base, niveles) -> list[dict]:
    from contourpy import contour_generator
    x, y = np.linspace(caja[0], caja[1], 260), np.linspace(caja[2], caja[3], 260)
    gx, gy = np.meshgrid(x, y)
    z = _numerica(expr, X, Y)(gx, gy)
    if not np.isfinite(z).any():
        return []
    g = contour_generator(x, y, np.ma.masked_invalid(z))
    if niveles:
        lo, hi = np.nanpercentile(z, [3, 97])
        cuales = np.linspace(lo, hi, 9)
    else:
        cuales, lo, hi = [0.0], np.nanmin(z), np.nanmax(z)
    salida = []
    for v in cuales:
        xs, ys = [], []
        for tramo in g.lines(float(v)):
            if not niveles and np.nanmax(np.abs(_numerica(expr, X, Y)(tramo[:, 0], tramo[:, 1]))) > 0.05 * (hi - lo):
                continue                                          # un cambio de signo por una asíntota, no una solución
            xs += [*tramo[:, 0].tolist(), None]
            ys += [*tramo[:, 1].tolist(), None]
        if xs:
            salida.append({**base, "x": xs, "y": ys, **({"nivel": float(f"{v:.3g}")} if niveles else {})})
    return salida


def _campo(expr, caja, n=22) -> list[list[float]]:
    """Los segmentos [x0, y0, x1, y1] de un campo de direcciones, todos del mismo largo en la pantalla."""
    a, b, c, d = caja
    gx, gy = np.meshgrid(np.linspace(a, b, n + 2)[1:-1], np.linspace(c, d, n + 2)[1:-1])
    p = _numerica(expr, X, Y)(gx, gy)
    ex, ey = (b - a) / n * 0.36, (d - c) / n * 0.36
    ang = np.arctan2(p * (b - a), d - c)
    return [[float(x - ex * np.cos(q)), float(y - ey * np.sin(q)), float(x + ex * np.cos(q)), float(y + ey * np.sin(q))]
            for x, y, q in zip(gx.ravel(), gy.ravel(), ang.ravel()) if math.isfinite(q)]


def trayectoria(expr, x0, y0, xmin, xmax, pasos=600) -> tuple[list, list]:
    """La solución de y' = f(x, y) que pasa por (x0, y0), por Runge-Kutta de orden 4 hacia los dos lados."""
    if expr.free_symbols - {X, Y}:
        raise ErrorHoja("Falta el valor de un parámetro")
    f = sp.lambdify((X, Y), expr, modules="math")          # escalar: con numpy, de punto en punto, tarda cien veces más

    def g(a, b):
        try:
            return float(f(a, b))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return math.nan
    lados = []
    for fin in (xmin, xmax):
        h, x, y, ps = (fin - x0) / pasos, x0, y0, []
        for _ in range(pasos):
            k1 = g(x, y)
            k2 = g(x + h / 2, y + h * k1 / 2)
            k3 = g(x + h / 2, y + h * k2 / 2)
            k4 = g(x + h, y + h * k3)
            y, x = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, x + h
            if not math.isfinite(y) or abs(y) > 1e6:
                break
            ps.append((x, y))
        lados.append(ps)
    ps = lados[0][::-1] + [(x0, y0)] + lados[1]
    return [p[0] for p in ps], [p[1] for p in ps]


# --- de texto a objeto ---------------------------------------------------------------------------------------------
def _entender(texto: str, entorno: dict, definidos: dict) -> Objeto:
    crudo = str(texto).strip()
    if len(crudo) > 400:
        raise ErrorHoja("La línea es demasiado larga")
    m = re.match(r"^\s*y\s*'\s*=(.+)$", crudo)
    if m:
        return Objeto("campo", "", _expr(m.group(1), entorno, definidos))
    m = re.match(r"^\s*z\s*=(?!=)(.+)$", crudo)
    if m:
        return Objeto("nivel", "", _expr(m.group(1), entorno, definidos))
    partes = re.split(r"(?<![<>=!])=(?!=)", crudo)
    if len(partes) > 2:
        raise ErrorHoja("Una línea lleva un solo signo =")
    if len(partes) == 1:
        return _clasificar("", _valor(crudo, entorno, definidos), crudo)
    izq, der = partes[0].strip(), partes[1].strip()
    if not izq or not der:
        raise ErrorHoja("Falta un lado de la igualdad")
    m = re.match(r"^([^\W\d]\w*)\s*\(\s*([xt])\s*\)$", izq)
    if m and m.group(1) not in FUNCIONES:
        e = _expr(der, entorno, definidos)
        return Objeto("funcion", _nombre(m.group(1)), e.subs(T, X) if m.group(2) == "t" else e)
    if izq == "y":
        e = _expr(der, entorno, definidos)
        return Objeto("implicita", "", Y - e) if Y in e.free_symbols else Objeto("funcion", "", e)
    if izq == "x":
        e = _expr(der, entorno, definidos)
        return Objeto("vertical", "", e) if not e.free_symbols & {X, Y} else Objeto("implicita", "", X - e)
    if re.match(r"^[^\W\d]\w*$", izq):
        return _clasificar(_nombre(izq), _valor(der, entorno, definidos), der)
    return Objeto("implicita", "", _expr(izq, entorno, definidos) - _expr(der, entorno, definidos))


def _nombre(n: str) -> str:
    if n in FUNCIONES or n in CONSTANTES or n in VARIABLES or n in COMANDOS:
        raise ErrorHoja(f"«{n}» ya tiene un significado: usa otro nombre")
    return n


def _clasificar(nombre: str, v, texto: str) -> Objeto:
    if isinstance(v, Objeto):
        v.nombre = nombre
        return v
    if isinstance(v, tuple):
        if T in (v[0].free_symbols | v[1].free_symbols):
            return Objeto("parametrica", nombre, v)
        return Objeto("punto", nombre, v, libre=bool(re.match(r"^\(\s*[-+−]?[\d.]+\s*,\s*[-+−]?[\d.]+\s*\)$", texto)))
    if isinstance(v, (sp.logic.boolalg.Boolean, sp.core.relational.Relational)):
        raise ErrorHoja("Una desigualdad sola no se dibuja: úsala dentro de si(condición, valor, otro)")
    if Y in v.free_symbols:
        return Objeto("nivel", nombre, v)
    if nombre and not v.free_symbols:
        if not v.is_finite or not v.is_real:
            raise ErrorHoja("Ese valor no es un número real")
        return Objeto("parametro", nombre, sp.Float(v) if not v.is_Integer else v)
    return Objeto("funcion", nombre, v.subs(T, X))


def _expr(texto, entorno, definidos):
    v = _valor(texto, entorno, definidos)
    if isinstance(v, (tuple, Objeto)):
        raise ErrorHoja("Aquí va una expresión, no un punto ni una figura")
    return v


def _valor(texto: str, entorno: dict, definidos: dict):
    try:
        arbol = ast.parse(normalizar(texto), mode="eval").body
    except SyntaxError as e:
        raise ErrorHoja("No entiendo esa línea: revisa los paréntesis y los operadores") from e
    return _traducir(arbol, entorno, definidos)


def _buscar(nombre, entorno, definidos):
    if nombre in entorno:
        return entorno[nombre]
    if definidos.get(nombre):
        raise _Espera(nombre)
    if "\0" + nombre in definidos:
        raise ErrorHoja(f"«{nombre}» viene de una línea con error")
    raise _Falta(nombre)


def _traducir(n, en, de):
    """Un nodo de `ast` como SymPy, un punto (tupla) o un Objeto (una construcción)."""
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return sp.Integer(n.value) if isinstance(n.value, int) else sp.nsimplify(repr(n.value), rational=True)
    if isinstance(n, ast.Name):
        if n.id in VARIABLES:
            return VARIABLES[n.id]
        if n.id in CONSTANTES:
            return CONSTANTES[n.id]
        if n.id in FUNCIONES or n.id in COMANDOS:
            raise ErrorHoja(f"A {n.id} le falta su argumento: {n.id}(…)")
        o = _buscar(n.id, en, de)
        return _simbolo(n.id) if o.clase == "parametro" else o.expr if o.clase in ("funcion", "punto") else o
    if isinstance(n, ast.Tuple):
        if len(n.elts) != 2:
            raise ErrorHoja("Un punto tiene dos coordenadas: (x, y)")
        return tuple(_escalar(q, en, de) for q in n.elts)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _escalar(n.operand, en, de)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp):
        a, b = _escalar(n.left, en, de), _escalar(n.right, en, de)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Mult):
            return a * b
        if isinstance(n.op, ast.Div):
            if b == 0:
                raise ErrorHoja("Hay una división entre cero")
            return a / b
        if isinstance(n.op, ast.Pow):
            if a.is_number and b.is_number and abs(float(sp.re(b))) > 1000:
                raise ErrorHoja("Ese exponente es demasiado grande")
            return a ** b
    if isinstance(n, ast.Compare) and all(type(o) in _COMPARAR for o in n.ops):
        vs = [_escalar(q, en, de) for q in (n.left, *n.comparators)]
        return sp.And(*[_COMPARAR[type(o)](a, b) for o, a, b in zip(n.ops, vs, vs[1:])])
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        f, args = n.func.id, n.args
        if any(isinstance(a, ast.Starred) for a in args):
            raise ErrorHoja("No entiendo ese argumento")
        if f in COMANDOS:
            return _comando(f, [_traducir(a, en, de) for a in args])
        if f in FUNCIONES:
            vs = [_traducir(a, en, de) if f == "si" and i == 0 else _escalar(a, en, de) for i, a in enumerate(args)]
            try:
                return FUNCIONES[f](*vs)
            except TypeError as e:
                raise ErrorHoja(f"{f} no lleva {len(vs)} argumento(s)") from e
        if (f in VARIABLES or f in CONSTANTES) and len(args) == 1:   # x(x + 1): un producto
            return (VARIABLES.get(f) if f in VARIABLES else CONSTANTES[f]) * _escalar(args[0], en, de)
        m = re.match(r"^D(\d)_(.+)$", f)
        real = m.group(2) if m else f
        if real not in en and real not in de and "\0" + real not in de and (m or (len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id == "x")):
            raise ErrorHoja(f"Falta definir {real}(x)")             # f(x) sin f no es un parámetro por x
        o = _buscar(m.group(2) if m else f, en, de)
        if o.clase == "funcion" and len(args) == 1:
            e = sp.diff(o.expr, X, int(m.group(1))) if m else o.expr
            return e.subs(X, _escalar(args[0], en, de))
        if o.clase == "parametro" and len(args) == 1:             # a(x + 1): un producto
            return _simbolo(f) * _escalar(args[0], en, de)
        raise ErrorHoja(f"«{f}» no es una función de una variable")
    raise ErrorHoja("La línea usa algo que la calculadora no admite")


def _escalar(n, en, de):
    v = _traducir(n, en, de)
    if isinstance(v, (tuple, Objeto)) or not isinstance(v, sp.Expr):
        raise ErrorHoja("Aquí va un número o una expresión, no un punto ni una condición")
    return v


def _comando(f: str, a: list):
    """Los comandos que dan una función o una construcción."""
    es = lambda i: i < len(a) and isinstance(a[i], sp.Expr)
    if f == "Derivada" and es(0) and len(a) <= 2:
        k = int(a[1]) if len(a) == 2 and a[1].is_Integer else 1
        return sp.diff(a[0], X, min(k, 10))
    if f == "Integral" and len(a) == 1 and es(0):
        r = _con_tope(lambda: sp.integrate(a[0], X))
        if r is None or r.has(sp.Integral):
            raise ErrorHoja("No encuentro una primitiva con fórmula: usa la herramienta Área")
        return r
    if f == "Tangente" and len(a) == 2 and es(0) and es(1):
        return a[0].subs(X, a[1]) + sp.diff(a[0], X).subs(X, a[1]) * (X - a[1])
    if f == "Taylor" and len(a) == 3 and es(0) and es(1) and a[2].is_Integer and 0 <= int(a[2]) <= 12:
        return sum((sp.diff(a[0], X, k).subs(X, a[1]) * (X - a[1]) ** k / sp.factorial(k) for k in range(int(a[2]) + 1)), sp.Integer(0))
    puntos = [p for p in a if isinstance(p, tuple)]
    if f == "Segmento" and len(puntos) == len(a) == 2:
        return Objeto("trazo", "", puntos)
    if f == "Recta" and len(puntos) == len(a) == 2:
        (x1, y1), (x2, y2) = puntos
        return Objeto("implicita", "", (Y - y1) * (x2 - x1) - (X - x1) * (y2 - y1))
    if f == "Circunferencia" and len(a) == 2 and len(puntos) == 1 and es(1):
        (h, k), r = a
        return Objeto("parametrica", "", (h + r * sp.cos(T), k + r * sp.sin(T)))
    if f in ("Poligono", "Polígono") and len(puntos) == len(a) >= 3:
        return Objeto("trazo", "", puntos, cerrado=True)
    uso = {"Derivada": "Derivada(f)", "Integral": "Integral(f)", "Tangente": "Tangente(f, 1)", "Taylor": "Taylor(f, 0, 3)", "Segmento": "Segmento(A, B)", "Recta": "Recta(A, B)",
           "Circunferencia": "Circunferencia(A, 2)"}.get(f, "Poligono(A, B, C)")
    raise ErrorHoja(f"{f} se usa así: {uso}")


def _con_tope(trabajo, segundos=4.0):
    """El resultado de un cálculo simbólico, o None si pasa del tope (en un hilo aparte: la ventana no se queda esperando)."""
    import threading
    caja = {}

    def correr():
        try:
            caja["r"] = trabajo()
        except Exception as e:       # noqa: BLE001  SymPy falla de muchas formas; aquí todas son «no hay fórmula»
            caja["e"] = e
    h = threading.Thread(target=correr, daemon=True)
    h.start()
    h.join(segundos)
    return caja.get("r")


# --- herramientas: sobre la función con los valores de los parámetros ------------------------------------------------
def _afinar(f, a, b) -> float:
    fa = f(a)
    for _ in range(80):
        m = (a + b) / 2
        fm = f(m)
        if fm == 0 or not math.isfinite(fm):
            return m
        if (fa < 0) == (fm < 0):
            a, fa = m, fm
        else:
            b = m
    return (a + b) / 2


def ceros(expr, xmin: float, xmax: float) -> list[float]:
    """Los ceros en el intervalo: cambios de signo afinados por bisección, y los toques sin cruce (raíces dobles)."""
    f = _numerica(expr, X)
    g = lambda v: float(f(np.array([v]))[0])
    xs = np.linspace(xmin, xmax, 4001)
    ys = f(xs)
    escala = np.nanmax(np.abs(ys)) if np.isfinite(ys).any() else 0.0
    if escala == 0:
        return []
    hallados = [float(x) for x, y in zip(xs, ys) if y == 0]
    for i in np.flatnonzero(ys[:-1] * ys[1:] < 0):
        r = _afinar(g, float(xs[i]), float(xs[i + 1]))
        if abs(g(r)) <= max(abs(ys[i]), abs(ys[i + 1])):           # en una asíntota el valor crece al acercarse
            hallados.append(r)
    d = _numerica(sp.diff(expr, X), X)
    h = lambda v: float(d(np.array([v]))[0])
    ds = d(xs)
    for i in np.flatnonzero(ds[:-1] * ds[1:] < 0):
        r = _afinar(h, float(xs[i]), float(xs[i + 1]))
        if abs(g(r)) < 1e-9 * max(escala, 1):
            hallados.append(r)
    unicos = []
    for r in sorted(hallados):
        if not unicos or r - unicos[-1] > (xmax - xmin) * 1e-6:
            unicos.append(0.0 if abs(r) < (xmax - xmin) * 1e-13 else r)
    return unicos


def _puntos(expr, xs) -> list[dict]:
    f = _numerica(expr, X)
    return [{"x": x, "y": float(f(np.array([x]))[0])} for x in xs]


def raices(expr, xmin, xmax) -> list[dict]:
    return [{"x": r, "y": 0.0, "que": "raíz"} for r in ceros(expr, xmin, xmax)]


def extremos(expr, xmin, xmax) -> list[dict]:
    """Máximos y mínimos locales interiores, por el signo de la derivada a cada lado."""
    d1 = sp.diff(expr, X)
    f, salida, h = _numerica(d1, X), [], (xmax - xmin) * 1e-5
    for p in _puntos(expr, ceros(d1, xmin, xmax)):
        a, b = f(np.array([p["x"] - h, p["x"] + h]))
        if a * b < 0 and math.isfinite(p["y"]):
            salida.append({**p, "que": "máximo" if a > 0 else "mínimo"})
    return salida


def inflexiones(expr, xmin, xmax) -> list[dict]:
    d2 = sp.diff(expr, X, 2)
    f, h = _numerica(d2, X), (xmax - xmin) * 1e-5
    return [{**p, "que": "inflexión"} for p in _puntos(expr, ceros(d2, xmin, xmax)) if np.prod(f(np.array([p["x"] - h, p["x"] + h]))) < 0]


def intersecciones(e1, e2, xmin, xmax) -> list[dict]:
    return [{**p, "que": "intersección"} for p in _puntos(e1, ceros(e1 - e2, xmin, xmax))]


def tangente(expr, x0: float) -> dict:
    """{x, y, pendiente, texto}: la recta tangente en x0."""
    y = float(_numerica(expr, X)(np.array([x0]))[0])
    m = float(_numerica(sp.diff(expr, X), X)(np.array([x0]))[0])
    if not (math.isfinite(y) and math.isfinite(m)):
        raise ErrorHoja("La función no tiene tangente en ese punto")
    return {"x": x0, "y": y, "pendiente": m, "corte": y - m * x0}


def area(expr, a: float, b: float, otra=None) -> dict:
    """La integral entre a y b y el área sin signo (de la función, o entre dos), por Simpson partido en los cruces."""
    if a == b:
        raise ErrorHoja("Los límites del área deben ser distintos")
    a, b = min(a, b), max(a, b)
    e = expr - otra if otra is not None else expr
    f = _numerica(e, X)
    total = sin_signo = 0.0
    for p, q in zip([a, *ceros(e, a, b)], [*ceros(e, a, b), b]):
        if q - p < 1e-12:
            continue
        xs = np.linspace(p, q, 2001)
        ys = f(xs)
        if not np.isfinite(ys).all():
            raise ErrorHoja("La función no está definida en todo el intervalo")
        s = (q - p) / 6000 * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum())
        total, sin_signo = total + s, sin_signo + abs(s)
    xs = np.linspace(a, b, 300)
    y1, y0 = _numerica(expr, X)(xs), _numerica(otra, X)(xs) if otra is not None else np.zeros(300)
    return {"integral": float(total), "area": float(sin_signo), "x": [*xs.tolist(), *xs[::-1].tolist()], "y": [*y1.tolist(), *np.asarray(y0)[::-1].tolist()]}


def tabla(expr, desde, hasta, paso) -> list[dict]:
    if paso <= 0 or hasta <= desde or (hasta - desde) / paso > 2000:
        raise ErrorHoja("La tabla pide desde < hasta y un paso positivo (hasta 2 000 filas)")
    xs = desde + paso * np.arange(int(math.floor((hasta - desde) / paso + 1e-9)) + 1)
    return [{"x": float(x), "y": y} for x, y in zip(xs, _lista(_numerica(expr, X)(xs)))]



def simbolico(expr, que: str, punto: float = 0.0) -> dict:
    """{latex, texto}: el resultado exacto, con los parámetros como letras (a diferencia de las herramientas numéricas)."""
    if que not in SIMBOLICO:
        raise ErrorHoja(f"No conozco la operación «{que}»")
    p = sp.nsimplify(punto, rational=True)
    trabajos = {
        "derivada": lambda: sp.simplify(sp.diff(expr, X)), "derivada2": lambda: sp.simplify(sp.diff(expr, X, 2)), "integral": lambda: sp.integrate(expr, X),
        "simplificar": lambda: sp.simplify(expr), "factorizar": lambda: sp.factor(expr), "desarrollar": lambda: sp.expand(expr), "parciales": lambda: sp.apart(expr, X),
        "resolver": lambda: sp.solveset(expr, X, sp.S.Reals), "limite_inf": lambda: sp.limit(expr, X, sp.oo), "limite_menos": lambda: sp.limit(expr, X, -sp.oo),
        "limite": lambda: sp.limit(expr, X, p, "+-"), "taylor": lambda: sp.series(expr, X, p, 4).removeO(), "elasticidad": lambda: sp.simplify(sp.diff(expr, X) * X / expr)}
    r = _con_tope(trabajos[que])
    if r is None or (isinstance(r, sp.Basic) and r.has(sp.Integral, sp.Limit, sp.ConditionSet)):
        raise ErrorHoja(f"{SIMBOLICO[que]}: no hay una fórmula cerrada (o tarda demasiado); usa las herramientas numéricas")
    izquierda = {"derivada": r"f'(x) = ", "derivada2": r"f''(x) = ", "integral": r"\int f(x)\,dx = ", "resolver": r"x \in ", "limite_inf": r"\lim_{x \to \infty} f(x) = ",
                 "limite_menos": r"\lim_{x \to -\infty} f(x) = ", "limite": r"\lim_{x \to " + sp.latex(p) + "} f(x) = ", "elasticidad": r"\varepsilon(x) = "}.get(que, "f(x) = ")
    return {"latex": izquierda + sp.latex(r) + (" + C" if que == "integral" else ""), "texto": str(r).replace("**", "^"), "funcion": isinstance(r, sp.Expr) and que not in ("resolver",)}
