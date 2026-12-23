"""studio/sim_app/servicios/lenguaje.py — el lenguaje de la calculadora: de una línea de texto a un valor (número, función, punto, lista, texto, lógico o figura).

Objetivo: entender lo que se escribe en GeoGebra (su notación y sus órdenes, en español o en inglés) sin ejecutar código.
Método: la línea se normaliza (^, producto implícito, ², °, ∧, listas entre llaves), se analiza con `ast` y se recorre con una lista
  blanca de nodos. Los números y las funciones son SymPy, con los parámetros como letras; las figuras, números en coma flotante. Una orden
  corriente recibe sus argumentos ya evaluados; una con variable ligada (Secuencia, Curva, Resuelve) recibe el árbol y la liga ella.
Fundamento: doc-técnica (`ast`, SymPy) y decisión de diseño (docs/decisiones.md, 2026-12-23).
Alternativa: `sympy.sympify`. Se descarta: usa `eval`.
Límite: no hay bucles ni definiciones recursivas; los nombres `x`, `y`, `z`, `t` y `e` están reservados.
"""
from __future__ import annotations

import ast
import math
import re
import unicodedata
from dataclasses import dataclass, field

import sympy as sp

X, Y, Z, T = (sp.Symbol(n, real=True) for n in "xyzt")
VARIABLES = {"x": X, "y": Y, "z": Z, "t": T}
CONSTANTES = {"pi": sp.pi, "π": sp.pi, "e": sp.E, "ℯ": sp.E, "grado": sp.pi / 180, "infinito": sp.oo, "Infinity": sp.oo, "ί": sp.I}
LOGICOS = {"true": True, "false": False, "verdadero": True, "falso": False}


def _registro(b, v):
    return sp.log(v, b)


FUNCIONES = {"exp": sp.exp, "ln": sp.log, "log": lambda a, b=None: sp.log(a) if b is None else _registro(a, b), "log10": lambda v: sp.log(v, 10), "lg": lambda v: sp.log(v, 10),
             "log2": lambda v: sp.log(v, 2), "ld": lambda v: sp.log(v, 2), "sqrt": sp.sqrt, "raiz": sp.sqrt, "cbrt": sp.cbrt, "nroot": sp.root, "abs": sp.Abs,
             "sin": sp.sin, "sen": sp.sin, "cos": sp.cos, "tan": sp.tan, "tg": sp.tan, "sec": sp.sec, "csc": sp.csc, "cosec": sp.csc, "cot": sp.cot,
             "asin": sp.asin, "arcsin": sp.asin, "acos": sp.acos, "arccos": sp.acos, "atan": sp.atan, "arctan": sp.atan, "atan2": sp.atan2,
             "sinh": sp.sinh, "senh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "sech": sp.sech, "csch": sp.csch, "coth": sp.coth,
             "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "sign": sp.sign, "sgn": sp.sign, "floor": sp.floor, "ceil": sp.ceiling,
             "round": lambda v, d=0: sp.floor(v * 10**d + sp.Rational(1, 2)) / 10**d, "gamma": sp.gamma, "erf": sp.erf, "beta": sp.beta, "psi": sp.digamma, "zeta": sp.zeta,
             "factorial": sp.factorial, "real": sp.re, "imaginary": sp.im, "arg": sp.arg, "conjugate": sp.conjugate, "fractionalPart": lambda v: v - sp.floor(v)}
_COMPARAR = {ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge}
_INVERSA = {ast.Eq: "==", ast.NotEq: "!="}


class ErrorHoja(ValueError):
    """La línea no se entiende o no se puede calcular; el mensaje va a la ventana."""


class Falta(Exception):
    """Un nombre que no define ninguna línea: se añade como parámetro."""


class Espera(Exception):
    """Un nombre que define otra línea que aún no se ha leído."""


@dataclass
class Objeto:
    """Lo que vale una línea. `clase` dice cómo se dibuja; `expr`, su expresión; `datos`, sus números si es una figura."""
    clase: str
    nombre: str = ""
    expr: object = None
    libre: bool = False                                   # se puede arrastrar
    datos: dict = field(default_factory=dict)


CON_VALOR = ("area", "rectangulos")                       # figuras que además valen un número: una integral, un histograma
ORDENES: dict = {}                                        # nombre plano → (función, ¿recibe el árbol?)
USOS: dict = {}                                           # nombre en español → cómo se escribe


def plano(nombre: str) -> str:
    """El nombre sin tildes ni mayúsculas, para que «Polígono», «Poligono» y «polygon» se encuentren."""
    return unicodedata.normalize("NFKD", nombre).encode("ascii", "ignore").decode().lower().replace("_", "")


def orden(uso: str, *otros: str, arbol: bool = False):
    """Registra una orden: `uso` es su forma en español («Secuencia(expr, k, desde, hasta)»); `otros`, sus demás nombres."""
    nombre = uso.split("(")[0]

    def registrar(f):
        USOS[nombre] = uso
        for n in {plano(q) for q in (nombre, *otros)}:
            assert n not in ORDENES, n                     # dos órdenes con el mismo nombre se taparían
            ORDENES[n] = (f, arbol, nombre)
        return f
    return registrar


# --- texto -------------------------------------------------------------------------------------------------------
_CAMBIOS = (("^", "**"), ("·", "*"), ("×", "*"), ("⋅", "*"), ("−", "-"), ("≤", "<="), ("≥", ">="), ("≠", "!="), ("≟", "=="), ("²", "**2"), ("³", "**3"), ("⁴", "**4"), (":=", "="), ("∞", "infinito"))
_NOM = r"[^\W\d]\w*"


def normalizar(texto: str) -> str:
    """La línea en notación de Python; los textos entre comillas no se tocan."""
    textos = []

    def guardar(m):
        textos.append(m.group(1))
        return f" _s{len(textos) - 1}_ "
    t = re.sub(r'"([^"]*)"', guardar, str(texto).strip())
    for a, b in _CAMBIOS:
        t = t.replace(a, b)
    t = re.sub(r"\*\s*°", "°", t)
    t = re.sub(r"([\w)])\s*°", r"\1*grado", t).replace("°", "grado")
    t = re.sub(r"_\{(\w+)\}", r"_\1", t)
    t = re.sub(r"\b(" + _NOM + r")('+)\s*\(", lambda m: f"D{len(m.group(2))}_{m.group(1)}(", t)
    t = re.sub(r"\b(" + _NOM + r")('+)", lambda m: m.group(1) + "_" + "p" * len(m.group(2)), t)              # B' es un nombre
    t = re.sub(r"\b([A-Z]{1,2}\d+)\s*:\s*([A-Z]{1,2}\d+)\b", lambda m: "{" + ", ".join(celdas(m.group(1), m.group(2))) + "}", t)
    t = re.sub(r"(?<![\w.])(\d+\.?\d*|\.\d+)\s*(?![eE][-+]?\d)(?=[^\W\d]|\()", r"\1*", t)
    t = re.sub(r"\)\s*(?=[\w(])", lambda m: ")" if _aplica(t, m.start()) else ")*", t)
    t = re.sub(r"(?<=\w)\s+(?=[\w(])", "*", t)
    t = re.sub(r"(?<![<>=!])=(?!=)", "==", t)
    for a, b in (("∧", " and "), ("&&", " and "), ("∨", " or "), ("||", " or "), ("¬", " not ")):
        t = t.replace(a, b)
    t = re.sub(r"!(?!=)", " not ", t) if re.search(r"(^|[(,{&|]|and|or)\s*!(?!=)", t) else re.sub(r"(\w+|\([^()]*\))\s*!(?!=)", r"factorial(\1)", t)
    return re.sub(r"_s(\d+)_", lambda m: " " + repr(textos[int(m.group(1))]) + " ", t).strip()


def _aplica(t: str, i: int) -> bool:
    """Si lo que sigue al paréntesis t[i] se aplica a lo anterior —Derivada(f)(2), M(1)(2)— en vez de multiplicarlo —f(x)(x + 1)—."""
    m, k, j = re.match(r"\)\(\s*-?[\d.]+\s*\)(?!\s*\*\*)", t[i:]), 0, i
    if not m:
        return False
    for j in range(i, -1, -1):
        k += (t[j] == ")") - (t[j] == "(")
        if k == 0:
            break
    nombre = re.search(r"([^\W\d]\w*)$", t[:j])
    return bool(nombre and nombre.group(1)[0].isupper())


def celdas(a: str, b: str) -> list[str]:
    """Los nombres de un rango de celdas (A1:B3), por filas."""
    def partes(c):
        m = re.match(r"([A-Z]+)(\d+)", c)
        col = 0
        for q in m.group(1):
            col = col * 26 + ord(q) - 64
        return col, int(m.group(2))

    def letra(n):
        s = ""
        while n:
            n, r = divmod(n - 1, 26)
            s = chr(65 + r) + s
        return s
    (c1, f1), (c2, f2) = partes(a), partes(b)
    if (abs(c2 - c1) + 1) * (abs(f2 - f1) + 1) > 2000:
        raise ErrorHoja("El rango de celdas es demasiado grande")
    return [f"{letra(c)}{f}" for f in range(min(f1, f2), max(f1, f2) + 1) for c in range(min(c1, c2), max(c1, c2) + 1)]


def simbolo(nombre: str):
    return sp.Symbol(nombre, real=True)


def analizar(texto: str):
    if len(texto) > 6000:
        raise ErrorHoja("La línea es demasiado larga")
    try:
        return ast.parse(normalizar(texto), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as e:
        raise ErrorHoja("No entiendo esa línea: revisa los paréntesis y los operadores") from e


# --- evaluar -----------------------------------------------------------------------------------------------------
class Contexto:
    """El entorno en que se evalúa una línea: los objetos ya leídos, los nombres que otras líneas definen y los ligados por una orden."""

    def __init__(self, entorno: dict, definidos: dict, hoja=None, ligados: dict | None = None):
        self.en, self.de, self.hoja, self.ligados = entorno, definidos, hoja, ligados or {}
        self.usados: dict = {}                             # los objetos que la línea nombra: si no cambian, la línea tampoco

    def con(self, **ligados) -> "Contexto":
        c = Contexto(self.en, self.de, self.hoja, {**self.ligados, **ligados})
        c.usados = self.usados
        return c

    # --- a números
    def parametros(self) -> dict:
        return {simbolo(k): o.expr for k, o in self.en.items() if o.clase == "parametro"}

    def fijo(self, v):
        """La expresión con los parámetros en su valor."""
        if not isinstance(v, sp.Basic):
            raise ErrorHoja("Aquí va un número o una expresión")
        return v.subs(self.parametros()) if v.free_symbols else v

    def n(self, v) -> float:
        """Un número real, o un error."""
        if isinstance(v, bool):
            return float(v)
        if isinstance(v, Objeto) and v.clase in ("segmento", "arco", "poligono", "vector", "circulo"):       # un segmento vale su longitud; un polígono, su área
            from sim_app.servicios import figuras
            return figuras.medida(v)
        e = self.fijo(v.expr if isinstance(v, Objeto) and v.clase in CON_VALOR else v)
        try:
            r = complex(e.evalf())
        except (TypeError, ValueError) as err:
            raise ErrorHoja("Aquí va un número, y eso depende de " + ", ".join(sorted(map(str, e.free_symbols))) if e.free_symbols else "Ese valor no es un número") from err
        if abs(r.imag) > 1e-9 * (1 + abs(r.real)) or math.isnan(r.real):
            raise ErrorHoja("Ese valor no es un número real")
        return r.real

    def ent(self, v) -> int:
        r = self.n(v)
        if abs(r - round(r)) > 1e-9:
            raise ErrorHoja("Aquí va un número entero")
        return round(r)

    def p(self, v) -> tuple:
        """Un punto (2 o 3 coordenadas) en números."""
        if isinstance(v, Objeto) and v.clase == "vector":
            return tuple(b - a for a, b in zip(v.datos["p"], v.datos["q"]))
        if isinstance(v, list) and len(v) == 1:
            v = v[0]
        if not isinstance(v, tuple):
            raise ErrorHoja("Aquí va un punto")
        return tuple(self.n(c) for c in v)

    def cierto(self, v) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, (sp.logic.boolalg.Boolean, sp.core.relational.Relational)):
            r = v.subs(self.parametros())
            if isinstance(r, sp.Eq):
                d = sp.N(r.lhs - r.rhs)
                if d.is_number:
                    return abs(complex(d)) < 1e-9
            if r in (sp.true, sp.false):
                return bool(r)
            r = sp.simplify(r)
            if r in (sp.true, sp.false):
                return bool(r)
        raise ErrorHoja("Aquí va una condición que sea verdadera o falsa")

    # --- valores
    def valor(self, texto: str):
        return self.ver(analizar(texto))

    def buscar(self, nombre: str):
        if nombre in self.en:
            self.usados[nombre] = self.en[nombre]
            return self.en[nombre]
        if self.de.get(nombre):
            raise Espera(nombre)
        if "\0" + nombre in self.de:
            raise ErrorHoja(f"«{nombre}» viene de una línea con error")
        raise Falta(nombre)

    def ver(self, n):
        """Un nodo del árbol como valor."""
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool) or v is None or isinstance(v, (bytes, complex)) or v is Ellipsis:
                raise ErrorHoja("La línea usa algo que la calculadora no admite")
            return v if isinstance(v, str) else sp.Integer(v) if isinstance(v, int) else sp.nsimplify(repr(v), rational=True)
        if isinstance(n, ast.Name):
            return self._nombre(n.id)
        if isinstance(n, ast.Tuple):
            if len(n.elts) not in (2, 3):
                raise ErrorHoja("Un punto tiene dos o tres coordenadas: (x, y)")
            return tuple(self.expr(q) for q in n.elts)
        if isinstance(n, ast.Set):
            salida = []
            for q in n.elts:
                v = self.ver(q)
                if isinstance(v, list) and isinstance(q, ast.Call) and plano(getattr(q.func, "id", "")) in ("intersect", "interseca") and len(n.elts) == 1:
                    salida += v                           # {Interseca(c, d)}: la lista de los cortes, no una lista de listas
                else:
                    salida.append(v)
            return salida
        if isinstance(n, ast.Dict) and not n.keys:
            return []
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.Not):
                v = self.ver(n.operand)
                return sp.Not(v) if isinstance(v, sp.Basic) and v.free_symbols & set(VARIABLES.values()) else not self.cierto(v)
            v = self.ver(n.operand)
            return self.operar(ast.Mult(), sp.Integer(-1), v) if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            return self.operar(n.op, self.ver(n.left), self.ver(n.right))
        if isinstance(n, ast.BoolOp):
            vs = [self.ver(q) for q in n.values]
            if all(isinstance(v, bool) or not (v.free_symbols & set(VARIABLES.values())) for v in vs if isinstance(v, (bool, sp.Basic))):
                cs = [self.cierto(v) for v in vs]
                return all(cs) if isinstance(n.op, ast.And) else any(cs)
            return (sp.And if isinstance(n.op, ast.And) else sp.Or)(*vs)
        if isinstance(n, ast.Compare):
            return self._comparar(n)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords and not any(isinstance(a, ast.Starred) for a in n.args):
            return self._llamar(n.func.id, n.args)
        if isinstance(n, ast.Call) and not n.keywords and len(n.args) in (2, 3) and isinstance(n.func, (ast.Set, ast.Call)):       # {{1, 2}, {3, 4}} (1, 1)
            return self.operar(ast.Mult(), self.ver(n.func), tuple(self.expr(a) for a in n.args))
        if isinstance(n, ast.Call) and not n.keywords and len(n.args) == 1:                       # f(x)(x + 1): un producto
            f, a = self.ver(n.func), self.ver(n.args[0])
            de_orden = isinstance(n.func, ast.Call) and isinstance(n.func.func, ast.Name) and n.func.func.id not in FUNCIONES and plano(n.func.func.id) in ORDENES
            if de_orden and isinstance(f, sp.Expr) and X in f.free_symbols and isinstance(a, sp.Expr) and X not in a.free_symbols:
                return f.subs(X, a)                       # Derivada(x^3)(2): la función que da la orden, en 2
            if isinstance(f, list) and isinstance(a, sp.Expr):
                i = self.ent(a)                           # M(1)(2): el segundo de la primera fila
                if not 1 <= i <= len(f):
                    raise ErrorHoja(f"La lista tiene {len(f)} elementos y se pidió el {i}")
                return f[i - 1]
            return self.operar(ast.Mult(), f, a)
        raise ErrorHoja("La línea usa algo que la calculadora no admite")

    def expr(self, n):
        v = self.ver(n) if isinstance(n, ast.AST) else n
        if isinstance(v, Objeto):
            v = v.expr if v.clase in CON_VALOR else sp.Float(self.n(v))
        if not isinstance(v, sp.Expr):
            raise ErrorHoja("Aquí va un número o una expresión, no un punto ni una condición")
        return v

    def _nombre(self, nombre):
        if nombre in self.ligados:
            return self.ligados[nombre]
        if nombre in VARIABLES:
            return VARIABLES[nombre]
        if nombre in CONSTANTES:
            return CONSTANTES[nombre]
        if nombre in LOGICOS:
            return LOGICOS[nombre]
        if nombre in ("xAxis", "EjeX", "ejeX"):
            return Objeto("recta", datos={"p": (0.0, 0.0), "d": (1.0, 0.0)})
        if nombre in ("yAxis", "EjeY", "ejeY"):
            return Objeto("recta", datos={"p": (0.0, 0.0), "d": (0.0, 1.0)})
        if nombre not in self.en and not self.de.get(nombre) and (nombre in FUNCIONES or (plano(nombre) in ORDENES and nombre[:1].isupper() and len(nombre) > 2)):
            raise ErrorHoja(f"A {nombre} le falta su argumento: {USOS.get(ORDENES[plano(nombre)][2], nombre + '(…)') if plano(nombre) in ORDENES else nombre + '(…)'}")
        return self.contenido(self.buscar(nombre), nombre)

    @staticmethod
    def contenido(o: Objeto, nombre: str = ""):
        """Lo que vale un objeto al nombrarlo: el parámetro es su letra; una función, su expresión; una figura, ella misma."""
        if o.clase == "parametro":
            return simbolo(nombre or o.nombre)
        return o.expr if o.clase in ("funcion", "funcion2", "valor", "punto", "punto3", "lista", "texto", "logico", "ecuacion", "parametrica", "parametrica3") else o

    def operar(self, op, a, b):
        """La aritmética de números, puntos, listas, matrices y textos."""
        if isinstance(a, str) or isinstance(b, str):
            if isinstance(op, (ast.Add, ast.Mult)):       # "x=" l(t): un texto junto a un valor también se une
                return self.escribir(a) + self.escribir(b)
            raise ErrorHoja("Un texto solo se une con +")
        a, b = (tuple(sp.Float(c) for c in self.p(v)) if isinstance(v, Objeto) and v.clase == "vector" else sp.Float(self.n(v)) if isinstance(v, Objeto) and v.clase in ("segmento", "arco", "poligono", "circulo") else v
                for v in (a, b))
        a, b = (v.expr if isinstance(v, Objeto) and v.clase in CON_VALOR else v for v in (a, b))
        a, b = (sp.Integer(int(v)) if isinstance(v, bool) else v for v in (a, b))
        if isinstance(a, list) or isinstance(b, list):
            if es_matriz(a) and es_matriz(b) and isinstance(op, ast.Mult):
                return de_matriz(a_matriz(a) * a_matriz(b))
            if es_matriz(a) and isinstance(op, ast.Pow):
                return de_matriz(a_matriz(a) ** self.ent(b))
            if es_matriz(a) and isinstance(b, tuple) and isinstance(op, ast.Mult):
                return tuple(a_matriz(a) * sp.Matrix(b))
            if isinstance(a, list) and isinstance(b, list):
                if len(a) != len(b):
                    raise ErrorHoja("Las dos listas deben tener el mismo largo")
                return [self.operar(op, p, q) for p, q in zip(a, b)]
            return [self.operar(op, p, b) for p in a] if isinstance(a, list) else [self.operar(op, a, q) for q in b]
        if isinstance(a, tuple) or isinstance(b, tuple):
            if isinstance(a, tuple) and isinstance(b, tuple):
                if len(a) != len(b):
                    a, b = ((*v, sp.Integer(0)) if len(v) == 2 else v for v in (a, b))
                if isinstance(op, ast.Add):
                    return tuple(p + q for p, q in zip(a, b))
                if isinstance(op, ast.Sub):
                    return tuple(p - q for p, q in zip(a, b))
                if isinstance(op, ast.Mult):
                    return sum((p * q for p, q in zip(a, b)), sp.Integer(0))              # el producto escalar
            elif isinstance(op, ast.Mult):
                k, p = (b, a) if isinstance(a, tuple) else (a, b)
                return tuple(self.expr(k) * c for c in p)
            elif isinstance(op, ast.Div) and isinstance(a, tuple):
                return tuple(c / self.expr(b) for c in a)
            raise ErrorHoja("Esa operación no se hace con puntos")
        a, b = self.expr(a), self.expr(b)
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            if b == 0:
                raise ErrorHoja("Hay una división entre cero")
            return a / b
        if isinstance(op, ast.Pow):
            if a.is_number and b.is_number and abs(complex(b)) > 1000:
                raise ErrorHoja("Ese exponente es demasiado grande")
            return a ** b
        raise ErrorHoja("La línea usa un operador que la calculadora no admite")

    def _comparar(self, n):
        vs = [self.ver(q) for q in (n.left, *n.comparators)]
        partes = []
        for o, a, b in zip(n.ops, vs, vs[1:]):
            if type(o) in _INVERSA:
                if isinstance(a, sp.Expr) and isinstance(b, sp.Expr) and (a.free_symbols | b.free_symbols) - set(self.parametros()):
                    partes.append(sp.Eq(a, b, evaluate=False) if isinstance(o, ast.Eq) else sp.Ne(a, b))
                else:
                    r = self.iguales(a, b)
                    partes.append(r if isinstance(o, ast.Eq) else not r)
            elif type(o) in _COMPARAR:
                partes.append(_COMPARAR[type(o)](self.expr(a), self.expr(b)))
            else:
                raise ErrorHoja("La línea usa una comparación que la calculadora no admite")
        return partes[0] if len(partes) == 1 else sp.And(*partes) if any(isinstance(p, sp.Basic) for p in partes) else all(partes)

    def iguales(self, a, b) -> bool:
        if isinstance(a, (str, bool)) or isinstance(b, (str, bool)):
            return a == b
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return type(a) is type(b) and len(a) == len(b) and all(self.iguales(p, q) for p, q in zip(a, b))
        if isinstance(a, Objeto) and isinstance(b, Objeto) and a.clase == b.clase:
            from sim_app.servicios import figuras
            return figuras.iguales(a, b)
        x, y = self.n(a), self.n(b)
        return abs(x - y) <= 1e-9 * max(1, abs(x), abs(y))

    def _llamar(self, f, nodos):
        plan = plano(f)
        if f in self.ligados and len(nodos) == 1:
            return self.operar(ast.Mult(), self.ligados[f], self.ver(nodos[0]))
        definido = f in self.en or bool(self.de.get(f))
        if f in ("x", "y", "z") and len(nodos) == 1:
            v = self.ver(nodos[0])
            if isinstance(v, Objeto) and v.clase == "vector":
                v = tuple(sp.Float(c) for c in self.p(v))
            if isinstance(v, tuple):
                i = "xyz".index(f)
                return v[i] if i < len(v) else sp.Integer(0)
            return VARIABLES[f] * self.expr(v)
        if f in ("t", *CONSTANTES) and len(nodos) == 1:
            return (VARIABLES | CONSTANTES)[f] * self.expr(nodos[0])
        if not definido and plan in ("si", "if"):
            return self._si(nodos)
        if not definido and f in FUNCIONES:
            vs = [self.ver(a) for a in nodos]
            if len(vs) == 1 and isinstance(vs[0], list):                                    # una función sobre una lista
                return [self._funcion(f, [q]) for q in vs[0]]
            if f == "abs" and len(vs) == 1 and isinstance(vs[0], tuple):
                return sp.sqrt(sum((c**2 for c in vs[0]), sp.Integer(0)))
            return self._funcion(f, vs)
        if not definido and plan in ORDENES:
            g, arbol, nombre = ORDENES[plan]
            try:
                return g(self, *(nodos if arbol else [self.ver(a) for a in nodos]))
            except ErrorHoja:
                raise
            except (TypeError, IndexError, AttributeError, KeyError) as e:
                raise ErrorHoja(f"{nombre} se usa así: {USOS[nombre]}") from e
            except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError, NotImplementedError) as e:
                raise ErrorHoja(f"{nombre}: no se puede calcular con esos datos") from e
        m = re.match(r"^D(\d)_(.+)$", f)
        real = m.group(2) if m else f
        if real not in self.en and not self.de.get(real) and "\0" + real not in self.de and (m or (len(nodos) == 1 and isinstance(nodos[0], ast.Name) and nodos[0].id == "x") or len(nodos) > 1):
            if not m and real[:1].isupper() and len(real) > 3:
                raise ErrorHoja(f"No conozco la orden «{real}»")
            raise ErrorHoja(f"Falta definir {real}(x)")
        o = self.buscar(real)
        args = [self.ver(a) for a in nodos]
        if len(args) == 1 and isinstance(args[0], tuple) and o.clase in ("funcion", "funcion2"):
            args = list(args[0])                                                            # f(P): f(x(P), y(P))
        if o.clase in ("funcion", "funcion2"):
            e = sp.diff(o.expr, X, int(m.group(1))) if m else o.expr
            if len(args) == 1 and isinstance(args[0], list):
                return [e.subs(X, self.expr(a)) for a in args[0]]
            return e.subs(dict(zip((X, Y, Z), [self.expr(a) for a in args])), simultaneous=True)
        if o.clase == "lista":
            v = o.expr
            for a in args:
                i = self.ent(a)
                if not isinstance(v, list) or not 1 <= i <= len(v):
                    raise ErrorHoja(f"«{real}» no tiene el elemento {i}")
                v = v[i - 1]
            return v
        if o.clase in ("parametrica", "parametrica3") and len(args) == 1:
            return tuple(c.subs(T, self.expr(args[0])) for c in o.expr)
        if o.clase in ("parametro", "valor") and args:
            return self.contenido(o, f) * self.expr(args[0]) if len(args) == 1 else self.contenido(o, f)       # a(x + 1), un producto; e(x, y), una constante
        raise ErrorHoja(f"«{f}» no es una función de {len(args)} variable(s)")

    def _funcion(self, f, vs):
        try:
            return FUNCIONES[f](*[self.expr(v) for v in vs])
        except TypeError as e:
            raise ErrorHoja(f"{f} no lleva {len(vs)} argumento(s)") from e

    def _si(self, nodos):
        """si(condición, valor, …, si no): por tramos si la condición depende de x; si no, solo se mira la rama que toca."""
        if len(nodos) < 2:
            raise ErrorHoja("si se usa así: si(x < 2, x, 4)")
        pares, resto = [], None
        for i in range(0, len(nodos) - 1, 2):
            c = self.ver(nodos[i])
            if isinstance(c, sp.Basic) and c.free_symbols & set(VARIABLES.values()):
                pares.append((self.expr(nodos[i + 1]), c))
            elif self.cierto(c):
                if not pares:
                    return self.ver(nodos[i + 1])
                resto = self.expr(nodos[i + 1])
                break
        else:
            if len(nodos) % 2:
                v = self.ver(nodos[-1])
                if not pares:
                    return v
                resto = self.expr(v)
        if not pares:
            return sp.nan
        return sp.Piecewise(*pares, (sp.nan if resto is None else resto, True))

    # --- escribir un valor
    def escribir(self, v, latex: bool = False) -> str:
        """Un valor como texto (en LaTeX si se pide): lo que se une a una cadena o se ve junto a la línea."""
        if isinstance(v, str):
            return v
        if isinstance(v, bool):
            return "verdadero" if v else "falso"
        if isinstance(v, list):
            return (r"\{" if latex else "{") + ", ".join(self.escribir(q, latex) for q in v) + (r"\}" if latex else "}")
        if isinstance(v, tuple):
            return "(" + ", ".join(self.escribir(q, latex) for q in v) + ")"
        if isinstance(v, Objeto):
            if v.clase in ("segmento", "arco", "poligono", *CON_VALOR):
                return cifra(self.n(v))
            from sim_app.servicios import figuras
            return figuras.ecuacion(v)
        if isinstance(v, sp.Eq):
            return f"{self.escribir(v.lhs, latex)} = {self.escribir(v.rhs, latex)}"
        e = self.fijo(v) if isinstance(v, sp.Basic) else v
        if isinstance(e, sp.Expr) and not e.free_symbols and e.is_number and not (latex and (e.is_Rational or not e.is_Float) and e.count_ops() < 6 and not e.has(sp.Float)):
            try:
                return cifra(float(e))
            except TypeError:
                pass
        if isinstance(e, sp.Expr) and e.has(sp.I) and not e.free_symbols and not latex:
            a, b = (float(q) for q in e.evalf().as_real_imag())
            return (cifra(a) if abs(a) > 1e-12 else "") + (" + " if b > 0 and abs(a) > 1e-12 else " - " if abs(a) > 1e-12 else "" if b > 0 else "-") + ("" if abs(abs(b) - 1) < 1e-12 else cifra(abs(b)) + " ") + "i"
        return sp.latex(e) if latex else str(e).replace("**", "^")


def cifra(v: float, c: int = 5) -> str:
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    return f"{0.0 if abs(v) < 1e-12 else v:.{c}g}"


# --- matrices: listas de listas del mismo largo --------------------------------------------------------------------
def es_matriz(v) -> bool:
    return isinstance(v, list) and bool(v) and all(isinstance(f, list) and f and len(f) == len(v[0]) and all(isinstance(c, sp.Expr) for c in f) for f in v)


def a_matriz(v):
    if not es_matriz(v):
        raise ErrorHoja("Aquí va una matriz: {{1, 2}, {3, 4}}")
    return sp.Matrix(v)


def de_matriz(m) -> list:
    return [[m[i, j] for j in range(m.cols)] for i in range(m.rows)]
