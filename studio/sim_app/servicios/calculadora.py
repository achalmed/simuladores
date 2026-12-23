"""studio/sim_app/servicios/calculadora.py — la hoja de la calculadora: sus líneas, sus parámetros, lo que se dibuja en el plano y en el espacio, y lo que mide.

Objetivo: la entrada algebraica de GeoGebra dentro del studio (funciones, ecuaciones, puntos, construcciones, listas, matrices, textos,
  celdas y cuerpos), con deslizadores para lo que falta por definir.
Método: el orden de las líneas no importa: se leen las que ya se pueden hasta que no queda ninguna. El lenguaje es de `lenguaje`, las órdenes
  de `ordenes` y `figuras`, y el cálculo con números de `numerico`.
Fundamento: doc-técnica (SymPy, contourpy) y decisión de diseño (docs/decisiones.md, 2026-12-23).
Alternativa: incrustar GeoGebra. Se descarta: otro programa, con otro formato y sin los modelos del laboratorio.
Límite: la calculadora explora: un resultado suyo no es un modelo verificado del laboratorio. No hay tortuga, sonido ni modo examen.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from sim_app.servicios import figuras as fig
from sim_app.servicios import numerico as num
from sim_app.servicios import ordenes as _ordenes  # noqa: F401  (registra las órdenes)
from sim_app.servicios.calculadora_datos import EJEMPLOS, ROLES, SIMBOLICO  # noqa: F401
from sim_app.servicios.lenguaje import CONSTANTES, FUNCIONES, ORDENES, USOS, VARIABLES, T, X, Y, Z, Contexto, ErrorHoja, Espera, Falta, Objeto, analizar, cifra, plano, simbolo  # noqa: F401
from sim_app.servicios.numerico import area, ceros, extremos, inflexiones, intersecciones, raices, simbolico, tabla, tangente, trayectoria  # noqa: F401

VISTA = (-10.0, 10.0, -7.0, 7.0)
EN_3D = ("funcion2", "nivel", "superficie", "esfera", "solido", "plano", "implicita3", "parametrica3", "punto3", "trazo3", "recta3")
_PARAMETRO = re.compile(r"\s*([^\W\d]\w*)\s*=\s*([-+−]?\s*(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")
_FUNCION = re.compile(r"^([^\W\d]\w*'*)\s*\(\s*([^\W\d]\w*(?:\s*,\s*[^\W\d]\w*){0,2})\s*\)$")


def _es_parametro(texto: str):
    return _PARAMETRO.match(texto) if not re.match(r"\s*[xyzt]\s*=", texto) else None


def _limpio(nombre: str) -> str:
    """El nombre como lo ve el lenguaje: sin llaves en el subíndice y con las comillas como `_p`."""
    n = re.sub(r"_\{(\w+)\}", r"_\1", nombre.strip())
    return re.sub(r"'+$", lambda m: "_" + "p" * len(m.group()), n)


def con_nombre(texto: str):
    """(nombre, ecuación) de una ecuación con nombre («r: y = 2x + 1»), o ("", texto)."""
    m = re.match(r"^\s*([^\W\d][\w{}]*'*)\s*:(?!=)\s*(.+)$", texto, re.S)
    return (m.group(1), m.group(2)) if m and partir(m.group(2))[0] is not None else ("", texto)


def partir(texto: str):
    """(izquierda, derecha) por el = principal de la línea, o (None, texto) si no lo hay."""
    t, hondo, comillas = texto.replace(":=", "="), 0, False
    donde = []
    for i, q in enumerate(t):
        if q == '"':
            comillas = not comillas
        elif not comillas:
            hondo += (q in "([{") - (q in ")]}")
            if q == "=" and hondo == 0 and t[i - 1:i] not in ("<", ">", "!", "=") and t[i + 1:i + 2] != "=":
                donde.append(i)
    if len(donde) > 1:
        raise ErrorHoja("Una línea lleva un solo signo =")
    return (t[:donde[0]].strip(), t[donde[0] + 1:].strip()) if donde else (None, t.strip())


@dataclass
class Hoja:
    """Las líneas ({texto, visible, rol} y, si se piden, `si`, `rastro` y `nota`), los rangos de los parámetros y la vista."""
    lineas: list = field(default_factory=list)
    rangos: dict = field(default_factory=dict)
    objetos: list = field(default_factory=list)
    errores: list = field(default_factory=list)
    _vista: tuple = VISTA
    semilla: int = 1
    carpeta: str = ""                                     # donde se busca una imagen citada por su nombre

    def __post_init__(self):
        self._entorno, self._definidos, self._leidas, self._linea, self._tiradas, self._miro = {}, {}, {}, 0, 0, False

    # leer la vista o el azar deja dicho que la línea depende de ellos (`_leer`)
    @property
    def vista(self) -> tuple:
        self._miro = True
        return self._vista

    @vista.setter
    def vista(self, v) -> None:
        self._vista = tuple(v)

    # --- editar
    def agregar(self, texto: str) -> int:
        self.lineas.append({"texto": texto.strip(), "visible": True, "rol": ROLES[sum(1 for q in self.lineas if not _es_parametro(q["texto"])) % len(ROLES)]})
        self.calcular()
        return len(self.lineas) - 1

    def fijar(self, nombre: str, texto: str) -> None:
        """Reescribe la línea que define `nombre`, o la añade."""
        for q in self.lineas:
            izq = _izquierda(q["texto"])
            if izq and _limpio(izq.split("(")[0]) == _limpio(nombre):
                q["texto"] = f"{izq} = {texto}"
                return
        self.lineas.append({"texto": f"{nombre} = {texto}", "visible": True, "rol": ROLES[len(self.lineas) % len(ROLES)]})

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
            except Falta as f:
                self.lineas.append({"texto": f"{f.args[0]} = 1", "visible": True, "rol": "gris"})
        raise ErrorHoja("Hay demasiados nombres sin definir en una sola línea")

    def _leer(self) -> None:
        n = len(self.lineas)
        antes, ahora = getattr(self, "_leidas", {}), {}      # lo que no cambió no se vuelve a calcular
        self.objetos, self.errores = [None] * n, [""] * n
        izqs = [_izquierda(q["texto"]) for q in self.lineas]
        nombres = [_limpio(i.split("(")[0]) if i and re.match(r"^[^\W\d][\w{}]*'*\s*(\(|$)", i) else "" for i in izqs]
        definidos = {}
        for m in nombres:
            if m and m not in VARIABLES:
                definidos[m] = definidos.get(m, 0) + 1
        entorno, pendientes = {}, [i for i in range(n) if self.lineas[i]["texto"].strip()]
        while pendientes:                                  # el orden de las líneas no importa: se resuelven las que ya se pueden
            quedan = []
            for i in pendientes:
                try:
                    texto = self.lineas[i]["texto"]
                    self._linea, self._tiradas, self._miro = i, 0, False
                    v = antes.get(texto)
                    if v and all(entorno.get(k) is q for k, q in v[1].items()) and v[2] in (None, self._vista) and v[3] in (None, (self.semilla, i)):
                        o = v[0]
                    elif v and any(k not in entorno and definidos.get(k) for k in v[1]):
                        raise Espera(texto)
                    else:
                        c = Contexto(entorno, definidos, self)
                        o = entender(texto, c)
                        v = (o, c.usados, self._vista if self._miro else None, (self.semilla, i) if self._tiradas else None)
                    ahora[texto] = v
                    if o.nombre and definidos.get(o.nombre, 0) > 1 and o.nombre in entorno:
                        raise ErrorHoja(f"«{o.nombre}» ya está definido en otra línea")
                    self.objetos[i] = o
                    if o.nombre:
                        entorno[o.nombre] = o
                except Espera:
                    quedan.append(i)
                except (ErrorHoja, RecursionError) as e:
                    self.errores[i] = str(e) if isinstance(e, ErrorHoja) else "La línea es demasiado complicada"
                    if nombres[i] and nombres[i] not in entorno:
                        definidos.pop(nombres[i], None)
                        definidos.setdefault("\0" + nombres[i], 1)            # para no convertir en parámetro lo que falló
            if len(quedan) == len(pendientes):
                for i in quedan:
                    self.errores[i] = "Depende de sí misma o de una línea con error"
                break
            pendientes = quedan
        self._leidas = ahora
        self._entorno, self._definidos = entorno, definidos

    def contexto(self) -> Contexto:
        return Contexto(self._entorno, self._definidos, self)

    def se_ve(self, i: int) -> bool:
        """¿La línea se dibuja? Su casilla y, si la tiene, su condición."""
        q = self.lineas[i]
        if not q["visible"] or self.objetos[i] is None:
            return False
        if q.get("si"):
            try:
                c = self.contexto()
                return c.cierto(c.valor(q["si"]))
            except (ErrorHoja, Falta, Espera):
                return True
        return True

    def azar(self):
        """Un generador para cada tirada de la hoja: el mismo resultado mientras no se pida otro (`semilla`)."""
        self._tiradas += 1
        return np.random.default_rng([self.semilla, getattr(self, "_linea", 0), self._tiradas])

    def _copia(self, sin: tuple = ()) -> "Hoja":
        h = Hoja([dict(q) for q in self.lineas if not any(plano(s) in plano(q["texto"]) for s in sin)], dict(self.rangos), _vista=self._vista, semilla=self.semilla, carpeta=self.carpeta)
        h._tiradas, h._leidas = 0, dict(getattr(self, "_leidas", {}))
        return h

    def recorrer(self, punto: str, nombre: str, pasos: int = 90) -> list[tuple]:
        """Las posiciones de `punto` cuando `nombre` (un parámetro, o un punto puesto con PuntoEn) recorre su rango."""
        h = self._copia(("LugarGeométrico", "Locus", "Demuestra", "Prove", "Envolvente("))
        linea = next((q for q in h.lineas if _limpio((_izquierda(q["texto"]) or "").split("(")[0]) == nombre), None)
        if linea is None:
            raise ErrorHoja(f"No encuentro «{nombre}»")
        m = re.match(r"^(.*,\s*)([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*\)\s*$", linea["texto"]) if not _es_parametro(linea["texto"]) else None
        if not _es_parametro(linea["texto"]) and not m:
            raise ErrorHoja(f"«{nombre}» debe ser un parámetro o un punto puesto con PuntoEn")
        lo, hi = (0.0, 1.0) if m else (self.rangos.get(nombre) or [-5.0, 5.0])[:2]
        ps = []
        for k in range(pasos + 1):
            v = lo + (hi - lo) * k / pasos
            linea["texto"] = f"{m.group(1)}{v:.10g})" if m else f"{nombre} = {v:.10g}"
            h._leer()
            o = h._entorno.get(punto)
            if o is not None and o.clase == "punto":
                try:
                    ps.append(h.contexto().p(o.expr)[:2])
                except ErrorHoja:
                    continue
        if len(ps) < 2:
            raise ErrorHoja(f"«{punto}» no es un punto que dependa de «{nombre}»")
        return ps

    def sacudir(self, nodo) -> bool:
        """¿Hay alguna posición de los puntos libres en que la relación falla? (25 posiciones al azar)."""
        h, rng = self._copia(("Demuestra", "Prove")), np.random.default_rng(7)
        libres = [q for q in h.lineas if re.search(r"=\s*\(\s*[-+]?[\d.]+\s*,\s*[-+]?[\d.]+\s*\)\s*$", q["texto"])]
        for _ in range(25):
            for q in libres:
                q["texto"] = q["texto"].split("=")[0] + f"= ({rng.uniform(-6, 6):.6f}, {rng.uniform(-6, 6):.6f})"
            h._leer()
            try:
                c = h.contexto()
                if not c.cierto(c.ver(nodo)):
                    return True
            except (ErrorHoja, Falta, Espera):
                continue                                   # una posición degenerada no dice nada
        return False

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
        return {simbolo(k): v for k, v in self.valores().items()}

    def texto_de(self, i: int) -> str:
        """Lo que vale la línea, para verlo junto a ella; vacío si ya se lee en lo escrito."""
        o = self.objetos[i]
        if o is None or o.clase in ("parametro", "funcion", "funcion2", "nivel", "campo", "boton", "tabla", "parametrica", "parametrica3", "superficie", "imagen", "vertical"):
            return ""
        if o.clase == "punto" and o.libre and "=" in self.lineas[i]["texto"] and "PuntoEn" not in self.lineas[i]["texto"]:
            return ""
        c = self.contexto()
        try:
            if o.clase == "logico":
                return "" if o.libre else "verdadero" if o.expr else "falso"
            if o.clase in ("solido", "esfera", "plano", "recta3", "implicita3", "trazo3"):
                return ""
            v = o.expr if o.clase in ("valor", "punto", "punto3", "lista", "texto", "ecuacion") else o
            t = c.escribir(fig.figura(c, v) if o.clase == "implicita" and "sobre" not in o.datos else v).replace("$", "")
            if o.clase == "valor" and re.search(r"[ÁáAa]ng(ulo|le)\b", self.lineas[i]["texto"]):
                t += f" rad = {cifra(math.degrees(c.n(v)))}°"
            return "" if t in ("implicita", "region", "densidad", "tramos", "poligonal", "distribucion") else t[:400]
        except (ErrorHoja, TypeError, ValueError, ZeroDivisionError):
            return ""

    # --- guardar
    def a_json(self) -> str:
        d = {"esquema": 2, "lineas": self.lineas, "rangos": self.rangos, "vista": list(self._vista)}
        return json.dumps(d, ensure_ascii=False, indent=1)

    @classmethod
    def de_json(cls, texto: str) -> "Hoja":
        d = json.loads(texto)
        if not isinstance(d, dict) or d.get("esquema") not in (1, 2) or not isinstance(d.get("lineas"), list):
            raise ErrorHoja("Ese archivo no es una hoja de la calculadora")
        lineas = []
        for q in d["lineas"]:
            f = {"texto": str(q["texto"]), "visible": bool(q.get("visible", True)), "rol": q["rol"] if q.get("rol") in (*ROLES, "gris") else "azul"}
            f.update({k: str(q[k]) for k in ("si", "nota") if q.get(k)})
            lineas.append({**f, "rastro": True} if q.get("rastro") else f)
        h = cls(lineas, {str(k): [float(x) for x in v][:3] for k, v in (d.get("rangos") or {}).items() if len(v) == 3})
        v = d.get("vista")
        if isinstance(v, list) and len(v) == 4 and v[1] > v[0] and v[3] > v[2]:
            h.vista = tuple(map(float, v))
        h.calcular()
        return h

    # --- dibujar
    def dibujo(self, xmin: float, xmax: float, ymin: float, ymax: float) -> dict:
        """Lo que pinta `PlanoXY`: líneas con cortes en None, puntos, flechas, campo, rellenos, mapas, textos e imágenes."""
        self.vista = (xmin, xmax, ymin, ymax)
        d = {k: [] for k in ("lineas", "puntos", "campo", "rellenos", "barras", "flechas", "textos", "imagenes", "mapas")}
        c = self.contexto()
        for i, (q, o) in enumerate(zip(self.lineas, self.objetos)):
            if o is None or o.clase == "parametro" or not self.se_ve(i):
                continue
            base = {"rol": q["rol"], "nombre": o.nombre or q["texto"], "linea": i}
            try:
                self._pintar(c, d, o, base)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError) as e:
                self.errores[i] = str(e) if isinstance(e, ErrorHoja) else "No se puede calcular con estos valores"
        return d

    def _pintar(self, c, d, o, base) -> None:
        x0, x1, y0, y1 = self._vista
        fijo, k, q = c.fijo, o.clase, o.datos
        linea = lambda x, y, **m: d["lineas"].append({**base, "x": num.lista(x), "y": num.lista(y), **m})
        poli = lambda v, **m: linea([p[0] for p in v], [p[1] for p in v], **m)
        lleno = lambda v: d["rellenos"].append({"rol": base["rol"], "x": [float(p[0]) for p in v], "y": [float(p[1]) for p in v]})
        if k == "funcion":
            xs, e = np.linspace(x0, x1, num.MUESTRAS), fijo(o.expr)
            linea(xs, num.cortar(xs, num.numerica(e, X)(xs), y1 - y0, e))
        elif k == "vertical":
            v = c.n(o.expr)
            linea([v, v], [y0, y1])
        elif k == "parametrica":
            ts = np.linspace(q.get("t0", 0.0), q.get("t1", 2 * np.pi), num.MUESTRAS)
            linea(*(num.numerica(fijo(e), T)(ts) for e in o.expr))
        elif k in ("implicita", "nivel", "funcion2"):
            e = fijo(o.expr)
            if k == "implicita" and not e.free_symbols & {X, Y}:
                raise ErrorHoja("Esa ecuación no depende de x ni de y")
            d["lineas"] += num.contornos(e, (x0, x1, y0, y1), base, k != "implicita")
        elif k == "ecuacion":
            v = clasificar(o.nombre, o.expr, "", c, dibujar=True)
            if v.clase != "ecuacion":                             # «k = 4», en una letra que no es del plano, se lee pero no se dibuja
                self._pintar(c, d, v, base)
        elif k == "campo":
            d["campo"].append({**base, "tramos": num.campo(fijo(o.expr), (x0, x1, y0, y1))})
        elif k == "punto":
            x, y = c.p(o.expr)
            d["puntos"].append({**base, "nombre": o.nombre, "x": x, "y": y, "libre": o.libre})
        elif k in ("recta", "semirrecta", "segmento"):
            v = _recortar(q, x0, x1, y0, y1)
            if v:
                poli(v)
        elif k in ("circulo", "conica", "arco"):
            g, a, b = fig.camino(c, o)
            t = np.linspace(a, b, 721)
            x, y = (np.array(v, float) for v in g(t))
            lejos = (np.abs(x - (x0 + x1) / 2) > 30 * (x1 - x0)) | (np.abs(y - (y0 + y1) / 2) > 30 * (y1 - y0))
            x[lejos] = np.nan
            if q.get("sector"):
                v = [q["c"], *zip(x, y), q["c"]]
                lleno(v)
                poli(v)
            else:
                linea(x, y)
        elif k == "poligono":
            lleno(q["v"])
            poli([*q["v"], q["v"][0]])
        elif k == "poligonal":
            poli(q["v"])
        elif k == "vector" and len(q["p"]) == 2:
            d["flechas"].append({**base, "p": list(q["p"]), "q": list(q["q"])})
        elif k == "tramos":
            v = [p for t in q["tramos"] for p in (*t, (np.nan, np.nan))]
            poli(v)
            if q.get("relleno"):
                lleno(q["relleno"])
            d["puntos"] += [{**base, "nombre": "", "x": x, "y": y, "libre": False} for x, y in q["puntos"]]
        elif k == "rectangulos":
            for a, b, h in q["cajas"]:
                h0, h1 = h if isinstance(h, tuple) else (h, h)
                lleno([(a, 0), (a, h0), (b, h1), (b, 0)])
                poli([(a, 0), (a, h0), (b, h1), (b, 0), (a, 0)])
        elif k == "area":
            xs = np.linspace(q["a"], q["b"], 300)
            a, b = num.numerica(q["f"], X)(xs), num.numerica(q["g"], X)(xs) if q["g"] is not None else np.zeros(300)
            lleno([*zip(xs, a), *list(zip(xs, b))[::-1]])
        elif k == "distribucion":
            from sim_app.servicios import probabilidad as prob
            f = (lambda x: prob.acumulada(q["id"], x, q["valores"])) if q["acumulada"] else (lambda x: prob.densidad(q["id"], x, q["valores"]))
            if prob.D[q["id"]][2]:
                for x in range(max(math.ceil(x0), 0), min(math.floor(x1), math.ceil(x0) + 400) + 1):
                    lleno([(x - 0.4, 0), (x - 0.4, f(x)), (x + 0.4, f(x)), (x + 0.4, 0)])
            else:
                xs = np.linspace(x0, x1, 500)
                linea(xs, [f(float(x)) for x in xs])
        elif k in ("densidad", "region"):
            n = 200 if k == "region" else 90
            gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
            if k == "region":
                v = np.broadcast_to(np.asarray(sp.lambdify((X, Y), o.expr.subs(c.parametros()), "numpy")(gx, gy), float), gx.shape)
            else:
                v = num.numerica(fijo(o.expr), X, Y)(gx, gy)
                lo, hi = np.nanmin(v), np.nanmax(v)
                v = (v - lo) / ((hi - lo) or 1)
            d["mapas"].append({"rol": base["rol"], "n": n, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "v": np.nan_to_num(np.round(v, 3)).ravel().tolist(), "region": k == "region"})
        elif k == "texto":
            en = q.get("en")
            d["textos"].append({**base, "x": en[0] if en else None, "y": en[1] if en else None, "texto": o.expr})
        elif k == "imagen":
            a, b = q["a"], q["b"] or (q["a"][0] + (x1 - x0) / 4, q["a"][1])
            d["imagenes"].append({"ruta": q["ruta"], "x": a[0], "y": a[1], "ancho": abs(b[0] - a[0])})
        elif k == "lista":
            for v in o.expr[:3000]:
                if isinstance(v, sp.Basic) and v.has(sp.I):        # una solución compleja se lee, no se dibuja
                    continue
                if isinstance(v, (Objeto, list)) or (isinstance(v, tuple) and len(v) == 2) or isinstance(v, (sp.Eq, sp.core.relational.Relational)) or (isinstance(v, sp.Expr) and v.free_symbols & {X, Y}):
                    self._pintar(c, d, v if isinstance(v, Objeto) else Objeto("lista", expr=v) if isinstance(v, list) else clasificar("", v, "", c, dibujar=True), base)

    # --- el espacio
    def hay_espacio(self) -> bool:
        def es(o):
            return o.clase in EN_3D or (o.clase == "lista" and any(isinstance(v, tuple) and len(v) == 3 or isinstance(v, Objeto) and v.clase in EN_3D for v in o.expr))
        return any(o is not None and es(o) and self.se_ve(i) for i, o in enumerate(self.objetos))

    def escena(self, medio: float = 5.0) -> dict:
        """Lo que pinta `Espacio3D`, en un cubo de lado 2·medio: caras, líneas y puntos con sus coordenadas."""
        s = {"caras": [], "lineas": [], "puntos": [], "medio": medio}
        c = self.contexto()
        for i, (q, o) in enumerate(zip(self.lineas, self.objetos)):
            if o is None or not self.se_ve(i):
                continue
            try:
                self._pintar3(c, s, o, {"rol": q["rol"], "nombre": o.nombre}, medio)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError) as e:
                self.errores[i] = str(e) if isinstance(e, ErrorHoja) else "No se puede calcular con estos valores"
        return s

    def _pintar3(self, c, s, o, base, m) -> None:
        k, q = o.clase, o.datos
        hilo = lambda v: s["lineas"].append({**base, "v": [[float(a) for a in p] if all(math.isfinite(a) and abs(a) < 50 * m for a in p) else None for p in v]})

        def malla(fx, fy, fz, u, v, n=30, lisa=False):
            gu, gv = np.meshgrid(np.linspace(*u, n), np.linspace(*v, n), indexing="ij")
            P = np.stack([np.broadcast_to(np.asarray(f(gu, gv), float), gu.shape) for f in (fx, fy, fz)], -1)
            for i in range(n - 1):
                for j in range(n - 1):
                    w = [P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]]
                    if all(np.isfinite(p).all() and np.abs(p).max() <= 50 * m for p in w):
                        w = _al_cubo([p.tolist() for p in w], m)
                        if len(w) > 2:
                            s["caras"].append({**base, "v": w})
        if k in ("funcion2", "nivel"):
            malla(lambda a, b: a, lambda a, b: b, num.numerica(c.fijo(o.expr), X, Y), (-m, m), (-m, m))
        elif k == "superficie":
            malla(*(num.numerica(c.fijo(e), X, Y) for e in o.expr), q["u"], q["v"])
        elif k == "esfera":
            (a, b, z), r = q["c"], q["r"]
            malla(lambda u, v: a + r * np.sin(u) * np.cos(v), lambda u, v: b + r * np.sin(u) * np.sin(v), lambda u, v: z + r * np.cos(u), (0, np.pi), (0, 2 * np.pi), 24)
        elif k == "solido":
            s["caras"] += [{**base, "v": [list(p) for p in f], "borde": not q.get("redondo") or None} for f in q["caras"]]
        elif k == "plano":
            v = _plano_en_cubo(q["n"], q["k"], m)
            if v:
                s["caras"].append({**base, "v": v, "borde": True})
        elif k == "implicita3":
            for eje in (Z, X):                             # la superficie, por sus cortes con planos paralelos
                otros = [v for v in (X, Y, Z) if v != eje]
                for h in np.linspace(-m, m, 17):
                    e = o.expr.subs(eje, sp.Float(h)).subs({otros[0]: X, otros[1]: Y}, simultaneous=True)
                    if not e.free_symbols:
                        continue
                    for L in num.contornos(e, (-m, m, -m, m), {}, False):
                        pon = (lambda a, b: (a, b, h)) if eje == Z else (lambda a, b: (h, a, b))
                        s["lineas"].append({**base, "fina": True, "v": [None if a is None else list(map(float, pon(a, b))) for a, b in zip(L["x"], L["y"])]})
        elif k == "parametrica3":
            t = np.linspace(q.get("t0", 0.0), q.get("t1", 2 * np.pi), 400)
            hilo(zip(*(num.numerica(c.fijo(e), T)(t) for e in o.expr)))
        elif k == "trazo3":
            hilo(q["v"])
        elif k == "recta3":
            p, d = np.array(q["p"]), np.array(q["d"]) / np.linalg.norm(q["d"])
            hilo([p - 2 * m * d, p + 2 * m * d])
        elif k in ("punto", "punto3"):
            p = (*c.p(o.expr), 0.0)[:3]
            s["puntos"].append({**base, "p": list(p)})
        elif k == "vector":
            hilo([(*q["p"], 0.0)[:3], (*q["q"], 0.0)[:3]])
        elif k == "implicita" and "sobre" in q:             # un corte: sobre la superficie de la que sale
            f = num.numerica(c.fijo(q["sobre"]), X, Y)
            for L in num.contornos(c.fijo(o.expr), (-m, m, -m, m), {}, False):
                x, y = (np.array([np.nan if v is None else v for v in L[e]], float) for e in "xy")
                hilo(zip(x, y, f(x, y)))
        elif k == "lista":
            for v in o.expr[:500]:
                if isinstance(v, Objeto) or isinstance(v, tuple) or isinstance(v, sp.Eq):
                    self._pintar3(c, s, v if isinstance(v, Objeto) else clasificar("", v, "", c, dibujar=True), base, m)
        elif k in ("segmento", "circulo", "poligono", "poligonal", "parametrica", "arco"):
            g, a, b = fig.camino(c, o)
            x, y = g(np.linspace(a, b, 200))
            hilo(zip(x, y, np.zeros(200)))


def _izquierda(texto: str):
    try:
        return con_nombre(texto)[0] or partir(texto)[0]
    except ErrorHoja:
        return None


def _recortar(q, x0, x1, y0, y1):
    """Los extremos del tramo de recta que pasa por la vista (con un margen), o None."""
    a, b = max(q.get("t0", -math.inf), -math.inf), q.get("t1", math.inf)
    mx, my = (x1 - x0) * 0.1, (y1 - y0) * 0.1
    for p, d, lo, hi in ((q["p"][0], q["d"][0], x0 - mx, x1 + mx), (q["p"][1], q["d"][1], y0 - my, y1 + my)):
        if d == 0:
            if not lo <= p <= hi:
                return None
            continue
        s, t = sorted(((lo - p) / d, (hi - p) / d))
        a, b = max(a, s), min(b, t)
    return [tuple(p + t * d for p, d in zip(q["p"], q["d"])) for t in (a, b)] if a < b else None


def _al_cubo(cara: list, m: float) -> list:
    """La parte de una cara que queda en |z| ≤ m (Sutherland-Hodgman): omitirla entera dejaba el borde en dientes de sierra."""
    for signo in (1, -1):
        corte = []
        for a, b in zip(cara, cara[1:] + cara[:1]):
            da, db = m - signo * a[2], m - signo * b[2]
            if da >= 0:
                corte.append(a)
            if da * db < 0:
                corte.append([x + (y - x) * da / (da - db) for x, y in zip(a, b)])
        cara = corte
    return cara


def _plano_en_cubo(n, k, m):
    """El polígono en que el plano n·p = k corta el cubo [−m, m]³."""
    ps, n = [], np.array(n, float)
    for e in range(3):
        for a in (-m, m):
            for b in (-m, m):
                p = np.zeros(3)
                p[(e + 1) % 3], p[(e + 2) % 3] = a, b
                if abs(n[e]) > 1e-12:
                    p[e] = (k - n @ p) / n[e]
                    if abs(p[e]) <= m + 1e-9 and not any(np.allclose(p, r) for r in ps):
                        ps.append(p.copy())
    if len(ps) < 3:
        return None
    u, w = fig._base(n)
    o = np.mean(ps, axis=0)
    return [p.tolist() for p in sorted(ps, key=lambda p: math.atan2((p - o) @ w, (p - o) @ u))]


# --- de texto a objeto ---------------------------------------------------------------------------------------------
_DAN_FUNCION = {plano(n) for n in ("Derivada", "Derivative", "Integral", "Tangente", "Taylor", "Simplifica", "Desarrolla", "Factoriza", "Polinomio", "Spline", "Función")} | {k for k in ORDENES if k.startswith(("ajuste", "fit"))}


def entender(texto: str, c: Contexto) -> Objeto:
    propio, ecuacion = con_nombre(texto)
    if propio:
        o = entender(ecuacion, c)
        o.nombre = _nombre(propio)
        return o
    izq, der = partir(texto)
    if izq is None:
        return clasificar("", c.valor(der), der, c)
    if not izq or not der:
        raise ErrorHoja("Falta un lado de la igualdad")
    if re.match(r"^y\s*'$", izq):
        return Objeto("campo", "", c.expr(analizar(der)))
    if izq == "z":
        e = c.expr(analizar(der))
        return fig._de_ecuacion3(c, sp.Eq(Z, e, evaluate=False)) if not e.free_symbols & {X, Y} or Z in e.free_symbols else Objeto("nivel", "", e)
    m = _FUNCION.match(izq)
    if m and _limpio(m.group(1)) not in FUNCIONES and plano(m.group(1)) not in ORDENES:
        vs = [v.strip() for v in m.group(2).split(",")]
        if m.group(1) in VARIABLES or len(set(vs)) < len(vs):
            raise ErrorHoja("Una función se escribe f(x) = … o f(x, y) = …")
        c2 = c if all(v in VARIABLES for v in vs) and vs != ["t"] and vs == ["x", "y", "z"][:len(vs)] else c.con(**dict(zip(vs, (X, Y, Z))))
        v = c2.ver(analizar(der))
        if isinstance(v, tuple):
            return Objeto("parametrica" if len(v) == 2 else "parametrica3", _nombre(m.group(1)), tuple(q.subs(X, T) for q in v))
        return Objeto("funcion" if len(vs) == 1 else "funcion2" if len(vs) == 2 else "valor", _nombre(m.group(1)), c.expr(v))
    if izq == "y":
        e = c.expr(analizar(der))
        return Objeto("implicita3", "", Y - e) if Z in e.free_symbols else Objeto("implicita", "", Y - e) if Y in e.free_symbols else Objeto("funcion", "", e)
    if izq == "x":
        e = c.expr(analizar(der))
        return fig._de_ecuacion3(c, X - e) if Z in e.free_symbols else Objeto("vertical", "", e) if not e.free_symbols & {X, Y} else Objeto("implicita", "", X - e)
    if re.match(r"^[^\W\d][\w{}]*'*$", izq):
        return clasificar(_nombre(izq), c.valor(der), der, c)
    return clasificar("", sp.Eq(c.expr(analizar(izq)), c.expr(analizar(der)), evaluate=False), texto, c)


def _nombre(n: str) -> str:
    n = _limpio(n)
    if n in FUNCIONES or n in CONSTANTES or n in VARIABLES or (plano(n) in ORDENES and len(n) > 3):
        raise ErrorHoja(f"«{n}» ya tiene un significado: usa otro nombre")
    return n


def clasificar(nombre: str, v, texto: str, c: Contexto, dibujar: bool = False) -> Objeto:
    """El objeto que corresponde a un valor: qué es y cómo se dibuja."""
    if isinstance(v, Objeto):
        return Objeto(v.clase, nombre, v.expr, v.libre, v.datos)
    if isinstance(v, bool):
        return Objeto("logico", nombre, v, libre=texto.strip() in ("true", "false", "verdadero", "falso"))
    if isinstance(v, str):
        return Objeto("texto", nombre, v, datos={"en": None})
    if isinstance(v, list):
        return Objeto("lista", nombre, v)
    if isinstance(v, tuple):
        libre = bool(re.match(r"^\(\s*[-+−]?[\d.]+(?:[eE][-+]?\d+)?\s*,\s*[-+−]?[\d.]+(?:[eE][-+]?\d+)?\s*\)$", texto.strip())) or bool(re.match(r"^\s*(PuntoEn|PointIn|Punto|Point)\s*\(.*,\s*[-+]?[\d.]+(?:[eE][-+]?\d+)?\s*\)\s*$", texto))
        if any(T in q.free_symbols for q in v):
            return Objeto("parametrica" if len(v) == 2 else "parametrica3", nombre, v)
        if any(q.free_symbols & {X, Y} for q in v):
            raise ErrorHoja("Las coordenadas de un punto son números; una curva se escribe con t: (cos(t), sin(t))")
        return Objeto("punto" if len(v) == 2 else "punto3", nombre, v, libre=libre)
    if isinstance(v, sp.Eq):
        ls = v.free_symbols
        if not ls & {X, Y, Z}:
            return Objeto("ecuacion", nombre, v)
        if Z in ls:
            o = fig._de_ecuacion3(c, v)
            return Objeto(o.clase, nombre, o.expr, datos=o.datos)
        if v.lhs == X and not v.rhs.free_symbols & {X, Y}:
            return Objeto("vertical", nombre, v.rhs)
        return Objeto("funcion", nombre, v.rhs) if v.lhs == Y and Y not in v.rhs.free_symbols else Objeto("implicita", nombre, v.lhs - v.rhs)
    if isinstance(v, (sp.logic.boolalg.Boolean, sp.core.relational.Relational)):
        if v.free_symbols & {X, Y}:
            return Objeto("region", nombre, v)
        return Objeto("logico", nombre, c.cierto(v))
    if not isinstance(v, sp.Expr):
        raise ErrorHoja("No sé qué hacer con ese valor")
    ls = v.free_symbols & {X, Y, Z, T}
    orden_ = re.match(r"^\s*([^\W\d]\w*)\s*\(", texto)
    if not ls:
        if orden_ and plano(orden_.group(1)) in _DAN_FUNCION and nombre and "," not in texto.split("(", 1)[1].rstrip(")")[-3:] and plano(orden_.group(1)) != "integral":
            return Objeto("funcion", nombre, v)                # la derivada de una recta es una función constante
        if v in (sp.zoo, sp.oo, -sp.oo) or v is sp.nan:
            return Objeto("valor", nombre, v)
        if v.is_number and v.is_real is False:
            if nombre:
                raise ErrorHoja("Ese valor no es un número real")
        return Objeto("parametro" if nombre and _PARAMETRO.match(f"{nombre} = {texto}") else "valor", nombre, sp.Float(v) if nombre and _PARAMETRO.match(f"{nombre} = {texto}") and not v.is_Integer else v)
    if Z in ls:
        return Objeto("valor", nombre, v)
    if Y in ls:
        return Objeto("funcion2" if nombre else "nivel", nombre, v)
    return Objeto("funcion", nombre, v.subs(T, X))
