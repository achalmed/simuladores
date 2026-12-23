"""studio/sim_app/servicios/importar_ggb.py — un archivo de GeoGebra (.ggb) como hoja de la calculadora, comparada objeto por objeto con lo que GeoGebra guardó.

Objetivo: conservar los materiales hechos en GeoGebra sin depender del programa.
Método: el .ggb es un ZIP con un XML. Los objetos libres salen de su valor guardado; las expresiones y las órdenes se traducen a la notación de
  la hoja; un punto sobre una figura se coloca con la fracción de su recorrido más cercana a su posición, y cuando una orden da varios
  resultados se elige, por sus coordenadas, cuál es cada uno. Al final se compara cada punto, recta, cónica y número con el guardado.
Fundamento: doc-técnica (el formato, leído de los propios archivos) y decisión de diseño (docs/decisiones.md, 2026-12-24).
Alternativa: abrir cada archivo y rehacerlo a mano. Se descarta: son 32 y no habría con qué comprobarlos.
Límite: no pasan los guiones de JavaScript, las casillas de entrada (aquí toda línea se edita), los estilos finos ni las herramientas propias;
  lo que no pasa se dice en `avisos`.
"""
from __future__ import annotations

import colorsys
import math
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import sympy as sp

from sim_app.servicios import figuras as fig
from sim_app.servicios.calculadora import Hoja, _limpio, clasificar, entender, partir
from sim_app.servicios.lenguaje import CONSTANTES, FUNCIONES, LOGICOS, ORDENES, VARIABLES, Contexto, ErrorHoja, Espera, Falta, Objeto, plano

MAXIMO = 60 * 2**20
_SIN = {"textfield": "una casilla de entrada (en la hoja toda línea se edita)", "audio": "un sonido", "video": "un video"}


def _fuera_de_textos(t: str, f) -> str:
    """Aplica `f` a lo que no va entre comillas."""
    return "".join(q if q.startswith('"') else f(q) for q in re.split(r'("[^"]*")', t))


class Importador:
    def __init__(self, ruta: Path, carpeta: Path | None = None):
        self.ruta, self.carpeta, self.avisos, self.dibujos = Path(ruta), carpeta, [], []
        try:
            with zipfile.ZipFile(self.ruta) as z:
                if sum(i.file_size for i in z.infolist()) > MAXIMO:
                    raise ErrorHoja("El archivo es demasiado grande")
                crudo = z.read("geogebra.xml")
                self._imagenes = {n: z.read(n) for n in z.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg", ".svg", ".gif")) and "thumbnail" not in n}
        except (zipfile.BadZipFile, KeyError, OSError) as e:
            raise ErrorHoja("Ese archivo no es de GeoGebra (.ggb)") from e
        if b"<!DOCTYPE" in crudo or b"<!ENTITY" in crudo:
            raise ErrorHoja("El archivo trae entidades XML: no se abre")
        self.xml = ET.fromstring(crudo)
        self.hoja, self.en, self.guardado, self.celdas = Hoja(), {}, {}, []

    # --- nombres y notación
    def _preparar_nombres(self, con):
        etiquetas = {e.get("label") for e in con.iter() if e.tag in ("element", "expression") and e.get("label")}
        for c in con.iter("command"):
            etiquetas |= {v for v in c.find("output").attrib.values() if re.match(r"^[^\W\d][\w{}]*'*$", v)}
        usados, self.nombres = set(), {}
        for n in sorted(etiquetas, key=len):
            m = _limpio(n)
            while m in usados or m in VARIABLES or m in CONSTANTES or m in FUNCIONES or m in LOGICOS or m in ("xAxis", "yAxis") or (plano(m) in ORDENES and len(m) > 3) or m in ("and", "or", "not", "if", "in", "is", "as"):
                m += "_1"
            usados.add(m)
            self.nombres[n] = m
        cambian = sorted((n for n in self.nombres), key=len, reverse=True)
        self._regla = re.compile(r"(?<![\w'}])(" + "|".join(map(re.escape, cambian)) + r")(?![\w'{])") if cambian else None

    def _notacion(self, t: str) -> str:
        """Una expresión de GeoGebra en la notación de la hoja."""
        def f(q):
            q = q.replace("[", "(").replace("]", ")").replace("ℯ", "ℯ").replace("\n", " ")
            q = re.sub(r"\$(\d+)", lambda m: "(" + self.celdas[int(m.group(1)) - 1] + ")" if int(m.group(1)) <= len(self.celdas) else m.group(), q)
            if self._regla:
                q = self._regla.sub(lambda m: self.nombres[m.group(1)], q)
            return re.sub(r"\b([A-Z][A-Za-zÁ-ú]+)\(", lambda m: ORDENES[plano(m.group(1))][2] + "(" if plano(m.group(1)) in ORDENES else m.group(), q)
        return re.sub(r'\s*\+\s*""\s*$', "", _fuera_de_textos(t.strip(), f)).strip()

    # --- lo guardado
    def _leer_elemento(self, e) -> dict:
        d = {"tipo": e.get("type")}
        c, v, m, s = e.find("coords"), e.find("value"), e.find("matrix"), e.find("slider")
        if c is not None:
            d["coords"] = [float(c.get(k)) if c.get(k) not in (None, "?") else math.nan for k in ("x", "y", "z", "w") if c.get(k) is not None]
        if v is not None:
            d["valor"] = v.get("val")
        if m is not None:
            d["matriz"] = [float(m.get(f"A{i}")) for i in range(len(m.attrib))]
        if s is not None and s.get("min") and s.get("max"):
            d["rango"] = (s.get("min"), s.get("max"))
        paso = e.find("animation")
        if paso is not None and paso.get("step"):
            d["paso"] = paso.get("step")
        return d

    def _punto(self, d):
        """(x, y) o (x, y, z) de las coordenadas homogéneas guardadas."""
        q = d["coords"]
        w = q[-1]
        return tuple(k / w for k in q[:-1]) if w and all(map(math.isfinite, q)) else None

    def _rol(self, e):
        c = e.find("objColor")
        if c is None:
            return "azul"
        h, _l, s = colorsys.rgb_to_hls(*(int(c.get(k, 0)) / 255 for k in "rgb"))
        if s < 0.15:
            return "gris"
        h *= 360
        return "rojo" if h < 25 or h >= 330 else "dorado" if h < 70 else "verde" if h < 165 else "cian" if h < 200 else "azul" if h < 260 else "morado"

    # --- añadir una línea
    def _linea(self, texto: str, nombre: str = "", **mas) -> Objeto | None:
        self.hoja.lineas.append({"texto": texto, "visible": True, "rol": "azul", **mas, "_n": nombre})
        for _ in range(8):
            try:
                o = entender(texto, Contexto(self.en, {}, self.hoja))
                if o.nombre:
                    self.en[o.nombre] = o
                return o
            except Falta as f:
                self.hoja.lineas.insert(len(self.hoja.lineas) - 1, {"texto": f"{f.args[0]} = 1", "visible": True, "rol": "gris", "_n": f.args[0]})
                self.en[f.args[0]] = Objeto("parametro", f.args[0], sp.Integer(1))
            except (ErrorHoja, Espera, RecursionError):
                return None
        return None

    def _texto(self, exp, e):
        """Un texto con su lugar: `Texto(…, (x, y))`."""
        s, a = e.find("startPoint") if e is not None else None, e.find("absoluteScreenLocation") if e is not None else None
        lugar = None
        if s is not None and s.get("exp"):
            lugar = self._notacion(s.get("exp"))
        elif s is not None and s.get("x"):
            z = float(s.get("z") or 1) or 1
            lugar = f"({float(s.get('x')) / z:.6g}, {float(s.get('y')) / z:.6g})"
        elif a is not None and self.pantalla:
            x0, y0, ex, ey = self.pantalla
            lugar = f"({(float(a.get('x')) - x0) / ex:.6g}, {(y0 - float(a.get('y'))) / ey:.6g})"
        return f"Texto({exp}, {lugar})" if lugar else exp

    # --- el recorrido
    def importar(self) -> Hoja:
        con = self.xml.find("construction")
        if con is None:
            raise ErrorHoja("El archivo no trae ninguna construcción")
        v = self.xml.find("euclidianView")
        self.pantalla = None
        if v is not None and v.find("coordSystem") is not None:
            s, t = v.find("coordSystem"), v.find("size")
            x0, y0, ex, ey = (float(s.get(k) or s.get("scale")) for k in ("xZero", "yZero", "scale", "yscale"))
            self.pantalla = (x0, y0, ex, ey)
            an, al = (float(t.get("width")), float(t.get("height"))) if t is not None and float(t.get("width") or 0) > 50 else (900.0, 600.0)
            self.hoja.vista = (-x0 / ex, (an - x0) / ex, (y0 - al) / ey, y0 / ey)
        self._preparar_nombres(con)
        elementos = {e.get("label"): e for e in con.iter("element")}
        self.guardado = {k: self._leer_elemento(e) for k, e in elementos.items()}
        hechos, hijos = set(), list(con)
        for e in hijos:
            if e.tag == "expression":
                self._expresion(e.get("label"), e.get("exp"), elementos.get(e.get("label")), e.get("type"))
                hechos.add(e.get("label"))
            elif e.tag == "command":
                self._orden(e, elementos)
                hechos |= set(e.find("output").attrib.values())
            elif e.tag == "element" and e.get("label") not in hechos:
                self._libre(e)
                hechos.add(e.get("label"))
            elif e.tag == "cascell":
                self._celda(e, hechos)
            elif e.tag == "cell" or e.tag not in ("element", "expression", "command", "cascell", "worksheetText"):
                self.avisos.append(f"no pasa <{e.tag}>")
        self._vestir(elementos)
        for q in self.hoja.lineas:
            q.pop("_n", None)
        self.hoja.calcular()
        return self.hoja

    def _expresion(self, nombre, exp, e, tipo):
        n, t = self.nombres.get(nombre, nombre), self._notacion(exp)
        izq, der = partir(t)
        if der == "?" or any(q["_n"] in (nombre, n) for q in self.hoja.lineas):
            return                                         # sin definir, o ya escrito por una celda CAS
        if e is not None and e.get("type") == "text":
            t = f"{n} = {self._texto(t, e)}"
        elif izq is None:
            t = f"{n} = {t}"
        elif re.match(r"^[^\W\d]\w*\s*\([^()]*\)$", izq) and _limpio(izq.split("(")[0]) == n:
            pass                                           # ya es la definición: f(x) = …
        else:
            t = f"{n}: {izq} = {der}"
        self._linea(t, nombre)

    def _libre(self, e):
        """Un objeto sin fórmula: su definición es el valor guardado."""
        nombre, tipo = e.get("label"), e.get("type")
        n, d = self.nombres[nombre], self.guardado[nombre]
        if tipo in ("point", "point3d") and "coords" in d and self._punto(d):
            self._linea(f"{n} = (" + ", ".join(f"{q:.10g}" for q in self._punto(d)) + ")", nombre)
        elif tipo in ("numeric", "angle") and d.get("valor") not in (None, "NaN", "?"):
            self._linea(f"{n} = {float(d['valor']):.10g}", nombre)
        elif tipo == "boolean":
            self._linea(f"{n} = {d.get('valor', 'true')}", nombre)
        elif tipo == "button":
            r = e.find("caption")
            g = e.find("ggbscript")
            self._linea(f'{n} = Botón("{(r.get("val") if r is not None else nombre) or nombre}", "{self._guion(g.get("val") if g is not None else "")}")', nombre)
        elif tipo == "image":
            self._imagen(e, n)
        elif tipo == "vector" and "coords" in d:
            self._linea(f"{n} = Vector(({d['coords'][0]:.10g}, {d['coords'][1]:.10g}))", nombre)
        else:
            self.avisos.append(f"«{nombre}» no pasa: es {_SIN.get(tipo, tipo)}")

    def _guion(self, t: str) -> str:
        salida = []
        for q in re.split(r"[\n;]", (t or "").replace('"', "'")):
            q = q.strip()
            m = re.match(r"^(\w+)\s*[\[(](.*)[\])]$", q)
            if not q:
                continue
            if m and plano(m.group(1)) == "setvisibleinview":
                a = [s.strip() for s in m.group(2).split(",")]
                salida.append(("Muestra" if a[-1] == "true" else "Oculta") + f"({self.nombres.get(a[0], a[0])})")
            elif m and plano(m.group(1)) == "centerview":
                if "," in m.group(2) and m.group(2).count(",") == 1:
                    salida.append(f"Centra({m.group(2)})")
            elif m and plano(m.group(1)) == "setvalue":
                a, b = m.group(2).split(",", 1)
                salida.append(f"{self.nombres.get(a.strip(), a.strip())} = {self._notacion(b)}")
            elif m and plano(m.group(1)) == "startanimation":
                salida.append(f"Anima({self._notacion(m.group(2))})")
            elif re.match(r"^\w+\s*=", q):
                salida.append(self._notacion(q))
            else:
                self.avisos.append(f"una orden de botón no pasa: {q[:60]}")
        return "; ".join(salida)

    def _imagen(self, e, n):
        f = e.find("file")
        ps = {int(s.get("number") or 0): s for s in e.findall("startPoint")}
        if f is None or 0 not in ps or f.get("name") not in self._imagenes:
            self.avisos.append(f"la imagen «{n}» no pasa")
            return
        archivo = f"{self.ruta.stem}-{Path(f.get('name')).name}".replace(" ", "-").replace("$", "")
        self.dibujos.append((archivo, self._imagenes[f.get("name")]))
        lugar = lambda s: self._notacion(s.get("exp")) if s.get("exp") else f"({float(s.get('x')):.6g}, {float(s.get('y')):.6g})"
        self._linea(f'{n} = Imagen("{archivo}", {lugar(ps[0])}' + (f", {lugar(ps[1])}" if 1 in ps else "") + ")", e.get("label"))

    def _orden(self, e, elementos):
        nombre = e.get("name")
        a = [self._notacion(v) for v in e.find("input").attrib.values()]
        salidas = [v for v in e.find("output").attrib.values()]
        buenas = [s for s in salidas if s in self.nombres]
        if plano(nombre) == "textfield":
            self.avisos.append(f"«{salidas[0]}» no pasa: es {_SIN['textfield']}")
            return
        if plano(nombre) == "if":
            llamada = "si(" + ", ".join(a) + ")"
        elif plano(nombre) not in ORDENES:
            self.avisos.append(f"la orden {nombre} no está en la calculadora")
            return
        else:
            llamada = ORDENES[plano(nombre)][2] + "(" + ", ".join(a) + ")"
        if not buenas:
            self._linea(llamada)
            return
        n = self.nombres[buenas[0]]
        el = elementos.get(buenas[0])
        if plano(nombre) in ("point", "pointin") and len(a) == 1 and el is not None and self._punto(self.guardado[buenas[0]]):
            c = Contexto(self.en, {}, self.hoja)
            try:
                u = fig.fraccion(c, c.valor(a[0]), self._punto(self.guardado[buenas[0]])[:2])
                self._linea(f"{n} = PuntoEn({a[0]}, {u:.12g})", buenas[0])
                return
            except (ErrorHoja, Falta, Espera, ValueError):
                pass
        if el is not None and el.get("type") == "text":
            self._linea(f"{n} = {llamada}", buenas[0])
            return
        if plano(nombre) == "polygon" and len(buenas) > 1:
            self._linea(f"{n} = {llamada}", buenas[0])
            vs = a if len(a) > 1 else [q.strip() for q in a[0].strip("{}").split(",")]
            for s, p, q in zip(buenas[1:], vs, [*vs[1:], vs[0]]):
                self._linea(f"{self.nombres[s]} = Segmento({p}, {q})", s)
            return
        o = self._linea(f"{n} = {llamada}", buenas[0])
        if o is None or o.clase != "lista" or (el is not None and el.get("type") == "list"):
            return
        self.hoja.lineas.pop()                               # varios resultados: cada nombre, el que coincide con lo guardado
        self.en.pop(n, None)
        for s in buenas:
            i = self._cual(o.expr, self.guardado.get(s))
            self._linea(f"{self.nombres[s]} = Elemento({llamada}, {i + 1})", s)

    def _cual(self, valores, d) -> int:
        """Cuál de los resultados es el guardado."""
        if not d:
            return 0
        c = Contexto(self.en, {}, self.hoja)
        r = []
        for v in valores:
            x = _diferencia(c, clasificar("", v, "", c), d)
            r.append(math.inf if x is None else x)
        return min(range(len(r)), key=r.__getitem__)

    def _celda(self, e, hechos):
        x = e.find(".//inputCell/expression")
        t = x.get("value") if x is not None else None
        if not t:
            self.celdas.append("0")
            return
        t = self._notacion(t)
        self.celdas.append(partir(t)[1] if ":=" in x.get("value") else t)
        izq, der = partir(t)
        if ":=" in t:
            n = _limpio(izq.split("(")[0])
            if any(q["_n"] == n or q["texto"].startswith((f"{n} =", f"{n}(")) for q in self.hoja.lineas):
                return
            hechos.add(izq.split("(")[0].strip())
            self._linea(t.replace(":=", "=", 1), n)
            return
        elif izq is not None and re.match(r"^[^\W\d]\w*$", izq) and izq not in VARIABLES:
            t = f"{der} = {izq}"                             # Poli1 = 0 es una ecuación, no una definición
        if not any(q["texto"] == t for q in self.hoja.lineas):
            self._linea(t)

    def _vestir(self, elementos):
        """Lo que se ve, el color, la condición, el rastro y los rangos de los deslizadores."""
        por = {self.nombres[k]: (k, e) for k, e in elementos.items()}
        for q in self.hoja.lineas:
            k, e = por.get(self.nombres.get(q.get("_n"), ""), (None, None))
            if e is None:
                continue
            s = e.find("show")
            q["rol"], q["visible"] = self._rol(e), s is None or s.get("object") != "false"
            si, r = e.find("condition"), e.find("trace")
            if si is not None and si.get("showObject"):
                q["si"] = self._notacion(si.get("showObject"))
            if r is not None and r.get("val") == "true":
                q["rastro"] = True
            d = self.guardado[k]
            if d.get("rango"):
                try:
                    c = Contexto(self.en, {}, self.hoja)
                    a, b = (c.n(c.valor(self._notacion(v))) for v in d["rango"])
                    if b > a:
                        self.hoja.rangos[self.nombres[k]] = [a, b, abs(float(d["paso"])) if re.match(r"^[\d.eE+-]+$", d.get("paso", "")) and float(d["paso"]) > 0 else (b - a) / 200]
                except (ErrorHoja, Falta, Espera):
                    continue

    # --- la comprobación
    def comparar(self) -> dict:
        """{comparados, iguales, difieren, errores}: cada objeto de la hoja frente a lo que GeoGebra guardó."""
        r, c = {"comparados": 0, "iguales": 0, "difieren": [], "errores": [(q["texto"], e) for q, e in zip(self.hoja.lineas, self.hoja.errores) if e]}, self.hoja.contexto()
        for k, d in self.guardado.items():
            o = self.hoja._entorno.get(self.nombres[k])
            if o is None:
                continue
            x = _diferencia(c, o, d)
            if x is None:
                continue
            r["comparados"] += 1
            if x < 1e-5:
                r["iguales"] += 1
            else:
                r["difieren"].append((k, x))
        return r


def _diferencia(c, o, d) -> float | None:
    """Cuánto se aparta un objeto de lo guardado; None si no hay con qué comparar."""
    try:
        if d["tipo"] in ("point", "point3d", "vector", "vector3d") and "coords" in d:
            q = d["coords"]
            q = q if d["tipo"] == "vector" and len(q) == 3 and q[-1] == 0 else [v / q[-1] for v in q] if q[-1] else q
            p = c.p(o.expr if o.clase in ("punto", "punto3") else o)
            return max(abs(a - b) for a, b in zip(p, q)) if all(map(math.isfinite, q[:2])) else None
        if d["tipo"] in ("numeric", "angle", "segment") and d.get("valor") not in (None, "NaN", "?"):
            v = float(d["valor"])
            return abs(c.n(o.expr if o.clase in ("parametro", "valor", "area", "rectangulos") else o) - v) / max(1, abs(v))
        if d["tipo"] in ("line", "ray", "segment") and "coords" in d:
            r, (a, b, k) = fig.figura(c, o if o.clase != "ecuacion" else o.expr), d["coords"]
            n = math.hypot(a, b)
            return max(abs(a * (r.datos["p"][0] + t * r.datos["d"][0] / fig._norma(r.datos["d"])) + b * (r.datos["p"][1] + t * r.datos["d"][1] / fig._norma(r.datos["d"])) + k) / n for t in (0, 1))
        if d["tipo"] == "conic" and len(d.get("matriz", [])) == 6:
            A, B, F, D, E, G = d["matriz"]
            g, m = [A, 2 * D, B, 2 * E, 2 * G, F], fig.figura(c, o).datos["m"]
            i = max(range(6), key=lambda j: abs(g[j]))
            return max(abs(p / g[i] - q / m[i]) for p, q in zip(g, m)) if m[i] else math.inf
        if d["tipo"] == "boolean" and d.get("valor") in ("true", "false"):
            return 0.0 if bool(o.expr) == (d["valor"] == "true") else 1.0
    except (ErrorHoja, Falta, Espera, KeyError, TypeError, ValueError, ZeroDivisionError):
        return math.inf
    return None


def importar(ruta: str | Path, destino: Path | None = None) -> tuple[Hoja, dict]:
    """(hoja, informe): la hoja, y qué se comparó, qué difiere, qué da error y qué no pasó. Con `destino`, deja allí las imágenes."""
    i = Importador(Path(ruta))
    h = i.importar()
    if destino is not None and i.dibujos:
        for nombre, datos in i.dibujos:
            (Path(destino) / nombre).write_bytes(datos)
        h.carpeta = str(destino)
    return h, {**i.comparar(), "avisos": i.avisos}
