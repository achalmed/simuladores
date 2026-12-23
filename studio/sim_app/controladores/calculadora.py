"""studio/sim_app/controladores/calculadora.py — la calculadora gráfica del studio: la hoja (`servicios.calculadora`), la vista del plano, las
herramientas sobre las funciones, el cálculo simbólico, la tabla y la calculadora de probabilidad (`servicios.probabilidad`).

Cada cambio de la hoja o de la vista rehace `dibujo`, que pinta `PlanoXY.qml`. Las medidas hechas (raíces, tangente, área) se recuerdan como
pedido y se vuelven a calcular al mover un deslizador, como en GeoGebra. Guardar y exportar escriben solo donde la persona elige.
"""
from __future__ import annotations

import math
from importlib import import_module
from pathlib import Path

from gui_comun.qt import QObject, QTimer, Property, Signal, Slot

from sim_app.servicios import calculadora_datos as datos


class _AlUsarlo:
    """Un módulo que se importa al pedirle algo: SymPy tarda dos segundos y el arranque del studio no debe pagarlos."""

    def __init__(self, nombre: str):
        self._nombre = nombre

    def __getattr__(self, atributo: str):
        return getattr(import_module(f"sim_app.servicios.{self._nombre}"), atributo)


calc, prob = _AlUsarlo("calculadora"), _AlUsarlo("probabilidad")

HERRAMIENTAS = (("raices", "Raíces", 1), ("extremos", "Máximos y mínimos", 1), ("inflexiones", "Puntos de inflexión", 1), ("interseccion", "Intersección de dos", 2),
                ("tangente", "Tangente en un punto", 1), ("area", "Área bajo la curva", 1), ("area_entre", "Área entre dos", 2))
VISTA = (-10.0, 10.0, -7.0, 7.0)


def _cifra(v) -> str:
    return "—" if v is None else f"{v:.6g}".replace(".", ",")


def _numero(texto) -> float:
    t = str(texto).strip().replace(",", ".").replace("−", "-").lower()
    return {"inf": math.inf, "∞": math.inf, "+inf": math.inf, "-inf": -math.inf, "-∞": -math.inf}[t] if t in ("inf", "∞", "+inf", "-inf", "-∞") else float(t)


class Calculadora(QObject):
    cambiada = Signal()                 # las líneas, los errores, los parámetros
    dibujoCambiado = Signal()
    medidasCambiadas = Signal()
    simbolicoCambiado = Signal()
    tablaCambiada = Signal()
    probabilidadCambiada = Signal()
    aviso = Signal(str, str)

    def __init__(self, dibujar=None, parent=None):
        super().__init__(parent)
        self._dibujar_formula = dibujar or (lambda _l, _t: "")
        self._h = None                                          # la hoja se crea al abrir la calculadora
        self._vista = VISTA
        self._dibujo, self._medidas, self._pedidos, self._curvas = {}, [], [], []
        self._simbolico, self._tabla = {}, {}
        self._historia, self._rehacer = [], []
        self._animado, self._sentido = "", 1
        self._reloj = QTimer(self)
        self._reloj.setInterval(50)
        self._reloj.timeout.connect(self._paso)
        self._p_id, self._p_valores, self._p_a, self._p_b = "normal", [0.0, 1.0], -1.96, 1.96

    @property
    def _hoja(self):
        if self._h is None:
            self._h = calc.Hoja()
        return self._h

    @_hoja.setter
    def _hoja(self, hoja) -> None:
        self._h = hoja

    # --- la hoja
    @Property("QVariantList", notify=cambiada)
    def lineas(self) -> list:
        salida, valores = [], self._hoja.valores()
        for i, (q, o, e) in enumerate(zip(self._hoja.lineas, self._hoja.objetos, self._hoja.errores)):
            d = {"i": i, "texto": q["texto"], "visible": q["visible"], "rol": q["rol"], "error": e, "clase": o.clase if o else "", "nombre": o.nombre if o else ""}
            if o and o.clase == "parametro":
                lo, hi, paso = self._hoja.rango(o.nombre)
                d.update(valor=valores[o.nombre], minimo=lo, maximo=hi, paso=paso)
            salida.append(d)
        return salida

    @Property("QVariantList", notify=cambiada)
    def funciones(self) -> list:
        return [{"texto": n, "i": i} for n, i in self._hoja.funciones()]

    @Property("QVariantList", constant=True)
    def ejemplos(self) -> list:
        return list(datos.EJEMPLOS)

    @Property("QVariantList", constant=True)
    def herramientas(self) -> list:
        return [{"id": i, "texto": t, "curvas": n} for i, t, n in HERRAMIENTAS]

    @Property("QVariantList", constant=True)
    def operaciones(self) -> list:
        return [{"id": k, "texto": v} for k, v in datos.SIMBOLICO.items()]

    @Property(bool, notify=cambiada)
    def puedeDeshacer(self) -> bool:
        return bool(self._historia)

    @Property(bool, notify=cambiada)
    def puedeRehacer(self) -> bool:
        return bool(self._rehacer)

    @Property(str, notify=cambiada)
    def animado(self) -> str:
        return self._animado

    def _recordar(self) -> None:
        self._historia = [*self._historia[-99:], self._hoja.a_json()]
        self._rehacer = []

    def _tras_cambiar(self, lineas=True) -> None:
        self._pintar()
        if lineas:
            self.cambiada.emit()

    def _con_hoja(self, cambio) -> bool:
        """Un cambio con vuelta atrás: si la hoja queda ilegible, se deshace y se avisa."""
        antes = self._hoja.a_json()
        try:
            cambio()
        except calc.ErrorHoja as e:
            self._hoja = calc.Hoja.de_json(antes)
            self.aviso.emit(str(e), "aviso")
            self.cambiada.emit()
            return False
        if self._hoja.a_json() != antes:
            self._historia, self._rehacer = [*self._historia[-99:], antes], []
        self._tras_cambiar()
        return True

    @Slot(str, result=bool)
    def agregar(self, texto: str) -> bool:
        return bool(texto.strip()) and self._con_hoja(lambda: self._hoja.agregar(texto))

    @Slot(int, str)
    def editar(self, i: int, texto: str) -> None:
        if not 0 <= i < len(self._hoja.lineas) or self._hoja.lineas[i]["texto"] == texto.strip():
            return
        if not texto.strip():
            self.quitar(i)
            return

        def cambio():
            self._hoja.lineas[i]["texto"] = texto.strip()
            self._hoja.calcular()
        self._con_hoja(cambio)

    @Slot(int)
    def quitar(self, i: int) -> None:
        if 0 <= i < len(self._hoja.lineas):
            self._pedidos = []                                  # las medidas citan líneas por su lugar

            def cambio():
                self._hoja.lineas.pop(i)
                self._hoja.calcular()
            self._con_hoja(cambio)

    @Slot(int)
    def alternar(self, i: int) -> None:
        if 0 <= i < len(self._hoja.lineas):
            self._hoja.lineas[i]["visible"] = not self._hoja.lineas[i]["visible"]
            self._tras_cambiar()

    @Slot(int)
    def cambiarColor(self, i: int) -> None:
        if 0 <= i < len(self._hoja.lineas):
            q = self._hoja.lineas[i]
            q["rol"] = datos.ROLES[(datos.ROLES.index(q["rol"]) + 1) % len(datos.ROLES)] if q["rol"] in datos.ROLES else datos.ROLES[0]
            self._tras_cambiar()

    @Slot(str, float)
    def fijarParametro(self, nombre: str, valor: float) -> None:
        """En vivo, sin rehacer la lista (el deslizador que se arrastra es de esa lista)."""
        if nombre in self._hoja.valores() and self._hoja.valores()[nombre] != valor:
            self._hoja.fijar_parametro(nombre, valor)
            self._pintar()

    @Slot()
    def soltarParametro(self) -> None:
        self.cambiada.emit()

    @Slot(str, float, float)
    def fijarRango(self, nombre: str, minimo: float, maximo: float) -> None:
        if maximo > minimo:
            self._hoja.rangos[nombre] = [minimo, maximo, (maximo - minimo) / 200]
            self.cambiada.emit()

    @Slot(int, float, float)
    def moverPunto(self, i: int, x: float, y: float) -> None:
        """Un punto libre arrastrado en el plano: se reescribe su línea."""
        o = self._hoja.objetos[i] if 0 <= i < len(self._hoja.objetos) else None
        if o and o.libre:
            self._hoja.lineas[i]["texto"] = (f"{o.nombre} = " if o.nombre else "") + f"({x:.4g}, {y:.4g})"
            self._hoja.calcular()
            self._pintar()

    @Slot()
    def limpiar(self) -> None:
        self._pedidos = []

        def cambio():
            self._hoja = calc.Hoja()
        self._con_hoja(cambio)

    @Slot()
    def deshacer(self) -> None:
        self._volver(self._historia, self._rehacer)

    @Slot()
    def rehacer(self) -> None:
        self._volver(self._rehacer, self._historia)

    def _volver(self, de: list, a: list) -> None:
        if de:
            a.append(self._hoja.a_json())
            self._hoja = calc.Hoja.de_json(de.pop())
            self._pedidos = []
            self._tras_cambiar()

    @Slot(str)
    def ejemplo(self, nombre: str) -> None:
        if nombre in datos.EJEMPLOS:
            self._recordar()
            self._hoja, self._pedidos = calc.Hoja(), []
            for t in datos.EJEMPLOS[nombre]:
                self._hoja.lineas.append({"texto": t, "visible": True, "rol": datos.ROLES[len(self._hoja.lineas) % len(datos.ROLES)]})
            self._hoja.calcular()
            grande = max([abs(v) for v in self._hoja.valores().values()] + [5])
            tope = 110.0 if grande >= 20 else 11.0
            self._vista = (-0.06 * tope, tope, -0.06 * tope, tope * (1 if grande >= 20 else 0.7)) if "Geometría" not in nombre else VISTA
            self._tras_cambiar()

    @Slot(str, result=str)
    def guardar(self, ruta: str) -> str:
        ruta = ruta if ruta.endswith(".json") else ruta + ".json"
        try:
            Path(ruta).write_text(self._hoja.a_json(), encoding="utf-8")
        except OSError as e:
            return f"No se pudo guardar: {e.strerror}"
        self.aviso.emit(f"Hoja guardada en {Path(ruta).name}", "positivo")
        return ""

    @Slot(str)
    def abrir(self, ruta: str) -> None:
        try:
            nueva = calc.Hoja.de_json(Path(ruta).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.aviso.emit(str(e) if isinstance(e, calc.ErrorHoja) else "Ese archivo no es una hoja de la calculadora", "error")
            return
        self._recordar()
        self._hoja, self._pedidos = nueva, []
        self._tras_cambiar()

    # --- la vista del plano
    @Property("QVariantMap", notify=dibujoCambiado)
    def dibujo(self) -> dict:
        if not self._dibujo:                                    # la primera vez, sin avisar: quien pregunta ya está leyendo
            self._dibujo = self._componer()
        return self._dibujo

    @Slot(float, float, float, float)
    def fijarVista(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if all(map(math.isfinite, (x0, x1, y0, y1))) and 1e-9 < x1 - x0 < 1e9 and 1e-9 < y1 - y0 < 1e9:
            self._vista = (x0, x1, y0, y1)
            self._pintar()

    @Slot()
    def vistaInicial(self) -> None:
        self.fijarVista(*VISTA)

    @Slot()
    def encuadrar(self) -> None:
        """El eje vertical se ajusta a lo que se ve de las curvas."""
        ys = sorted(y for q in self.dibujo["lineas"] for y in q["y"] if y is not None) + sorted(p["y"] for p in self._dibujo["puntos"])
        if ys:
            ys.sort()
            lo, hi = ys[len(ys) // 50], ys[-1 - len(ys) // 50]          # sin las colas: una asíntota no aplasta el resto
            m = (hi - lo) * 0.08 or 1.0
            self.fijarVista(self._vista[0], self._vista[1], lo - m, hi + m)

    def _pintar(self) -> None:
        self._dibujo = self._componer()
        self.dibujoCambiado.emit()
        self.medidasCambiadas.emit()

    def _componer(self) -> dict:
        x0, x1, y0, y1 = self._vista
        d = self._hoja.dibujo(x0, x1, y0, y1)
        self._medir()
        for m in self._medidas:
            d["puntos"] += [{**p, "nombre": "", "rol": "texto", "linea": -1, "libre": False} for p in m.get("puntos", [])]
            d["rellenos"] += m.get("rellenos", [])
            d["lineas"] += [{**q, "rol": "texto", "linea": -1, "punteada": True} for q in m.get("lineas", [])]
        d["lineas"] += [{"x": x, "y": y, "rol": "rojo", "nombre": "solución", "linea": -1} for x, y in self._trayectorias()]
        d["limites"] = {"xMin": x0, "xMax": x1, "yMin": y0, "yMax": y1}
        return d

    # --- animar un parámetro
    @Slot(str)
    def animar(self, nombre: str) -> None:
        self._animado = "" if self._animado == nombre else nombre
        self._reloj.start() if self._animado else self._reloj.stop()
        self.cambiada.emit()

    def _paso(self) -> None:
        if self._animado not in self._hoja.valores():
            self._animado = ""
            self._reloj.stop()
            return
        lo, hi, _p = self._hoja.rango(self._animado)
        v = self._hoja.valores()[self._animado] + self._sentido * (hi - lo) / 120
        if not lo < v < hi:
            v, self._sentido = min(max(v, lo), hi), -self._sentido
        self._hoja.rangos.setdefault(self._animado, [lo, hi, (hi - lo) / 200])      # que el rango no cambie con el valor
        self._hoja.fijar_parametro(self._animado, round(v, 10))
        self._tras_cambiar()

    # --- medir
    @Property("QVariantList", notify=medidasCambiadas)
    def medidas(self) -> list:
        return [{"titulo": m["titulo"], "texto": m["texto"], "error": m.get("error", False)} for m in self._medidas]

    @Slot(str, int, int, str, str)
    def medir(self, que: str, i: int, j: int, a: str, b: str) -> None:
        self._pedidos.append((que, i, j, a, b))
        self._pintar()

    @Slot(int)
    def quitarMedida(self, k: int) -> None:
        if 0 <= k < len(self._pedidos):
            self._pedidos.pop(k)
            self._pintar()

    def _medir(self) -> None:
        self._medidas = []
        nombres = dict((i, n) for n, i in self._hoja.funciones())
        for que, i, j, a, b in self._pedidos:
            titulo = dict((k, t) for k, t, _n in HERRAMIENTAS).get(que, que)
            try:
                f = self._hoja.expresion(i)
                titulo += f": {nombres.get(i, '')}" + (f" y {nombres.get(j, '')}" if que in ("interseccion", "area_entre") else "")
                self._medidas.append({"titulo": titulo, **self._una(que, f, j, a, b)})
            except (calc.ErrorHoja, ValueError) as e:
                self._medidas.append({"titulo": titulo, "texto": str(e) if isinstance(e, calc.ErrorHoja) else "Escribe números en los límites", "error": True})

    def _una(self, que, f, j, a, b) -> dict:
        x0, x1 = self._vista[:2]
        if que == "tangente":
            t = calc.tangente(f, _numero(a))
            recta = lambda x: t["pendiente"] * x + t["corte"]
            return {"texto": f"en x = {_cifra(t['x'])}: pendiente {_cifra(t['pendiente'])} · y = {_cifra(t['pendiente'])} x {'−' if t['corte'] < 0 else '+'} {_cifra(abs(t['corte']))}",
                    "puntos": [{"x": t["x"], "y": t["y"]}], "lineas": [{"x": [x0, x1], "y": [recta(x0), recta(x1)], "nombre": "tangente"}]}
        if que in ("area", "area_entre"):
            r = calc.area(f, _numero(a), _numero(b), self._hoja.expresion(j) if que == "area_entre" else None)
            return {"texto": f"integral {_cifra(r['integral'])} · área {_cifra(r['area'])}", "rellenos": [{"rol": "verde", "x": r["x"], "y": r["y"]}]}
        ps = (calc.intersecciones(f, self._hoja.expresion(j), x0, x1) if que == "interseccion" else
              {"raices": calc.raices, "extremos": calc.extremos, "inflexiones": calc.inflexiones}[que](f, x0, x1))
        texto = "; ".join((p["que"] + " " if que == "extremos" else "") + (_cifra(p["x"]) if que == "raices" else f"({_cifra(p['x'])}; {_cifra(p['y'])})") for p in ps[:12]) + ("…" if len(ps) > 12 else "")
        return {"texto": texto or "ninguno en la parte del eje que se ve", "puntos": ps}

    @Slot(float, float)
    def solucionPor(self, x: float, y: float) -> None:
        """La solución de la ecuación diferencial de la hoja que pasa por el punto pulsado."""
        if any(o and o.clase == "campo" for o in self._hoja.objetos):
            self._curvas = [*self._curvas[-7:], (x, y)]
            self._pintar()

    @Property(bool, notify=cambiada)
    def hayCampo(self) -> bool:
        return any(o and o.clase == "campo" for o in self._hoja.objetos)

    def _trayectorias(self) -> list:
        o = next((o for o in self._hoja.objetos if o and o.clase == "campo"), None)
        if o is None:
            self._curvas = []
            return []
        e = o.expr.subs(self._hoja._sustituir())
        return [calc.trayectoria(e, x, y, self._vista[0], self._vista[1]) for x, y in self._curvas]

    # --- simbólico y tabla
    @Property("QVariantMap", notify=simbolicoCambiado)
    def simbolico(self) -> dict:
        return self._simbolico

    @Slot(str, int, str)
    def calcularSimbolico(self, que: str, i: int, punto: str) -> None:
        try:
            r = calc.simbolico(self._hoja.expresion(i, con_valores=False), que, _numero(punto or "0"))
            self._simbolico = {**r, "imagen": self._dibujar_formula(r["latex"], 14), "error": ""}
        except (calc.ErrorHoja, ValueError) as e:
            self._simbolico = {"error": str(e) if isinstance(e, calc.ErrorHoja) else "El punto debe ser un número", "texto": "", "latex": "", "imagen": "", "funcion": False}
        self.simbolicoCambiado.emit()

    @Property("QVariantMap", notify=tablaCambiada)
    def tabla(self) -> dict:
        return self._tabla

    @Slot(int, str, str, str)
    def calcularTabla(self, i: int, desde: str, hasta: str, paso: str) -> None:
        try:
            filas = calc.tabla(self._hoja.expresion(i), _numero(desde), _numero(hasta), _numero(paso))
            self._tabla = {"filas": [{"x": _cifra(f["x"]), "y": _cifra(f["y"])} for f in filas], "texto": "x\tf(x)\n" + "\n".join(f"{_cifra(f['x'])}\t{_cifra(f['y'])}" for f in filas), "error": ""}
        except (calc.ErrorHoja, ValueError) as e:
            self._tabla = {"filas": [], "texto": "", "error": str(e) if isinstance(e, calc.ErrorHoja) else "Escribe números en desde, hasta y paso"}
        self.tablaCambiada.emit()

    # --- exportar
    @Slot(str, result=str)
    def exportar(self, ruta: str) -> str:
        """El plano como figura académica (PDF, SVG o PNG, por la extensión), con fondo blanco."""
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError:
            return "Para exportar hace falta el .venv del studio (Herramientas › El entorno del studio)"
        if Path(ruta).suffix.lower() not in (".pdf", ".svg", ".png"):
            ruta += ".pdf"
        color = {"azul": "#0072B2", "rojo": "#D55E00", "verde": "#009E73", "dorado": "#E69F00", "morado": "#CC79A7", "cian": "#56B4E9"}
        fig = Figure(figsize=(7, 5))
        FigureCanvasAgg(fig)
        ax, vistos, d = fig.add_subplot(), set(), self.dibujo
        for q in d["rellenos"]:
            ax.fill(q["x"], q["y"], color=color.get(q["rol"], "#5F5E5A"), alpha=0.2, linewidth=0)
        for q in d["campo"]:
            for a, b, c, e in q["tramos"]:
                ax.plot([a, c], [b, e], color=color.get(q["rol"], "#5F5E5A"), linewidth=0.8, alpha=0.7)
        nan = lambda v: [math.nan if y is None else y for y in v]
        for q in d["lineas"]:
            nombre = None if q["linea"] < 0 or q["linea"] in vistos else (self._hoja.lineas[q["linea"]]["texto"])
            vistos.add(q["linea"])
            ax.plot(nan(q["x"]), nan(q["y"]), color=color.get(q["rol"], "#333333"), linewidth=1.6, linestyle="--" if q.get("punteada") else "-", label=nombre and nombre.replace("$", ""))
        for p in d["puntos"]:
            ax.plot(p["x"], p["y"], "o", color=color.get(p["rol"], "#000000"), markersize=5)
            ax.annotate(p["nombre"], (p["x"], p["y"]), xytext=(5, 5), textcoords="offset points")
        x0, x1, y0, y1 = self._vista
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="x", ylabel="y")
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.grid(alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
        try:
            fig.savefig(ruta, dpi=300, bbox_inches="tight")
        except OSError as e:
            return f"No se pudo exportar: {e.strerror}"
        self.aviso.emit(f"Figura guardada en {Path(ruta).name}", "positivo")
        return ""

    # --- probabilidad
    @Property("QVariantList", constant=True)
    def distribuciones(self) -> list:
        return prob.catalogo()

    @Property("QVariantMap", notify=probabilidadCambiada)
    def probabilidad(self) -> dict:
        d, falta = prob.D[self._p_id], prob.validar(self._p_id, self._p_valores)
        r = {"id": self._p_id, "parametros": [{**p, "valor": v} for p, v in zip(d[1], self._p_valores)], "discreta": d[2], "a": self._p_a, "b": self._p_b, "error": falta}
        if falta:
            return r
        p = prob.intervalo(self._p_id, self._p_a, self._p_b, self._p_valores)
        ext = lambda v: "−∞" if v == -math.inf else "∞" if v == math.inf else _cifra(v)
        return {**r, "p": p, "texto": f"P({ext(self._p_a)} ≤ X ≤ {ext(self._p_b)}) = {_cifra(p)}", "textoA": ext(self._p_a), "textoB": ext(self._p_b),
                "fuera": f"fuera: {_cifra(1 - p)}", "dibujo": prob.dibujo(self._p_id, self._p_valores, self._p_a, self._p_b)}

    @Slot(str)
    def fijarDistribucion(self, ident: str) -> None:
        if ident in prob.D:
            self._p_id, self._p_valores = ident, [p["valor"] for p in prob.D[ident][1]]
            q = lambda p: float(f"{prob.cuantil(ident, p, self._p_valores):.4g}")
            self._p_a, self._p_b = q(0.1), q(0.9)
            self.probabilidadCambiada.emit()

    @Slot(int, str)
    def fijarParametroDistribucion(self, i: int, texto: str) -> None:
        try:
            v = _numero(texto)
            self._p_valores[i] = int(v) if prob.D[self._p_id][1][i]["entero"] and v == int(v) else v
        except (ValueError, IndexError, OverflowError):
            return
        self.probabilidadCambiada.emit()

    @Slot(str, str)
    def fijarIntervalo(self, a: str, b: str) -> None:
        """Los extremos; vacío es infinito."""
        try:
            self._p_a, self._p_b = _numero(a) if a.strip() else -math.inf, _numero(b) if b.strip() else math.inf
        except ValueError:
            return
        self.probabilidadCambiada.emit()

    @Slot(str, str)
    def fijarProbabilidad(self, p: str, lado: str) -> None:
        """El intervalo que encierra `p`: a la izquierda, a la derecha o al centro (el inverso)."""
        try:
            p = _numero(p)
            q = lambda v: prob.cuantil(self._p_id, v, self._p_valores)
            if prob.validar(self._p_id, self._p_valores):
                return
            self._p_a, self._p_b = {"izquierda": lambda: (-math.inf, q(p)), "derecha": lambda: (q(1 - p), math.inf), "centro": lambda: (q((1 - p) / 2), q((1 + p) / 2))}[lado]()
        except ValueError:
            self.aviso.emit("La probabilidad va entre 0 y 1", "pista")
            return
        self.probabilidadCambiada.emit()
