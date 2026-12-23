"""studio/sim_app/controladores/medidas.py — las herramientas sobre el gráfico de un modelo: medir sus curvas (`servicios.herramientas`), dejar rastro de
las anteriores, animar un parámetro y ver los valores en una tabla.

Nada de esto cambia el modelo ni su validez: animar mueve el mismo deslizador que la persona, y el rastro son corridas ya hechas. Las medidas se
repiten solas en cada corrida, así que se ve cómo se mueve un cruce al arrastrar un parámetro.
"""
from __future__ import annotations

from gui_comun.qt import QObject, QTimer, Property, Signal, Slot

from sim_app.servicios import herramientas as h

HERRAMIENTAS = (("cruces", "Cruces de dos curvas", 2), ("extremos", "Máximos y mínimos", 1), ("ceros", "Cortes con el eje", 1), ("pendiente", "Pendiente y elasticidad en un punto", 1),
                ("area", "Área bajo la curva", 1), ("area_entre", "Área entre dos curvas", 2))
MAX_RASTRO = 12


def _cifra(v) -> str:
    return "—" if v is None else f"{v:.5g}".replace(".", ",")


class Medidas(QObject):
    cambiadas = Signal()
    animacionCambiada = Signal()
    aviso = Signal(str, str)

    def __init__(self, modelos, parent=None):
        super().__init__(parent)
        self._modelos = modelos
        self._pedidos, self._resultados, self._capa = [], [], {}
        self._rastro_activo, self._rastro, self._previo = False, [], []
        self._animado, self._sentido = "", 1
        self._reloj = QTimer(self)
        self._reloj.setInterval(260)                           # por encima de la espera del recálculo en vivo (150 ms)
        self._reloj.timeout.connect(self._paso)
        modelos.corridaCambiada.connect(self._al_correr)
        modelos.actualCambiado.connect(self._al_cambiar_modelo)

    herramientas = Property("QVariantList", lambda self: [{"id": i, "texto": t, "curvas": n} for i, t, n in HERRAMIENTAS], constant=True)

    def _lineas(self) -> list:
        return (self._modelos.grafico or {}).get("lineas") or []

    @Property("QVariantList", notify=cambiadas)
    def curvas(self) -> list:
        return [q.get("nombre") or f"curva {i + 1}" for i, q in enumerate(self._lineas())]

    @Property("QVariantList", notify=cambiadas)
    def resultados(self) -> list:
        return self._resultados

    @Property("QVariantMap", notify=cambiadas)
    def capa(self) -> dict:
        """Lo que se suma al gráfico: {puntos, tramos} (las marcas de las medidas, la tangente y el rastro)."""
        return self._capa

    @Property(bool, notify=cambiadas)
    def rastro(self) -> bool:
        return self._rastro_activo

    @Property(str, notify=animacionCambiada)
    def animado(self) -> str:
        return self._animado

    @Slot(str, int, int, str, str)
    def medir(self, que: str, i: int, j: int, a: str, b: str) -> None:
        self._pedidos.append((que, i, j, a, b))
        self._rehacer()

    @Slot(int)
    def quitar(self, k: int) -> None:
        if 0 <= k < len(self._pedidos):
            self._pedidos.pop(k)
            self._rehacer()

    @Slot(bool)
    def fijarRastro(self, activo: bool) -> None:
        self._rastro_activo, self._rastro = activo, []
        self._previo = self._lineas()
        self._rehacer()

    @Slot(str)
    def animar(self, nombre: str) -> None:
        """Lleva el parámetro de un extremo a otro de su rango, ida y vuelta, por el mismo camino que el deslizador."""
        self._animado = "" if self._animado == nombre else nombre
        if self._animado and not self._modelos.vivo:
            self._modelos.vivo = True
        self._reloj.start() if self._animado else self._reloj.stop()
        self.animacionCambiada.emit()

    def _paso(self) -> None:
        p = next((q for q in self._modelos.parametros if q["nombre"] == self._animado), None)
        if p is None:
            self.animar(self._animado)
            return
        if self._modelos.calculando:
            return                                             # un modelo lento: se espera a que termine el paso anterior
        lo, hi = float(p["minimo"]), float(p["maximo"])
        v = self._modelos.valores[self._animado] + self._sentido * (hi - lo) / 40
        if not lo < v < hi:
            v, self._sentido = min(max(v, lo), hi), -self._sentido
        self._modelos.fijarValor(self._animado, v)

    def _al_cambiar_modelo(self) -> None:
        if self._animado:
            self.animar(self._animado)
        self._pedidos, self._rastro, self._previo = [], [], []
        self._rehacer()

    def _al_correr(self) -> None:
        ahora = self._lineas()
        if self._rastro_activo and self._previo and ahora != self._previo:
            self._rastro = [*self._rastro, self._previo][-MAX_RASTRO:]
        self._previo = ahora
        self._rehacer()

    def _rehacer(self) -> None:
        lineas, puntos, tramos = self._lineas(), [], []
        for foto in self._rastro:
            tramos += [{"x": q["x"], "y": q["y"], "rol": "gris", "tenue": True} for q in foto]
        self._resultados = []
        for que, i, j, a, b in self._pedidos:
            titulo = next(t for k, t, _n in HERRAMIENTAS if k == que)
            try:
                f, g = lineas[i], lineas[j] if que in ("cruces", "area_entre") else None
                titulo += f": {f.get('nombre', '')}" + (f" y {g.get('nombre', '')}" if g else "")
                texto = self._una(que, f, g, a, b, puntos, tramos)
                self._resultados.append({"titulo": titulo, "texto": texto, "error": False})
            except (ValueError, IndexError) as e:
                self._resultados.append({"titulo": titulo, "error": True, "texto": "Esa curva ya no está en el gráfico" if isinstance(e, IndexError) else
                                         "Escribe un número" if "could not convert" in str(e) else str(e)})
        self._capa = {"puntos": puntos, "tramos": tramos}
        self.cambiadas.emit()

    @staticmethod
    def _una(que, f, g, a, b, puntos, tramos) -> str:
        n = lambda t: float(str(t).strip().replace(",", ".").replace("−", "-"))
        if que == "pendiente":
            p = h.pendiente(f, n(a))
            puntos.append({"x": p["x"], "y": p["y"], "nombre": ""})
            tramos.append({**p["recta"], "rol": "texto"})
            return f"en {_cifra(p['x'])}: valor {_cifra(p['y'])} · pendiente {_cifra(p['pendiente'])} · elasticidad {_cifra(p['elasticidad'])}"
        if que in ("area", "area_entre"):
            r = h.area(f, n(a), n(b), g)
            return f"de {_cifra(r['desde'])} a {_cifra(r['hasta'])}: {_cifra(r['area'])}"
        ps = h.cruces(f, g) if que == "cruces" else h.ceros(f) if que == "ceros" else h.extremos(f)
        puntos += [{"x": p["x"], "y": p["y"], "nombre": ""} for p in ps]
        return "; ".join((p["que"] + " " if que == "extremos" else "") + f"({_cifra(p['x'])}; {_cifra(p['y'])})" for p in ps[:8]) or "ninguno en el rango del gráfico"

    @Slot(int, result="QVariantMap")
    def tabla(self, n: int) -> dict:
        try:
            t = h.tabla(self._lineas(), n)
        except ValueError as e:
            return {"columnas": [], "filas": [], "texto": "", "error": str(e)}
        filas = [[_cifra(v) for v in f] for f in t["filas"]]
        cols = [(self._modelos.grafico or {}).get("etiquetaX") or "x", *t["columnas"][1:]]
        return {"columnas": cols, "filas": filas, "texto": "\n".join("\t".join(f) for f in [cols, *filas]), "error": ""}
