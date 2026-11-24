"""studio/sim_app/controladores/recorrido.py — el recorrido guiado del modelo actual (vista Recorrido).

Lleva el paso, lo que el usuario predijo y el contraste con lo que da el motor; la corrida, el gráfico y la base son
los de `Modelos` (aquí no se calcula nada dos veces). Un experimento tiene dos estados: «predecir» (la base en pantalla
y las opciones ↑ = ↓) y «observado» (el escenario corrido, el contraste y el porqué). Nada se escribe en disco."""
from __future__ import annotations

from gui_comun.qt import QObject, Property, Signal, Slot

from sim_app.servicios import corridas, fichas, formulas
from sim_app.servicios import recorrido as rec
from sim_app.servicios import simulacion as sim


class Recorrido(QObject):
    cambiado = Signal()
    modeloCambiado = Signal()

    def __init__(self, modelos, parent=None):
        super().__init__(parent)
        self.m = modelos
        self._ref = ""
        self._pasos: list[dict] = []
        self._i = 0
        self._predicho: dict[str, dict] = {}      # escenario → {magnitud: signo}
        self._visto: set[str] = set()             # escenarios ya observados
        self._cache: dict[str, dict] = {}         # escenario → corrida
        self._porque: dict[str, str] = {}         # escenario → lo que el usuario escribió
        modelos.actualCambiado.connect(self._al_cambiar_modelo)
        modelos.corridaCambiada.connect(self.cambiado)

    # ------------------------------------------------------------------ el modelo
    def _al_cambiar_modelo(self) -> None:
        if self.m.ref == self._ref and self._pasos:
            self.cambiado.emit()                  # p. ej. el color del tema: las fórmulas se vuelven a dibujar
            return
        self._ref, self._pasos, self._i = self.m.ref, [], 0
        self._predicho, self._visto, self._cache, self._porque = {}, set(), {}, {}
        self.modeloCambiado.emit()
        self.cambiado.emit()

    def _preparar(self) -> None:
        """Los pasos se arman al entrar en la vista (correr cada escenario una vez cuesta)."""
        mod = self.m._m
        if self._pasos or mod is None:
            return
        base = self._corrida("base")
        inertes = set()
        for e in mod.escenarios:
            c = self._corrida(e.nombre)
            if c.get("resultados") == base.get("resultados") and c.get("curvas", {}).get("lineas") == base.get("curvas", {}).get("lineas") \
                    and c.get("curvas", {}).get("barras") == base.get("curvas", {}).get("barras"):
                inertes.add(e.nombre)
        self._pasos = rec.pasos(mod, len(base.get("curvas", {}).get("lineas") or []), inertes)

    def _corrida(self, escenario: str) -> dict:
        if escenario not in self._cache and self.m._m is not None:
            self.m.lab.activar(self.m.disciplina)
            cambios = {} if escenario == "base" else dict(self.m._m.escenario(escenario).cambios)
            try:
                self._cache[escenario] = corridas.correr(self.m.lab.navegador(), self.m._m, cambios)
            except Exception as e:      # noqa: BLE001  un escenario que no calcula no tumba el recorrido
                self._cache[escenario] = {"resultados": [], "curvas": {}, "error": f"{type(e).__name__}: {e}"}
        return self._cache.get(escenario, {})

    @Slot()
    def entrar(self) -> None:
        self._preparar()
        self.cambiado.emit()

    # ------------------------------------------------------------------ los pasos
    def _paso(self) -> dict:
        return self._pasos[self._i] if 0 <= self._i < len(self._pasos) else {}

    @Property(int, notify=cambiado)
    def indice(self) -> int:
        return self._i

    @Property(int, notify=cambiado)
    def total(self) -> int:
        return len(self._pasos)

    @Property("QVariantList", notify=cambiado)
    def pasos(self) -> list:
        return [{"titulo": p["titulo"], "fase": p["fase"], "tipo": p["tipo"], "hecho": i < self._i} for i, p in enumerate(self._pasos)]

    @Property("QVariantMap", notify=cambiado)
    def paso(self) -> dict:
        p = self._paso()
        return dict(p) if p else {}

    @Slot(int)
    def ir(self, i: int) -> None:
        if 0 <= i < len(self._pasos):
            self._i = i
            self.cambiado.emit()

    @Slot()
    def siguiente(self) -> None:
        self.ir(self._i + 1)

    @Slot()
    def anterior(self) -> None:
        self.ir(self._i - 1)

    # ------------------------------------------------------------------ el contenido del paso
    def _formula(self, latex: str, tam: float = 18) -> str:
        return self.m.dibujar(latex, tam)

    @Property("QVariantMap", notify=cambiado)
    def ecuacion(self) -> dict:
        """En el paso de una ecuación: la tarjeta con la que se construye (grande)."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p or mod.ficha is None or p["tipo"] != "ecuacion":
            return {}
        e = mod.ficha.ecuaciones[p["i"]]
        return {"n": p["i"] + 1, "total": len(mod.ficha.ecuaciones), "nombre": e.nombre[:1].upper() + e.nombre[1:], "imagen": self._formula(e.latex, 32),
                "texto": corridas.sin_mathtext(e.latex), "significado": e.significado[:1].upper() + e.significado[1:], "origen": fichas.origen_ecuacion(e, self._cita)}

    @Property("QVariantList", notify=cambiado)
    def anteriores(self) -> list:
        """Las ecuaciones ya construidas: su nombre y su fórmula."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p or mod.ficha is None or p["tipo"] != "ecuacion":
            return []
        return [{"n": j + 1, "nombre": e.nombre[:1].upper() + e.nombre[1:], "imagen": self._formula(e.latex, 16), "texto": corridas.sin_mathtext(e.latex)}
                for j, e in enumerate(mod.ficha.ecuaciones[:p["i"]])]

    @Property("QVariantMap", notify=cambiado)
    def contexto(self) -> dict:
        """El paso de la pregunta y el de los supuestos, por partes."""
        mod, p = self.m._m, self._paso()
        F = mod.ficha if mod is not None else None
        if F is None or not p or p["tipo"] not in ("pregunta", "supuestos"):
            return {}
        if p["tipo"] == "pregunta":
            return {"pregunta": F.pregunta or mod.nombre, "contexto": F.contexto or "", "autores": F.autores or ""}
        return {"supuestos": [str(x) for x in F.supuestos], "variables": [{"simbolo": str(s), "texto": str(d)} for s, d in F.variables]}

    def _dibujable(self, latex: str) -> dict:
        return {"imagen": self._formula(latex), "texto": corridas.sin_mathtext(latex)}

    @Property("QVariantList", notify=cambiado)
    def formulas(self) -> list:
        """Las fórmulas del paso: la ecuación (y las anteriores), la derivación o las ecuaciones con sus valores."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p or mod.ficha is None:
            return []
        F = mod.ficha
        if p["tipo"] == "ecuacion":
            return [dict(self._dibujable(F.ecuaciones[j].latex), actual=j == p["i"]) for j in range(p["i"] + 1)]
        if p["tipo"] == "derivacion":
            return [dict(self._dibujable(x), actual=True) for x in F.derivacion]
        if p["tipo"] in ("equilibrio", "experimento") and mod.ecuaciones_calibradas is not None:
            valores = mod.dict_params()
            if p["tipo"] == "experimento" and self.observado:
                valores.update(mod.escenario(p["escenario"]).cambios)
            try:
                self.m.lab.activar(self.m.disciplina)
                return [dict(self._dibujable(x), actual=True) for x in mod.ecuaciones_calibradas(valores)]
            except Exception:           # noqa: BLE001
                return []
        return []

    @Property(str, notify=cambiado)
    def texto(self) -> str:
        """El texto del paso, en Markdown."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p:
            return ""
        F, tipo = mod.ficha, p["tipo"]
        lista = lambda xs: "\n".join(f"- {x}" for x in xs)
        if tipo == "pregunta":
            if F is None:
                return f"## {mod.nombre}"
            return "\n\n".join(x for x in (f"## {F.pregunta or mod.nombre}", F.contexto, f"*{F.autores}*" if F.autores else "") if x)
        if tipo == "supuestos":
            partes = ["**Supone:**\n\n" + lista(F.supuestos)] if F.supuestos else []
            if F.variables:
                partes.append("**Variables:**\n\n" + lista(f"**{s}**: {d}" for s, d in F.variables))
            return "\n\n".join(partes)
        if tipo == "ecuacion":
            e = F.ecuaciones[p["i"]]
            o = fichas.origen_ecuacion(e, self._cita).replace("*", "∗")
            return e.significado + (f"\n\n*{o}*" if o else "")
        if tipo == "derivacion":
            return "Cada línea sale de la anterior. Antes de seguir, di qué se hizo en cada paso."
        if tipo == "curva":
            lineas = self._corrida("base").get("curvas", {}).get("lineas") or []
            return f"Se agrega **{corridas.sin_mathtext(lineas[p['i'] - 1].get('etiqueta', ''))}**. ¿Qué relación del modelo dibuja y por qué tiene esa pendiente?"
        if tipo == "equilibrio":
            origen = ""
            if F and getattr(F, "graficos", None):
                g = F.graficos[0]
                origen = f"*Gráfico: {'reproduce' if g.modo == 'reproduce' else 'derivado de'} {g.figura}, {self._cita(g.fuente)}.*"
            return "\n\n".join(x for x in ((F.equilibrio if F else ""), (F.intuicion if F else ""), origen) if x)
        if tipo in ("experimento", "lectura"):
            e = mod.escenario(p["escenario"])
            cambios = ", ".join(f"{mod.parametro(k).etiqueta or k}: {mod.parametro(k).valor:g} → {v:g}" for k, v in e.cambios.items())
            if tipo == "lectura":
                return f"{e.descripcion}\n\n{e.lectura}" + ("\n\n" + " → ".join(e.cadena) if e.cadena else "")
            o = fichas.origen_escenario(e, self._cita).replace("*", "∗")
            if not self.observado:
                return f"**{e.descripcion}**\n\nQué cambia: {cambios}.\n\nAntes de correrlo, di qué le pasará a cada magnitud." + (f"\n\n*{o}*" if o else "")
            return f"**¿Por qué?** {e.lectura}" + ("\n\n**Mecanismo:** " + " → ".join(e.cadena) if e.cadena else "") + (f"\n\n*{o}*" if o else "")
        if tipo == "cierre":
            partes = []
            if F and F.limitaciones:
                partes.append("**Hasta dónde llega:**\n\n" + lista(F.limitaciones))
            if F and F.evolucion:
                partes.append("**Lo que sigue:** " + F.evolucion)
            if F and F.fuentes:
                try:
                    self.m.lab.activar(self.m.disciplina)
                    f = self.m.lab.fuentes()
                    partes.append("**Fuentes:**\n\n" + lista(f"{f.cita(x)}: {x.afirma}" for x in F.fuentes))
                except Exception:       # noqa: BLE001  sin la biblioteca, la referencia por id
                    partes.append("**Fuentes:**\n\n" + lista(f"Calibre {x.calibre_id}, p. {x.pagina}: {x.afirma}" for x in F.fuentes))
            hechos = [c for e in self._visto for c in self._contraste_de(e)]
            if hechos:
                partes.append(f"**Tus predicciones:** {sum(c['acierta'] for c in hechos)} de {len(hechos)} coincidieron con el modelo.")
            return "\n\n".join(partes)
        return ""

    def _cita(self, fuente) -> str:
        try:
            self.m.lab.activar(self.m.disciplina)
            return self.m.lab.fuentes().cita(fuente)
        except Exception:               # noqa: BLE001  sin la biblioteca, la referencia por id
            return fichas.cita_por_id(fuente)

    @Property("QVariantMap", notify=cambiado)
    def grafico(self) -> dict:
        """El gráfico del paso: las primeras curvas, la base o el escenario observado."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p or p["tipo"] not in ("curva", "equilibrio", "experimento", "lectura"):
            return {}
        c = self._corrida(p["escenario"] if p["tipo"] == "experimento" and self.observado else "base").get("curvas", {})
        if p["tipo"] == "curva":
            c = dict(c, lineas=(c.get("lineas") or [])[:p["i"]], puntos=[], equilibrio=None)
        return sim.grafico(c, mod.xlabel, mod.ylabel)

    @Property("QVariantMap", notify=cambiado)
    def graficoBase(self) -> dict:
        p = self._paso()
        if self.m._m is None or p.get("tipo") != "experimento" or not self.observado:
            return {}
        g = sim.grafico(self._corrida("base").get("curvas", {}), self.m._m.xlabel, self.m._m.ylabel)
        return g if sim.misma_vista(g, self.grafico) else {}              # otra vista: sin base debajo

    @Property("QVariantMap", notify=cambiado)
    def limites(self) -> dict:
        """Los mismos ejes en todo el paso (y en todo el recorrido de las curvas), para que solo se mueva lo que cambia."""
        mod, p = self.m._m, self._paso()
        if mod is None or not p or not self._cache:
            return {}
        g = [sim.grafico(self._corrida("base").get("curvas", {}), mod.xlabel, mod.ylabel)]
        if p["tipo"] == "experimento":
            otro = sim.grafico(self._corrida(p["escenario"]).get("curvas", {}), mod.xlabel, mod.ylabel)
            g = [*g, otro] if sim.misma_vista(g[0], otro) else [otro if self.observado else g[0]]
        return sim.unir_limites(*g)

    # ------------------------------------------------------------------ predecir, observar, contrastar
    @Property(bool, notify=cambiado)
    def observado(self) -> bool:
        return self._paso().get("escenario", "") in self._visto

    def _magnitudes(self, escenario: str) -> list[str]:
        mod = self.m._m
        return rec.magnitudes(self._corrida("base").get("resultados", []), self._corrida(escenario).get("resultados", []),
                              [q.etiqueta or q.nombre for q in mod.parametros])

    @Property("QVariantList", notify=cambiado)
    def predicciones(self) -> list:
        """[{magnitud, predicho}] del experimento actual."""
        p = self._paso()
        if self.m._m is None or p.get("tipo") != "experimento":
            return []
        hecho = self._predicho.get(p["escenario"], {})
        return [{"magnitud": k, "predicho": hecho.get(k, "")} for k in self._magnitudes(p["escenario"])]

    @Slot(str, str)
    def predecir(self, magnitud: str, signo: str) -> None:
        p = self._paso()
        if p.get("tipo") == "experimento" and not self.observado and signo in rec.SIGNOS:
            self._predicho.setdefault(p["escenario"], {})[magnitud] = signo
            self.cambiado.emit()

    @Property(bool, notify=cambiado)
    def puedeObservar(self) -> bool:
        ps = self.predicciones
        return all(x["predicho"] for x in ps)

    @Slot(result=bool)
    def observar(self) -> bool:
        """Corre el escenario y muestra el contraste; pide antes todas las predicciones."""
        p = self._paso()
        if p.get("tipo") != "experimento" or not self.puedeObservar:
            return False
        self._visto.add(p["escenario"])
        self.cambiado.emit()
        return True

    @Slot()
    def repetir(self) -> None:
        e = self._paso().get("escenario", "")
        self._visto.discard(e)
        self._predicho.pop(e, None)
        self.cambiado.emit()

    def _contraste_de(self, escenario: str) -> list[dict]:
        return rec.contrastar(self._predicho.get(escenario, {}), self._corrida("base").get("resultados", []),
                              self._corrida(escenario).get("resultados", []))

    @Property("QVariantList", notify=cambiado)
    def contraste(self) -> list:
        return self._contraste_de(self._paso()["escenario"]) if self._paso().get("tipo") == "experimento" and self.observado else []

    @Property(str, notify=cambiado)
    def porque(self) -> str:
        return self._porque.get(self._paso().get("escenario", ""), "")

    @Slot(str)
    def escribirPorque(self, texto: str) -> None:
        e = self._paso().get("escenario", "")
        if e:
            self._porque[e] = texto           # sin `cambiado`: el campo conserva el cursor

    @Slot()
    def explorar(self) -> None:
        """Lleva el escenario del paso a los deslizadores de la vista Simulación."""
        p = self._paso()
        if p.get("escenario"):
            self.m.aplicarEscenario(p["escenario"])
