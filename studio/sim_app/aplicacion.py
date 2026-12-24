"""studio/sim_app/aplicacion.py — arma Simuladores Studio: la aplicación (gui_comun.nucleo), los controladores, el
registro de acciones (menú, paleta, atajos) y carga `qml/Main.qml` (VentanaBase, reingeniería del 2026-11-02).

Toda operación existe una sola vez, aquí, en `Acciones`, con su estado (lectura, simulación, escritura, instalación).
El experimento: F5 corre el escenario, Ctrl+T verifica, Ctrl+Mayús+R vuelve a la base y mover un parámetro recalcula
en vivo; Ctrl+1–8 las vistas en el orden en que se ven, F9 el catálogo, Ctrl+Mayús+T las verificaciones al pie,
Ctrl+F buscar un modelo. Las demás operaciones del catálogo (`op.<id>`) se eligen en la vista Laboratorio y Ctrl+Intro
las aplica tras confirmar con la orden exacta.
Abrir el modelo y mostrarlo en Dolphin son de `escritorio` de la base. Lo que necesita un diálogo o una vista lo pide a
QML por `Interfaz.pedir`. Python no construye interfaz; la ventana no edita ningún modelo.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from gui_comun.acciones import Acciones, StandardKey
from gui_comun.consola import Consola
from gui_comun.nucleo import Aplicacion
from gui_comun.qt import Property, QObject, Signal, Slot
from gui_comun.tareas import Tareas

from sim_app import APP_NAME, APP_VERSION, ORG_NAME
from sim_app.controladores.calculadora import Calculadora
from sim_app.controladores.medidas import Medidas
from sim_app.controladores.ajustes import Ajustes
from sim_app.controladores.espacio import Espacio
from sim_app.controladores.modelos import Modelos
from sim_app.controladores.operaciones import Operaciones
from sim_app.controladores.recorrido import Recorrido
from sim_app.servicios import laboratorio as lab
from sim_app.servicios import operaciones as ops
from sim_app.servicios import rutas

APP_DIR = Path(__file__).resolve().parent
QML_DIR = APP_DIR / "qml"
RECURSOS_DIR = APP_DIR / "recursos"
REPO = rutas.REPO
APP_ID = "simuladores-studio"
NOMBRE = APP_NAME
DESCRIPCION = ("Un laboratorio de simulación: los modelos de cada disciplina (macroeconomía, estadística) en un espacio de trabajo con "
               "el gráfico que se redibuja al mover los parámetros, el escenario frente a la base, la sensibilidad de un parámetro, los "
               "resultados numéricos, la ficha pedagógica y las verificaciones del motor. Un resultado solo se presenta como válido si "
               "las verificaciones del modelo pasan. La ventana no edita ningún modelo: el rigor es del motor.")
ACENTO = "lima"
# Las vistas del espacio de simulación. Su posición aquí es su índice (el de `StackLayout` de Main.qml, el de
# `capturar.py --vista` y el de `pedir("vista", indice=…)`): no se reordena. Los iconos son simbólicos (de acción): el
# selector los dibuja como máscara del color del texto, y uno de aplicación a todo color (`utilities-terminal`,
# `accessories-calculator`) sale como un cuadrado macizo. Ninguno se repite.
VISTAS = (("simulacion", "&Simulación", "office-chart-line"), ("comparacion", "&Comparación", "view-split-left-right"),
          ("sensibilidad", "Se&nsibilidad", "adjustlevels"), ("ficha", "&Ficha", "documentinfo"),
          ("verificaciones", "&Verificaciones", "checkmark"), ("laboratorio", "&Laboratorio", "dialog-scripts"),
          ("recorrido", "&Recorrido", "media-playlist-play"), ("calculadora", "Calcu&ladora", "office-chart-scatter"))
# El orden en que se ven (selector y menú Ver) y, por eso, el de sus atajos: Ctrl+1 es la primera a la vista. El
# recorrido va primero: se entra por la pregunta y la predicción, no por los deslizadores (decisión del 2026-11-24).
ORDEN_VISTAS = ("recorrido", "simulacion", "comparacion", "sensibilidad", "ficha", "verificaciones", "laboratorio", "calculadora")


def vistas_en_orden() -> list[dict]:
    """Las vistas como se ven, cada una con su índice interno y su atajo: `[{indice, nombre, texto, icono, atajo}]`."""
    indice = {nombre: i for i, (nombre, _t, _i) in enumerate(VISTAS)}
    return [{"indice": indice[n], "nombre": n, "texto": VISTAS[indice[n]][1].replace("&", ""), "icono": VISTAS[indice[n]][2], "atajo": f"Ctrl+{pos}"}
            for pos, n in enumerate(ORDEN_VISTAS, start=1)]


def datos_lanzador() -> dict:
    return dict(app_id=APP_ID, nombre=NOMBRE, comentario="Laboratorio computacional: modelos de economía y estadística que se derivan, simulan y ven",
                orden=[rutas.interprete(), str(APP_DIR.parent / "main.py")], logo_svg=(RECURSOS_DIR / "marca.svg").read_text(encoding="utf-8"),
                acento=ACENTO, categorias="Education;Economy;Math;", palabras="macroeconomía;estadística;simulador;modelo;IS-LM;laboratorio;")


class Interfaz(QObject):
    pedir = Signal(str, "QVariantMap")
    vistas = Property("QVariantList", lambda self: vistas_en_orden(), constant=True)     # el selector de Main.qml

    @Slot(str)
    def abrir(self, nombre: str) -> None:
        self.pedir.emit(nombre, {})


def construir(app: Aplicacion, cache: Path | None = None, datos: Path | None = None, raiz: Path | None = None) -> dict:
    """Crea controladores y acciones, y los expone al QML. Devuelve lo creado (para las pruebas y las capturas)."""
    consola = Consola()
    tareas = Tareas(consola)
    interfaz = Interfaz()
    ajustes = Ajustes()
    espacio = Espacio(consola, ajustes)
    modelos = Modelos(espacio, consola, cache=cache, datos=datos, raiz=raiz)
    recorrido_guiado = Recorrido(modelos)
    app.app.aboutToQuit.connect(modelos.apagar)        # el hilo aparte del recálculo en vivo (L4)
    medidas = Medidas(modelos)
    calculadora = Calculadora(modelos.dibujar)
    operaciones = Operaciones(espacio, modelos, ajustes, consola, tareas, cache=cache)
    acciones = Acciones()
    acciones.estandar(NOMBRE, paneles=False)
    pedir = lambda que, **datos_: (lambda *_: interfaz.pedir.emit(que, datos_))
    disciplinas = [d["nombre"] for d in modelos.disciplinas]
    escritorio = app.escritorio

    # --- Archivo
    acciones.registrar("archivo.abrir", "&Abrir el archivo del modelo", "document-open", None, "Archivo", habilitada=False, operacion="lectura",
                       al_disparar=lambda *_: escritorio.abrirConAplicacion(modelos.archivo), descripcion="El .py del modelo con la aplicación del sistema (el editor)")
    acciones.registrar("archivo.carpeta", "Mostrar en &Dolphin", "system-file-manager", "Ctrl+Shift+O", "Archivo", habilitada=False, operacion="lectura",
                       al_disparar=lambda *_: escritorio.mostrarEnDolphin(modelos.archivo or modelos.carpetaDisciplina), descripcion="El archivo del modelo señalado en su carpeta")
    acciones.registrar("archivo.terminal", "Abrir &terminal en la disciplina", "utilities-terminal", "Shift+F4", "Archivo",
                       al_disparar=lambda *_: espacio.abrirTerminal(modelos.carpetaDisciplina), descripcion="Una terminal en la carpeta de la disciplina (main.py …)")
    acciones.registrar("archivo.copiar", "Copiar la &referencia", "edit-copy", "Ctrl+Shift+C", "Archivo", habilitada=False,
                       al_disparar=lambda *_: espacio.copiar(modelos.ref), descripcion="«disciplina/id», como la citan divulgacion y los cursos")
    acciones.registrar("archivo.catalogo", "Abrir &catalogo.json", "application-json", None, "Archivo", operacion="lectura",
                       al_disparar=lambda *_: escritorio.abrirConAplicacion(str(modelos.raiz / "catalogo.json")))
    # --- Editar
    acciones.registrar("editar.buscar", "&Buscar un modelo", "edit-find", StandardKey.Find, "Editar", al_disparar=pedir("buscar"),
                       descripcion="El campo de búsqueda del catálogo")
    # --- Ver: el catálogo, las vistas del espacio de simulación, la disciplina y el estado
    acciones.registrar("ver.catalogo", "Mostrar u ocultar el &catálogo", "sidebar-expand-left", "F9", "Ver", al_disparar=pedir("catalogo"))
    acciones.registrar("ver.verificaciones", "Mostrar u ocultar las &verificaciones al pie", "checkmark", "Ctrl+Shift+T", "Ver", al_disparar=pedir("verificaciones"),
                       descripcion="Las verificaciones del modelo contra la teoría, con su fuente, bajo el gráfico y los parámetros")
    textos = {nombre: texto for nombre, texto, _i in VISTAS}
    for v in vistas_en_orden():       # el atajo es la posición a la vista, no el índice interno
        acciones.registrar(f"ver.vista.{v['nombre']}", textos[v["nombre"]], v["icono"], v["atajo"], "Ver › Vista", al_disparar=pedir("vista", indice=v["indice"]))
    acciones.registrar("ver.disciplina", "&Todas las disciplinas", "view-list-tree", None, "Ver › Disciplina", marcable=True,
                       al_disparar=lambda *_: (espacio.fijarEstado(""), espacio.fijarDisciplina("")))
    for i, d in enumerate(disciplinas, start=1):
        acciones.registrar(f"ver.disciplina.{d}", f"&{i} {lab.nombre_de(d)}", lab.icono_de(d), None, "Ver › Disciplina", marcable=True,
                           al_disparar=lambda *_, n=d: (espacio.fijarEstado(""), espacio.fijarDisciplina(n)))
    acciones.registrar("ver.estado", "Todos los &estados", "", None, "Ver › Estado", marcable=True, al_disparar=lambda *_: espacio.fijarEstado(""))
    for e, t in (("verificado", "&Verificados"), ("diferencias", "Con &diferencias"), ("sin_verificar", "&Sin verificar")):
        acciones.registrar(f"ver.estado.{e}", t, "", None, "Ver › Estado", marcable=True, al_disparar=lambda *_, n=e: espacio.fijarEstado(n))
    acciones.registrar("ver.releer", "&Releer el catálogo", "view-refresh", "F6", "Ver", al_disparar=lambda *_: modelos.recargar(), operacion="lectura",
                       descripcion="Vuelve a leer catalogo.json y los estados de verificación")
    acciones.registrar("ver.figura", "Ver la &figura académica", "office-chart-area", "Ctrl+G", "Ver", marcable=True, marcada=ajustes.figuraAcademica,
                       al_disparar=lambda *_, m=None: figura_academica(), descripcion="La figura de matplotlib (fondo blanco, la paleta del laboratorio) en vez del gráfico en vivo")
    acciones.registrar("ver.salida", "La &salida del motor", "utilities-terminal", "F8", "Ver", al_disparar=pedir("salida"))
    # --- Modelo · Disciplina · Laboratorio: elegir cada operación
    for o in ops.OPERACIONES:
        acciones.registrar(f"op.{o.id}", o.titulo, o.icono, None, dict(ops.GRUPOS)[o.grupo], al_disparar=lambda *_, i=o.id: (operaciones.fijar(i), interfaz.pedir.emit("vista", {"indice": 5})),
                           descripcion=o.descripcion)
    acciones.registrar("op.simular", "&Correr la operación", "media-playback-start", None, "Modelo", al_disparar=operaciones.simular, operacion="simulacion",
                       descripcion="Corre la operación elegida en Laboratorio: el motor en proceso, la CLI del laboratorio o el plan de lo que se escribiría")
    acciones.registrar("op.aplicar", "&Aplicar…", "dialog-ok-apply", "Ctrl+Return", "Modelo", habilitada=False, al_disparar=pedir("aplicar"), operacion="escritura",
                       consecuencias=lambda: operaciones.textoConfirmacion, descripcion="Muestra la orden exacta y lo que toca; si confirmas, escribe de verdad")
    acciones.registrar("op.cancelar", "Ca&ncelar la operación", "process-stop", None, "Modelo", habilitada=False, al_disparar=operaciones.cancelar)
    acciones.registrar("modelo.correr", "&Correr", "media-playback-start", StandardKey.Refresh, "Modelo", habilitada=False, operacion="simulacion",
                       al_disparar=lambda *_: (operaciones.fijar("correr"), operaciones.simular()),
                       descripcion="Calcula el escenario con el motor; en vivo, mover un parámetro ya lo hace")
    acciones.registrar("modelo.verificar", "&Verificar", "checkmark", "Ctrl+T", "Modelo", habilitada=False, operacion="simulacion",
                       al_disparar=lambda *_: (operaciones.fijar("verificar"), operaciones.simular()),
                       descripcion="Corre las verificaciones del modelo: solo un modelo verificado da resultados válidos")
    acciones.registrar("modelo.restablecer", "&Restablecer", "edit-undo", "Ctrl+Shift+R", "Modelo", habilitada=False, al_disparar=lambda *_: modelos.restablecer(),
                       descripcion="Vuelve a la base: los valores por defecto del modelo")
    acciones.registrar("modelo.vivo", "Recalcular en &vivo", "media-playlist-repeat", None, "Modelo", marcable=True, marcada=modelos.vivo,
                       al_disparar=lambda *_: setattr(modelos, "vivo", acciones.accion("modelo.vivo").marcada),
                       descripcion="Mover un parámetro recalcula el escenario (se apaga solo para un modelo que tarda más de 400 ms)")
    acciones.registrar("modelo.recorrido", "Recorrido &guiado…", "media-playlist-play", None, "Modelo", al_disparar=pedir("vista", indice=6),
                       descripcion="El modelo paso a paso: pregunta, construcción, predicción, observación y explicación")
    # --- Calculadora (2026-12-23): la hoja gráfica y la de probabilidad
    acciones.registrar("calc.abrir", "&Calculadora gráfica", "accessories-calculator", None, "Calculadora", al_disparar=pedir("calculadora", pestana="medir"),
                       descripcion="Funciones, ecuaciones, puntos y deslizadores en un plano (como GeoGebra); no hace falta un modelo")
    acciones.registrar("calc.simbolico", "Cálculo &simbólico", "math_int", None, "Calculadora", al_disparar=pedir("calculadora", pestana="simbolico"),
                       descripcion="Derivar, integrar, resolver, límites, Taylor, factorizar y elasticidad, con fórmula exacta")
    acciones.registrar("calc.probabilidad", "&Probabilidad", "office-chart-area", None, "Calculadora", al_disparar=pedir("calculadora", pestana="probabilidad"),
                       descripcion="P(a ≤ X ≤ b) y cuantiles de quince distribuciones, con el área sombreada")
    acciones.registrar("calc.celdas", "Hoja de &celdas", "table", None, "Calculadora", al_disparar=pedir("calculadora", pestana="celdas"),
                       descripcion="A1, B2…: números, fórmulas y textos que se usan en cualquier línea")
    acciones.registrar("calc.ordenes", "&Órdenes de la calculadora", "help-contents", None, "Calculadora", al_disparar=pedir("calculadora", pestana="ordenes"),
                       descripcion="Las casi cuatrocientas órdenes, con su ejemplo; se buscan en español o en inglés")
    acciones.registrar("calc.geogebra", "&Importar un archivo de GeoGebra…", "document-import", None, "Calculadora", al_disparar=pedir("calculadora", pestana="medir", importar=True),
                       descripcion="Un .ggb como hoja, comparado con los valores que GeoGebra guardó")
    for nombre in calculadora.ejemplos:
        acciones.registrar(f"calc.ejemplo.{nombre}", nombre, "office-chart-line", None, "Calculadora › Ejemplos",
                           al_disparar=lambda *_, n=nombre: (calculadora.ejemplo(n), interfaz.pedir.emit("calculadora", {"pestana": "medir"})))
    # --- Herramientas
    acciones.registrar("herr.lanzador", "Instalar el acceso &directo", "application-x-executable", None, "Herramientas", al_disparar=lambda *_: instalar_lanzador(),
                       operacion="instalacion", consecuencias="Escribe el lanzador .desktop y el icono de Simuladores Studio en el menú de aplicaciones de tu usuario (install.sh).")
    acciones.registrar("herr.venv", "El &entorno del studio…", "python", None, "Herramientas", al_disparar=pedir("venv"),
                       descripcion="Qué intérprete corre las CLI y la figura académica, y cómo crear el .venv (matplotlib)")
    # --- Ayuda
    acciones.registrar("ayuda.manual", "&Manual de Simuladores Studio", "help-contents", StandardKey.HelpContents, "Ayuda", operacion="lectura",
                       al_disparar=lambda *_: escritorio.abrirConAplicacion(str(REPO / "studio" / "README.md")))
    acciones.registrar("ayuda.disciplina", "&Diseño de la disciplina", "help-hint", None, "Ayuda", al_disparar=lambda *_: abrir_diseno(), operacion="lectura",
                       descripcion="El documento de diseño de la disciplina del modelo (docs/laboratorio-<disciplina>.md)")

    acciones.definir_menus([
        ("&Archivo", ["archivo.abrir", "archivo.carpeta", "archivo.terminal", "archivo.copiar", "|", "archivo.catalogo", "|", "app.salir"]),
        ("&Editar", ["editar.buscar"]),
        ("&Ver", ["ver.catalogo", "ver.verificaciones", "|"] + [f"ver.vista.{n}" for n in ORDEN_VISTAS] + ["ver.salida", "|",
                  ("&Disciplina", ["ver.disciplina"] + [f"ver.disciplina.{d}" for d in disciplinas]),
                  ("&Estado", ["ver.estado", "ver.estado.verificado", "ver.estado.diferencias", "ver.estado.sin_verificar"]), "|",
                  "ver.figura", "ver.releer", "|", "ventana.pantalla_completa"]),
        ("&Modelo", ["modelo.correr", "modelo.verificar", "modelo.restablecer", "modelo.vivo", "|"]
                    + [f"op.{o.id}" for o in ops.de_grupo("modelo")] + ["|", "modelo.recorrido"]),
        ("&Disciplina", [f"op.{o.id}" for o in ops.de_grupo("disciplina")]),
        ("&Laboratorio", [f"op.{o.id}" for o in ops.de_grupo("laboratorio")] + ["|", "op.simular", "op.aplicar", "op.cancelar"]),
        ("&Calculadora", ["calc.abrir", "calc.simbolico", "calc.probabilidad", "calc.celdas", "|", "calc.ordenes", "calc.geogebra", "|", ("&Ejemplos", [f"calc.ejemplo.{n}" for n in calculadora.ejemplos])]),
        ("&Herramientas", ["herr.lanzador", "herr.venv", "|", "ventana.paleta"]),
        ("A&justes", ["app.ajustes"]),
        ("Ay&uda", ["ayuda.manual", "ayuda.disciplina", "app.acerca"]),
    ])
    acciones.anadir_fuente(espacio.entradas_paleta)
    acciones.anadir_fuente(operaciones.entradas_paleta)
    acciones.anadir_fuente(modelos.entradas_paleta)

    def instalar_lanzador() -> None:
        if not tareas.activa:
            tareas.proceso("Instalando el acceso directo", ["bash", str(REPO / "install.sh")], cwd=str(REPO))

    def abrir_diseno() -> None:
        d = modelos.disciplina or espacio.disciplina
        docs = Path(modelos.raiz) / d / "docs" if d else None
        archivo = next(iter(sorted(docs.glob("laboratorio-*.md"))), None) if docs and docs.is_dir() else None
        escritorio.abrirConAplicacion(str(archivo if archivo else REPO / "README.md"))

    def figura_academica() -> None:
        ajustes.figuraAcademica = acciones.accion("ver.figura").marcada
        if ajustes.figuraAcademica and modelos.hayActual:
            modelos.pedirFigura()

    def filtro_cambiado():
        acciones.marcar("ver.disciplina", espacio.disciplina == "")
        for d in disciplinas:
            acciones.marcar(f"ver.disciplina.{d}", espacio.disciplina == d)
        acciones.marcar("ver.estado", espacio.estado == "")
        for e in ("verificado", "diferencias", "sin_verificar"):
            acciones.marcar(f"ver.estado.{e}", espacio.estado == e)
        disponibilidad()

    def disponibilidad():
        activa = tareas.activa
        hay = modelos.hayActual
        for nombre in ("archivo.abrir", "archivo.carpeta", "archivo.copiar"):
            acciones.habilitar(nombre, hay)
        acciones.habilitar("modelo.correr", hay and modelos.cargado and not activa)
        acciones.marcar("modelo.vivo", modelos.vivo)
        disciplina = operaciones._disciplina()
        for o in ops.OPERACIONES:
            acciones.accion(f"op.{o.id}").visible = ops.disponible(o, modelos.raiz, disciplina)
        acciones.habilitar("modelo.verificar", hay and modelos.cargado and not activa)
        acciones.habilitar("modelo.restablecer", hay and modelos.cargado)
        acciones.habilitar("ver.figura", modelos.hayMatplotlib)
        acciones.habilitar("op.simular", operaciones.puedeSimular)
        b = acciones.accion("op.aplicar")
        b.visible = operaciones.escribe
        acciones.habilitar("op.aplicar", operaciones.puedeAplicar)
        acciones.habilitar("op.cancelar", operaciones.enCurso)
        acciones.habilitar("ver.releer", not activa)
        acciones.habilitar("herr.lanzador", not activa)

    def barra_estado():
        espacio.fijarResumen(modelos.resumen)
        partes = []
        if modelos.hayActual:
            partes.append(f"{modelos.id} · {modelos.textoEstado}" + (f" · escenario {modelos.escenario}" if modelos.cargado else ""))
        if operaciones.hayOperacion:
            partes.append(operaciones.titulo)
        espacio.fijarContexto(" · ".join(partes))

    def figura_si_toca():
        if ajustes.figuraAcademica and modelos.hayActual and modelos.hayMatplotlib:
            modelos.pedirFigura()

    espacio.filtroCambiado.connect(filtro_cambiado)
    modelos.cambiado.connect(lambda: (disponibilidad(), barra_estado()))
    modelos.actualCambiado.connect(lambda: (disponibilidad(), barra_estado(), figura_si_toca()))
    modelos.valoresCambiados.connect(lambda: (disponibilidad(), barra_estado()))
    modelos.corridaCambiada.connect(lambda: (disponibilidad(), figura_si_toca()))
    modelos.vivoCambiado.connect(disponibilidad)
    operaciones.cambiado.connect(lambda: (disponibilidad(), barra_estado()))
    tareas.cambiada.connect(disponibilidad)
    filtro_cambiado()
    barra_estado()

    piezas = dict(consola=consola, tareas=tareas, interfaz=interfaz, ajustes=ajustes, espacio=espacio, modelos=modelos, operaciones=operaciones, acciones=acciones,
                  recorrido=recorrido_guiado, medidas=medidas, calculadora=calculadora)
    for nombre, objeto in piezas.items():
        app.exponer(nombre, objeto)
    app.exponer("descripcionStudio", DESCRIPCION)
    app._piezas = piezas
    return piezas


def relanzar_con_venv(argv: list[str], guion: Path | None = None) -> None:
    """Si existe el .venv del repo y no es el intérprete actual, relanza `guion` (por omisión main.py) con él (rediseño S9)."""
    venv = rutas.venv_dir() / "bin" / "python"
    ya_dentro = Path(sys.prefix).resolve() == rutas.venv_dir().resolve()      # el ejecutable del .venv es un enlace al del sistema: se mira el prefijo
    if venv.is_file() and not ya_dentro and not os.environ.get(rutas.VARIABLE_SIN_VENV):
        os.execv(str(venv), [str(venv), str(guion or APP_DIR.parent / "main.py"), *argv])


def main(argv: list[str]) -> int:
    relanzar_con_venv(argv)
    if not rutas.hay_venv():
        print(f"{NOMBRE}: sin el entorno del studio no hay matplotlib: la figura académica, las fórmulas, los reportes y las CLI del laboratorio no "
              f"están (correr y verificar un modelo sí). Créalo con:\n  {rutas.orden_crear_venv()}", file=sys.stderr)
    from gui_comun import lanzador
    atendido = lanzador.desde_main(argv, **datos_lanzador())
    if atendido is not None:
        return atendido
    app = Aplicacion(APP_ID, NOMBRE, version=APP_VERSION, organizacion=ORG_NAME, nombre_ajustes=APP_NAME)
    construir(app)
    return app.ejecutar(QML_DIR / "Main.qml", humo="--smoke" in argv)
