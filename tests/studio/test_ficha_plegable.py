"""tests/studio/test_ficha_plegable.py — la ficha pedagógica con divulgación progresiva (2026-12-24): se abre con la
pregunta, el fundamento y las ecuaciones; lo demás va plegado bajo su título y se despliega. Nada se borra: el texto
largo es contenido del modelo."""
from __future__ import annotations

import json

import pytest

from conftest import correr_python, entorno_gui, requiere_binding, requiere_sistema


@pytest.fixture
def modelos(app, muestra_sesion, ajustes_temporales):
    from gui_comun.consola import Consola
    from sim_app.controladores.ajustes import Ajustes
    from sim_app.controladores.espacio import Espacio
    from sim_app.controladores.modelos import Modelos

    consola, ajustes = Consola(), Ajustes()
    m = Modelos(Espacio(consola, ajustes), consola, cache=ajustes_temporales / "cache" / "studio", datos=ajustes_temporales / "datos", raiz=muestra_sesion.raiz)
    m.verificar_al_abrir = False
    yield m
    m.apagar()


@requiere_binding
def test_la_ficha_se_abre_plegada_y_no_pierde_nada(modelos):
    from sim_app.servicios import fichas

    m = modelos
    m.irA("demo/d01")
    bloques = m.fichaBloques
    titulos = [b["titulo"] for b in bloques]
    assert titulos[0] == "" and bloques[0]["abierto"] is True and bloques[0]["pregunta"]            # la pregunta, siempre a la vista
    abiertos = [b["titulo"] for b in bloques if b["abierto"] and b["titulo"]]
    assert abiertos and set(abiertos) <= set(fichas.ABIERTOS)
    plegados = [b["titulo"] for b in bloques if not b["abierto"]]
    assert {"Parámetros", "Supuestos y límites", "Experimentos"} <= set(plegados)                    # están: plegados, no borrados
    assert all(b["titulo"] for b in bloques[1:]), titulos                                           # todo bloque plegable tiene nombre
    assert next(b for b in bloques if b["titulo"] == "Ecuaciones")["cuenta"] == 3


FICHA = """
import sys, json; sys.path.insert(0, sys.argv[1])
from sim_app import aplicacion
from gui_comun.nucleo import Aplicacion
from gui_comun.qt import QObject, QTimer
from PySide6.QtQml import QQmlExpression
app = Aplicacion("simuladores-studio", "Simuladores Studio", version="prueba", organizacion="simuladores-pruebas", nombre_ajustes="Simuladores Studio pruebas")
piezas = aplicacion.construir(app)
errores = []
app.motor.warnings.connect(lambda avisos: errores.extend(a.toString() for a in avisos))
ok = app.cargar(aplicacion.QML_DIR / "Main.qml")
raiz = app.motor.rootObjects()[0]
raiz.setProperty("width", 1400); raiz.setProperty("height", 860)
m, i = piezas["modelos"], piezas["interfaz"]
def pasar(ms=150):
    QTimer.singleShot(ms, app.app.quit); app.app.exec()
m.verificar_al_abrir = False
m.irA("demo/d01"); m.correr(); i.pedir.emit("vista", {"indice": 3}); pasar(600)
ficha = raiz.findChild(QObject, "fichaModelo")
def js(codigo):
    e = QQmlExpression(app.motor.contextForObject(ficha), ficha, codigo); v = e.evaluate()[0]
    return v.toVariant() if hasattr(v, "toVariant") else v
d = {"ok": ok, "bloques": int(js("bloques.length")), "plegables": int(js("plegables.length"))}
d["abiertosAlAbrir"] = js("plegables.filter(b => estaAbierto(b)).map(b => b.titulo)")
d["todoAlAbrir"] = bool(js("todoAbierto"))
js("fijar('Parámetros', true)"); pasar(200)
d["trasAbrirUno"] = js("plegables.filter(b => estaAbierto(b)).map(b => b.titulo)")
js("fijarTodos(true)"); pasar(300)
d["todo"] = bool(js("todoAbierto"))
js("fijarTodos(false)"); pasar(200)
d["nada"] = js("plegables.filter(b => estaAbierto(b)).length")
d["errores"] = errores
print(json.dumps(d))
"""


@requiere_sistema
def test_la_ficha_se_despliega_en_la_ventana(tmp_path, muestra):
    r = correr_python(FICHA, entorno_gui(tmp_path, muestra))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["ok"], r.stderr[-3000:]
    graves = [e for e in d["errores"] if "TypeError" in e or "ReferenceError" in e or "Cannot assign" in e or "is not a type" in e or "polish() loop" in e]
    assert not graves, "\n".join(graves)
    assert d["plegables"] == d["bloques"] - 1 and d["plegables"] >= 5
    assert d["abiertosAlAbrir"] == ["Fundamento", "Ecuaciones"] and d["todoAlAbrir"] is False
    assert d["trasAbrirUno"] == ["Fundamento", "Ecuaciones", "Parámetros"]
    assert d["todo"] is True and d["nada"] == 0
