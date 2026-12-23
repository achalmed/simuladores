"""tests/studio/test_calculadora_gestos.py — la calculadora y el gráfico del modelo con gestos de ratón de verdad (eventos de Qt a la ventana), en la ventana entera: rueda, arrastre, punto móvil y clic."""
import json

from conftest import correr_python, entorno_gui, requiere_sistema

GUION = """
import json, sys; sys.path.insert(0, sys.argv[1])
from sim_app import aplicacion
from gui_comun.nucleo import Aplicacion
from gui_comun.qt import QObject, Qt
import time
from PySide6.QtCore import QEvent, QPoint, QPointF
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
errores = []
app = Aplicacion(aplicacion.APP_ID, aplicacion.NOMBRE, version="0", organizacion="prueba", nombre_ajustes="prueba")
piezas = aplicacion.construir(app)
app.motor.warnings.connect(lambda ws: errores.extend(w.toString() for w in ws))
app.cargar(aplicacion.QML_DIR / "Main.qml")
v = app.motor.rootObjects()[0]
v.setProperty("width", 1400); v.setProperty("height", 880)
c, m = piezas["calculadora"], piezas["modelos"]
def esperar(ms=150):
    fin = time.monotonic() + ms / 1000
    while time.monotonic() < fin: app.app.processEvents(); time.sleep(0.005)
IZQ, NADA, SIN = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier
def raton(tipo, p, boton, botones): app.app.sendEvent(v, QMouseEvent(tipo, QPointF(p), QPointF(v.mapToGlobal(p)), boton, botones, SIN))
def tecla(k, texto=""):
    for tipo in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease): app.app.sendEvent(v, QKeyEvent(tipo, k, SIN, texto))
def punto(item, fx, fy):
    p = item.mapToScene(QPointF(item.width() * fx, item.height() * fy)); return QPoint(int(p.x()), int(p.y()))
def rueda(p, pasos):
    e = QWheelEvent(QPointF(p), QPointF(v.mapToGlobal(p)), QPoint(), QPoint(0, 120 * pasos), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    app.app.sendEvent(v, e); esperar()
def arrastrar(a, b):
    raton(QEvent.Type.MouseButtonPress, a, IZQ, IZQ)
    for k in range(1, 11): raton(QEvent.Type.MouseMove, a + (b - a) * k / 10, NADA, IZQ); esperar(20)
    raton(QEvent.Type.MouseButtonRelease, b, IZQ, NADA); esperar()
r = {}
piezas["interfaz"].pedir.emit("calculadora", {"pestana": "medir"}); esperar(400)
e = v.findChild(QObject, "entradaCalculadora")
v.requestActivate(); esperar(); e.forceActiveFocus()
for k in "x^2": tecla(0, k)
tecla(Qt.Key.Key_Return, chr(13)); esperar()
r["escrito"] = [q["texto"] for q in c.lineas]; r["vacia"] = e.property("text")
plano = v.findChild(QObject, "planoCalculadora")
ancho = lambda: c.dibujo["limites"]["xMax"] - c.dibujo["limites"]["xMin"]
a0 = ancho(); rueda(punto(plano, .5, .5), 1); r["zoom"] = ancho() / a0
x0 = c.dibujo["limites"]["xMin"]; arrastrar(punto(plano, .5, .8), punto(plano, .7, .8)); r["corrido"] = (c.dibujo["limites"]["xMin"] - x0) / ancho()
c.vistaInicial(); c.agregar("A = (0, 0)"); esperar()
arrastrar(punto(plano, .5, .5), punto(plano, .6, .5)); r["punto"] = c.lineas[1]["texto"]
c.limpiar(); c.agregar("y' = -y"); esperar(); arrastrar(punto(plano, .6, .4), punto(plano, .6, .4)); esperar()
r["solucion"] = any(q["nombre"] == "solución" for q in c.dibujo["lineas"])
m.irA("demo/d01"); piezas["interfaz"].pedir.emit("vista", {"indice": 0}); esperar(500)
g = v.findChild(QObject, "graficoSimulacion")
plenos = g.property("limites").toVariant() if hasattr(g.property("limites"), "toVariant") else g.property("limites")
rueda(punto(g, .5, .4), 3)
def lim():
    l = g.property("limites"); return l.toVariant() if hasattr(l, "toVariant") else l
r["modelo_zoom"] = lim()["xMax"] - lim()["xMin"]
antes = lim()["xMin"]; arrastrar(punto(g, .5, .4), punto(g, .6, .4)); r["modelo_corrido"] = lim()["xMin"] - antes
rueda(punto(g, .5, .4), -8); l = lim(); r["modelo_entero"] = l is None or l == plenos
piezas["medidas"].medir("cruces", 0, 1, "", ""); piezas["medidas"].fijarRastro(True)
piezas["medidas"].animar("a"); fin = time.monotonic() + 20          # hasta que deje rastro: con la máquina cargada, un plazo fijo no alcanza
while len(piezas["medidas"].capa["tramos"]) < 2 and time.monotonic() < fin: esperar(100)
piezas["medidas"].animar("a")
r["animo"] = m.valores["a"]; r["cruce"] = piezas["medidas"].resultados[0]; r["rastro"] = len(piezas["medidas"].capa["tramos"])
r["errores"] = [x for x in errores if "gui_comun" not in x]
print("RES" + json.dumps(r)); app.cerrar()
"""


@requiere_sistema
def test_gestos_en_la_calculadora_y_en_el_modelo(tmp_path, muestra):
    p = correr_python(GUION, entorno_gui(tmp_path, muestra))
    assert p.returncode == 0, p.stderr[-3000:]
    r = json.loads(next(q for q in p.stdout.splitlines() if q.startswith("RES"))[3:])
    assert not [e for e in r["errores"] if "Error" in e], r["errores"]
    assert r["escrito"] == ["x^2"] and r["vacia"] == ""
    assert abs(r["zoom"] - 0.85) < 1e-6 and abs(r["corrido"] + 0.2) < 0.02          # la rueda acerca; arrastrar a la derecha mueve la vista a la izquierda
    x, y = eval(r["punto"].split("=")[1])
    assert abs(x - 2) < 0.1 and abs(y) < 0.1                                         # el punto fue adonde lo soltaron
    assert r["solucion"]
    assert abs(r["modelo_zoom"] - 50 * 0.85**3) < 0.5 and r["modelo_corrido"] < -1 and r["modelo_entero"]
    assert r["animo"] != 100 and not r["cruce"]["error"] and r["rastro"] >= 2
