// GraficoModelo — el `GraficoXY` de gui-comun con dos cosas que traen los modelos y él no dibuja: los tramos de una
// curva con huecos (`datos.tramos`: el primero va en `lineas`, con su nombre en la leyenda) y la nube de datos
// (`datos.nube`), en puntos pequeños y debajo de las curvas. La capa va sobre su lienzo y con su escala, hecha con
// formas y no con otro `Canvas` (uno que aparece sin haberse pintado sale negro).
import QtQuick
import QtQuick.Shapes
import GuiComun

GraficoXY {
    id: raiz
    property var lienzoPropio: null

    function _lienzo(item) {
        for (const hijo of item.children) {
            if (hijo.mIzq !== undefined && hijo.altoUtil !== undefined) return hijo
            const dentro = _lienzo(hijo)
            if (dentro) return dentro
        }
        return null
    }
    Component.onCompleted: { lienzoPropio = _lienzo(raiz); repintar.restart() }
    // el lienzo de la base, si se muestra antes de haberse pintado, sale negro: se repinta al llegar datos y al mostrarse
    onDatosChanged: repintar.restart()
    onVisibleChanged: if (visible) repintar.restart()
    Timer {
        id: repintar
        property int veces: 0
        interval: 40
        onTriggered: {
            if (raiz.lienzoPropio) raiz.lienzoPropio.requestPaint()
            veces = veces < 3 ? veces + 1 : 0
            if (veces) start()
        }
    }

    component Capa: Item {
        id: capa
        required property var grafico
        required property bool esBase
        readonly property var l: raiz.lim()
        anchors.fill: parent
        Shape {          // cada dato, un trazo mínimo de punta redonda: toda la nube es una sola forma
            id: nube
            z: 1         // sobre los tramos: un residuo acaba en su dato
            readonly property var datos: capa.grafico && capa.grafico.nube ? capa.grafico.nube : []
            anchors.fill: parent
            visible: datos.length > 0
            opacity: capa.esBase ? 0.35 : 0.75
            ShapePath {
                strokeColor: raiz.color(nube.datos.length ? nube.datos[0].rol : "azul")
                strokeWidth: capa.esBase ? 3 : 5.5
                capStyle: ShapePath.RoundCap
                fillColor: "transparent"
                PathMultiline {
                    paths: nube.datos.map(d => {
                        const x = (d.x - capa.l.xMin) / (capa.l.xMax - capa.l.xMin) * capa.width
                        const y = (1 - (d.y - capa.l.yMin) / (capa.l.yMax - capa.l.yMin)) * capa.height
                        return [Qt.point(x, y), Qt.point(x + 0.01, y)]
                    })
                }
            }
        }
        Repeater {
            model: capa.grafico && capa.grafico.tramos ? capa.grafico.tramos : []
            delegate: Shape {
                id: tramo
                required property var modelData
                anchors.fill: parent
                opacity: capa.esBase ? 0.5 : tramo.modelData.tenue ? 0.4 : 1
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: raiz.color(tramo.modelData.rol)
                    strokeWidth: capa.esBase || tramo.modelData.tenue ? 1.5 : 2.5
                    strokeStyle: capa.esBase ? ShapePath.DashLine : ShapePath.SolidLine
                    dashPattern: [4, 2.7]
                    fillColor: "transparent"
                    PathPolyline {
                        path: tramo.modelData.x.map((x, i) => Qt.point(
                            (x - capa.l.xMin) / (capa.l.xMax - capa.l.xMin) * capa.width,
                            (1 - (tramo.modelData.y[i] - capa.l.yMin) / (capa.l.yMax - capa.l.yMin)) * capa.height))
                    }
                }
            }
        }
    }

    Item {
        parent: raiz.lienzoPropio
        visible: parent !== null
        z: -1
        clip: true
        x: parent ? parent.mIzq : 0
        y: parent ? parent.mSup : 0
        width: parent ? parent.anchoUtil : 0
        height: parent ? parent.altoUtil : 0
        Capa { grafico: raiz.base; esBase: true }
        Capa { grafico: raiz.datos; esBase: false }
    }
}
