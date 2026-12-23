// HojaCeldas — la hoja de celdas de la calculadora: A1, B2… son nombres como los demás, así que se usan en cualquier línea (Media(A1:A9)). Una
// celda admite un número, una fórmula o un texto; al entrar en ella se ve la fórmula y al salir, el valor.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

QQC2.ScrollView {
    id: raiz
    property int filas: 20
    property int columnas: 6
    property var datos: []
    readonly property real ancho: Kirigami.Units.gridUnit * 4.6
    function releer() { if (visible) datos = studio.calculadora.celdas(filas, columnas) }
    onVisibleChanged: releer()
    Component.onCompleted: releer()
    Connections { target: studio.calculadora; function onCambiada() { raiz.releer() } }
    contentWidth: rejilla.implicitWidth
    GridLayout {
        id: rejilla
        columns: raiz.columnas + 1
        rowSpacing: 0
        columnSpacing: 0
        Item { implicitWidth: Kirigami.Units.gridUnit * 1.6; implicitHeight: 1 }
        Repeater { model: raiz.columnas; QQC2.Label { required property int index; Layout.preferredWidth: raiz.ancho; text: String.fromCharCode(65 + index); horizontalAlignment: Text.AlignHCenter; color: Kirigami.Theme.disabledTextColor } }
        Repeater {
            model: raiz.filas * (raiz.columnas + 1)
            Loader {
                required property int index
                readonly property int fila: Math.floor(index / (raiz.columnas + 1))
                readonly property int columna: index % (raiz.columnas + 1) - 1
                Layout.preferredWidth: columna < 0 ? Kirigami.Units.gridUnit * 1.6 : raiz.ancho
                sourceComponent: columna < 0 ? cabeza : celda
                Component { id: cabeza; QQC2.Label { text: fila + 1; horizontalAlignment: Text.AlignRight; rightPadding: Kirigami.Units.smallSpacing; color: Kirigami.Theme.disabledTextColor } }
                Component {
                    id: celda
                    QQC2.TextField {
                        readonly property var d: raiz.datos[fila * raiz.columnas + columna] || ({ nombre: "", valor: "", formula: "" })
                        text: activeFocus ? d.formula : d.valor
                        font.features: { "tnum": 1 }
                        horizontalAlignment: activeFocus ? Text.AlignLeft : Text.AlignRight
                        onEditingFinished: if (text !== d.formula && text !== d.valor) studio.calculadora.fijarCelda(d.nombre, text)
                        Accessible.name: "Celda " + d.nombre
                    }
                }
            }
        }
    }
}
