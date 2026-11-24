// Tarjeta — un bloque con fondo propio y borde tenue, para que el contenido no quede suelto sobre la ventana (que puede
// ser translúcida). `rotulo`, el título pequeño; `acento`, una raya a la izquierda. Colores del tema.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

Rectangle {
    id: raiz
    property string rotulo: ""
    property bool acento: false
    property real aire: Kirigami.Units.largeSpacing * 2
    default property alias contenido: columna.data
    Kirigami.Theme.colorSet: Kirigami.Theme.View
    Kirigami.Theme.inherit: false
    color: Kirigami.Theme.alternateBackgroundColor
    border.width: 1
    border.color: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.15)
    Layout.fillWidth: true
    implicitWidth: columna.implicitWidth + aire * 2
    implicitHeight: columna.implicitHeight + aire * 2
    Rectangle {
        visible: raiz.acento
        width: 3
        height: parent.height
        color: Kirigami.Theme.highlightColor
    }
    ColumnLayout {
        id: columna
        anchors.fill: parent
        anchors.margins: raiz.aire
        spacing: Kirigami.Units.largeSpacing
        QQC2.Label {
            Layout.fillWidth: true
            visible: raiz.rotulo !== ""
            text: raiz.rotulo
            font.weight: Font.DemiBold
            color: Kirigami.Theme.disabledTextColor
            wrapMode: Text.WordWrap
        }
    }
}
