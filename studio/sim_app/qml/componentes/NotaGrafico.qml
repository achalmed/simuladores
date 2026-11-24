// NotaGrafico — la nota del modelo bajo el gráfico, en las líneas que haga falta: en la leyenda de `GraficoXY` va en una
// sola línea y, si es larga, se salía del panel. Quien la usa pasa a `GraficoXY` los datos sin la anotación.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

QQC2.Label {
    property var datos: null
    Layout.fillWidth: true
    Layout.leftMargin: Kirigami.Units.largeSpacing
    Layout.rightMargin: Kirigami.Units.largeSpacing
    visible: text !== ""
    text: datos && datos.anotacion ? datos.anotacion : ""
    wrapMode: Text.WordWrap
    maximumLineCount: 3
    elide: Text.ElideRight
    font: Kirigami.Theme.smallFont
    color: Kirigami.Theme.disabledTextColor
}
