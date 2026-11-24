// FormulaDibujada — una ecuación de mathtext (PNG al doble de tamaño, para que salga nítida), reducida si no cabe en
// `tope`; si no se pudo dibujar, su LaTeX como texto.
import QtQuick
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

Item {
    id: raiz
    property string imagen: ""
    property string texto: ""
    property real tope: Infinity
    readonly property real escala: Math.min(1, tope / Math.max(1, dibujo.implicitWidth / 2))
    implicitWidth: imagen !== "" ? dibujo.implicitWidth / 2 * escala : Math.min(tope, alterno.implicitWidth)
    implicitHeight: imagen !== "" ? dibujo.implicitHeight / 2 * escala : alterno.implicitHeight
    Image {
        id: dibujo
        anchors.fill: parent
        visible: raiz.imagen !== ""
        source: raiz.imagen
        smooth: true
        mipmap: true
        fillMode: Image.PreserveAspectFit
        Accessible.name: raiz.texto
    }
    QQC2.Label {
        id: alterno
        anchors.fill: parent
        visible: raiz.imagen === ""
        text: raiz.texto
        wrapMode: Text.WordWrap
        font: Kirigami.Theme.fixedWidthFont
    }
}
