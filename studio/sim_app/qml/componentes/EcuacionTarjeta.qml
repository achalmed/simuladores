// EcuacionTarjeta — una ecuación presentada: su nombre y su lugar, la fórmula centrada, qué dice y de qué obra sale.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

Tarjeta {
    id: raiz
    property var ecuacion: ({ n: 0, total: 0, nombre: "", imagen: "", texto: "", significado: "", origen: "" })          // {n, total, nombre, imagen, texto, significado, origen}
    acento: true
    RowLayout {
        Layout.fillWidth: true
        Kirigami.Heading { Layout.fillWidth: true; level: 3; type: Kirigami.Heading.Primary; text: raiz.ecuacion.nombre; wrapMode: Text.WordWrap }
        QQC2.Label { text: "(" + raiz.ecuacion.n + " de " + raiz.ecuacion.total + ")"; color: Kirigami.Theme.disabledTextColor }
    }
    FormulaDibujada {
        Layout.alignment: Qt.AlignHCenter
        Layout.topMargin: Kirigami.Units.largeSpacing
        Layout.bottomMargin: Kirigami.Units.largeSpacing
        imagen: raiz.ecuacion.imagen
        texto: raiz.ecuacion.texto
        tope: raiz.width - raiz.aire * 2
    }
    QQC2.Label {
        Layout.fillWidth: true
        visible: text !== ""
        text: raiz.ecuacion.significado
        wrapMode: Text.WordWrap
        lineHeight: 1.15
    }
    RowLayout {
        Layout.fillWidth: true
        visible: raiz.ecuacion.origen !== ""
        spacing: Kirigami.Units.smallSpacing
        Kirigami.Icon { source: "view-catalog"; implicitWidth: Kirigami.Units.iconSizes.small; implicitHeight: implicitWidth; Layout.alignment: Qt.AlignTop; color: Kirigami.Theme.disabledTextColor; isMask: true }
        QQC2.Label { Layout.fillWidth: true; text: raiz.ecuacion.origen; wrapMode: Text.WordWrap; font: Kirigami.Theme.smallFont; color: Kirigami.Theme.disabledTextColor }
    }
}
