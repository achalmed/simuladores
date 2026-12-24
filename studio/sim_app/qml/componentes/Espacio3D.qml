// Espacio3D — la vista en tres dimensiones de la calculadora: superficies, cuerpos, planos, curvas y puntos dentro de un cubo. Arrastrar gira, la rueda
// acerca (cambia el tamaño del cubo); con el teclado, las flechas giran y + y − acercan y alejan. Dibujo propio con Canvas y el algoritmo del pintor: las caras, de la más lejana a la más cercana, con una luz
// fija; dos superficies que se cruzan se ordenan cara a cara, no por píxel. No calcula: recibe la escena de studio.calculadora.
import QtQuick
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun
import GuiComun.Diseno

Item {
    id: raiz
    property var escena: ({})
    property real giro: -0.7
    property real alza: 0.42
    readonly property real m: escena.medio || 5
    signal medioPedido(real medio)
    clip: true
    Accessible.name: "Vista en tres dimensiones"
    Accessible.description: "Con el foco: las flechas giran la vista, más y menos acercan y alejan"
    // el teclado: lo mismo que el arrastre y la rueda
    activeFocusOnTab: true
    Keys.onPressed: e => {
        if (e.key === Qt.Key_Left) raiz.giro -= 0.1
        else if (e.key === Qt.Key_Right) raiz.giro += 0.1
        else if (e.key === Qt.Key_Up) raiz.alza = Math.max(-1.55, raiz.alza - 0.1)
        else if (e.key === Qt.Key_Down) raiz.alza = Math.min(1.55, raiz.alza + 0.1)
        else if (e.key === Qt.Key_Plus || e.key === Qt.Key_Equal) raiz.medioPedido(raiz.m * 0.85)
        else if (e.key === Qt.Key_Minus) raiz.medioPedido(raiz.m / 0.85)
        else return
        e.accepted = true
    }
    // el foco de teclado, a la vista (un marco del color de foco del tema)
    Rectangle {
        anchors.fill: parent
        z: 10
        visible: raiz.activeFocus
        color: "transparent"
        border.width: Diseno.trazoGrueso
        border.color: Kirigami.Theme.focusColor
    }
    onEscenaChanged: lienzo.requestPaint()
    onGiroChanged: lienzo.requestPaint()
    onAlzaChanged: lienzo.requestPaint()
    PaletaCategorica { id: paleta }
    Connections { target: Kirigami.Theme; function onTextColorChanged() { lienzo.requestPaint() } }

    Canvas {
        id: lienzo
        anchors.fill: parent
        renderStrategy: Canvas.Cooperative
        onWidthChanged: requestPaint()
        onHeightChanged: requestPaint()
        onVisibleChanged: if (visible) requestPaint()
        Component.onCompleted: requestPaint()
        onPaint: {
            const c = getContext("2d"), s = raiz.escena, m = raiz.m
            c.reset()
            if (width < 20 || height < 20) return
            const cg = Math.cos(raiz.giro), sg = Math.sin(raiz.giro), ca = Math.cos(raiz.alza), sa = Math.sin(raiz.alza)
            const e = Math.min(width, height) / (m * 3.5), cx = width / 2, cy = height / 2
            // [pantalla x, pantalla y, profundidad]: crece hacia quien mira
            const ver = p => { const x = p[0] * cg - p[1] * sg, y = p[0] * sg + p[1] * cg; return [cx + x * e, cy - (p[2] * ca + y * sa) * e, p[2] * sa - y * ca] }
            const texto = Kirigami.Theme.textColor, fuente = Kirigami.Theme.smallFont.pointSize * 1.33
            c.font = fuente + "px \"" + Kirigami.Theme.defaultFont.family + "\""
            const cosas = []
            for (const f of (s.caras || [])) {
                const v = f.v.map(ver)
                const a = [0, 1, 2].map(i => f.v[1][i] - f.v[0][i]), u = f.v[Math.min(2, f.v.length - 1)], b = [0, 1, 2].map(i => u[i] - f.v[0][i])
                const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], l = Math.hypot(n[0], n[1], n[2]) || 1
                cosas.push({ z: v.reduce((t, q) => t + q[2], 0) / v.length, v: v, rol: f.rol, borde: f.borde, luz: Math.abs(n[0] * 0.35 + n[1] * -0.45 + n[2] * 0.82) / l })
            }
            for (const q of (s.lineas || [])) {
                let previo = null
                for (const p of q.v) {
                    const r = p === null || p === undefined ? null : ver(p)
                    if (r && previo) cosas.push({ z: (r[2] + previo[2]) / 2 + m * 0.02, a: previo, b: r, rol: q.rol, fina: q.fina })
                    previo = r
                }
            }
            for (const p of (s.puntos || [])) { const r = ver(p.p); cosas.push({ z: r[2] + m * 0.04, punto: r, rol: p.rol, nombre: p.nombre }) }
            // los ejes, partidos, para que queden detrás o delante de lo que toca
            const ejes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            ejes.forEach((d, i) => { for (let k = -10; k < 10; k++) { const a = ver(d.map(q => q * k * m / 10)), b = ver(d.map(q => q * (k + 1) * m / 10)); cosas.push({ z: (a[2] + b[2]) / 2, a: a, b: b, eje: true }) }
                                     cosas.push({ z: 1e9, rotulo: "xyz"[i] + " = " + Number(m.toPrecision(3)), en: ver(d.map(q => q * m * 1.06)) }) })
            // la base del cubo, como referencia
            c.strokeStyle = texto; c.globalAlpha = 0.13; c.lineWidth = 1
            for (let k = -5; k <= 5; k++) for (const w of [0, 1]) {
                const a = ver(w ? [k * m / 5, -m, 0] : [-m, k * m / 5, 0]), b = ver(w ? [k * m / 5, m, 0] : [m, k * m / 5, 0])
                c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke()
            }
            cosas.sort((a, b) => a.z - b.z)
            const colores = {}
            const tono = (rol, luz) => { const q = colores[rol] || (colores[rol] = paleta.rol(rol)), k = Math.round(luz * 12) / 12; return Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, q, 0.35 + 0.65 * k) }
            for (const q of cosas) {
                if (q.v) {
                    c.globalAlpha = q.borde ? 0.55 : 0.88; c.fillStyle = tono(q.rol, q.luz); c.beginPath()
                    q.v.forEach((p, i) => i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])); c.closePath(); c.fill()
                    c.strokeStyle = q.borde ? paleta.rol(q.rol) : c.fillStyle; c.globalAlpha = q.borde ? 1 : 0.5; c.lineWidth = q.borde ? 1.4 : 0.6; c.stroke()
                } else if (q.a) {
                    c.globalAlpha = q.eje ? 0.8 : 1; c.strokeStyle = q.eje ? texto : paleta.rol(q.rol); c.lineWidth = q.eje ? 1.2 : q.fina ? 1 : 2.4
                    c.beginPath(); c.moveTo(q.a[0], q.a[1]); c.lineTo(q.b[0], q.b[1]); c.stroke()
                } else if (q.punto) {
                    c.globalAlpha = 1; c.fillStyle = paleta.rol(q.rol); c.beginPath(); c.arc(q.punto[0], q.punto[1], 4.5, 0, 2 * Math.PI); c.fill()
                    if (q.nombre) { c.fillStyle = texto; c.fillText(q.nombre, q.punto[0] + 7, q.punto[1] - 6) }
                } else { c.globalAlpha = 0.9; c.fillStyle = texto; c.fillText(q.rotulo, q.en[0], q.en[1]) }
            }
            c.globalAlpha = 1
        }
    }
    MouseArea {
        anchors.fill: parent
        property point antes
        cursorShape: pressed ? Qt.ClosedHandCursor : Qt.OpenHandCursor
        onPressed: q => { raiz.forceActiveFocus(); antes = Qt.point(q.x, q.y) }
        onPositionChanged: q => { raiz.giro += (q.x - antes.x) * 0.01; raiz.alza = Math.max(-1.55, Math.min(1.55, raiz.alza + (q.y - antes.y) * 0.01)); antes = Qt.point(q.x, q.y) }
        onWheel: w => raiz.medioPedido(raiz.m * Math.pow(0.85, w.angleDelta.y / 120))
    }
}
