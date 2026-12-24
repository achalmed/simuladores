// PlanoXY — el plano de la calculadora: ejes por el origen, rejilla, curvas con cortes (null), campo de direcciones, rellenos, barras y
// puntos; se arrastra para mover la vista, la rueda acerca hacia el cursor (Mayús: solo el eje x; Ctrl: solo el y), un punto libre se
// arrastra y el cursor dice sus coordenadas. Con el teclado (Tab llega al plano): las flechas mueven la vista, + y − acercan y alejan
// (Mayús: solo el eje x; Ctrl: solo el y). No calcula: avisa con señales y recibe el dibujo hecho. Colores: PaletaCategorica.
import QtQuick
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun
import GuiComun.Diseno

Item {
    id: raiz
    property var dibujo: ({})
    property bool movible: true
    property string nombreAccesible: "Plano"
    readonly property var l: dibujo.limites || ({ xMin: -10, xMax: 10, yMin: -7, yMax: 7 })
    signal vistaPedida(real x0, real x1, real y0, real y1)
    signal puntoMovido(int linea, real x, real y)
    signal puntoSoltado()
    signal pulsado(real x, real y)
    Accessible.name: nombreAccesible
    Accessible.description: "Arrastrar mueve y la rueda acerca (Mayús: solo x; Ctrl: solo y); con el foco, las flechas mueven y más y menos acercan. Con un campo de direcciones, un clic traza la solución por ese punto"
    clip: true
    // el teclado: lo mismo que el arrastre y la rueda
    activeFocusOnTab: true
    function desplazar(fx, fy) {
        const dx = fx * (l.xMax - l.xMin), dy = fy * (l.yMax - l.yMin)
        vistaPedida(l.xMin + dx, l.xMax + dx, l.yMin + dy, l.yMax + dy)
    }
    function escalar(f, mods) {
        const fx = mods & Qt.ControlModifier ? 1 : f, fy = mods & Qt.ShiftModifier ? 1 : f, x = (l.xMin + l.xMax) / 2, y = (l.yMin + l.yMax) / 2
        vistaPedida(x + (l.xMin - x) * fx, x + (l.xMax - x) * fx, y + (l.yMin - y) * fy, y + (l.yMax - y) * fy)
    }
    Keys.onPressed: e => {
        if (!raiz.movible) return
        if (e.key === Qt.Key_Left) desplazar(-0.1, 0)
        else if (e.key === Qt.Key_Right) desplazar(0.1, 0)
        else if (e.key === Qt.Key_Up) desplazar(0, 0.1)
        else if (e.key === Qt.Key_Down) desplazar(0, -0.1)
        else if (e.key === Qt.Key_Plus || e.key === Qt.Key_Equal) escalar(0.85, e.modifiers)
        else if (e.key === Qt.Key_Minus) escalar(1 / 0.85, e.modifiers)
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

    function px(x) { return (x - l.xMin) / (l.xMax - l.xMin) * width }
    function py(y) { return (l.yMax - y) / (l.yMax - l.yMin) * height }
    function vx(p) { return l.xMin + p / width * (l.xMax - l.xMin) }
    function vy(p) { return l.yMax - p / height * (l.yMax - l.yMin) }
    // la misma escala en los dos ejes: un círculo se ve redondo (se conserva lo ancho)
    function igualar() {
        if (width < 20 || height < 20) return
        const alto = (l.xMax - l.xMin) * height / width, m = (l.yMin + l.yMax) / 2
        if (Math.abs(alto - (l.yMax - l.yMin)) > alto * 1e-3) vistaPedida(l.xMin, l.xMax, m - alto / 2, m + alto / 2)
    }
    function marcas(a, b, n) {
        const crudo = (b - a) / Math.max(2, n), pot = Math.pow(10, Math.floor(Math.log10(crudo)))
        const paso = [1, 2, 5, 10].map(f => f * pot).find(p => p >= crudo) || crudo
        const s = []
        for (let v = Math.ceil(a / paso) * paso; v <= b; v += paso) s.push(Math.abs(v) < paso * 1e-6 ? 0 : v)
        return s
    }
    function cifra(v) { return Number(v.toPrecision(6)).toLocaleString(Qt.locale(), "g", 5) }
    onDibujoChanged: lienzo.requestPaint()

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
            const c = getContext("2d"), d = raiz.dibujo, l = raiz.l
            c.reset()
            if (width < 20 || height < 20) return
            const fuente = Kirigami.Theme.smallFont.pointSize * 1.33, texto = Kirigami.Theme.textColor
            c.font = fuente + "px \"" + Kirigami.Theme.defaultFont.family + "\""
            const xs = raiz.marcas(l.xMin, l.xMax, width / (Kirigami.Units.gridUnit * 4.5)), ys = raiz.marcas(l.yMin, l.yMax, height / (Kirigami.Units.gridUnit * 3))
            c.lineWidth = 1; c.strokeStyle = texto; c.globalAlpha = 0.12
            for (const v of xs) { c.beginPath(); c.moveTo(raiz.px(v), 0); c.lineTo(raiz.px(v), height); c.stroke() }
            for (const v of ys) { c.beginPath(); c.moveTo(0, raiz.py(v)); c.lineTo(width, raiz.py(v)); c.stroke() }
            // los ejes, por el origen o pegados al borde si el origen no se ve
            const ex = Math.min(Math.max(raiz.px(0), 0.5), width - 0.5), ey = Math.min(Math.max(raiz.py(0), 0.5), height - 0.5)
            c.globalAlpha = 0.75
            c.beginPath(); c.moveTo(ex, 0); c.lineTo(ex, height); c.moveTo(0, ey); c.lineTo(width, ey); c.stroke()
            // un mapa (una región o una densidad), en celdas de la propia rejilla
            for (const q of (d.mapas || [])) {
                const an = (raiz.px(q.x1) - raiz.px(q.x0)) / q.n, al = (raiz.py(q.y0) - raiz.py(q.y1)) / q.n, w0 = raiz.px(q.x0), h0 = raiz.py(q.y0)
                c.fillStyle = paleta.rol(q.rol)
                for (let i = 0; i < q.n; i++) {                       // cada fila, por tramos de igual valor y en píxeles enteros: sin costuras
                    const arriba = Math.round(h0 - (i + 1) * al), abajo = Math.round(h0 - i * al)
                    for (let j = 0, k; j < q.n; j = k) {
                        const v = q.v[i * q.n + j]
                        for (k = j + 1; k < q.n && q.v[i * q.n + k] === v;) k++
                        if (v > 0.02) { const x = Math.round(w0 + j * an); c.globalAlpha = q.region ? 0.22 : v * 0.75; c.fillRect(x, arriba, Math.round(w0 + k * an) - x, abajo - arriba) }
                    }
                }
            }
            for (const q of (d.trazas || [])) {          // el rastro, tenue y debajo
                c.globalAlpha = 0.3; c.strokeStyle = c.fillStyle = paleta.rol(q.rol); c.lineWidth = 1.2; c.beginPath()
                if (q.x.length === 1) { c.arc(raiz.px(q.x[0]), raiz.py(q.y[0]), 2.5, 0, 2 * Math.PI); c.fill(); continue }
                let si = false
                q.x.forEach((x, i) => { if (x === null || q.y[i] === null) { si = false; return } if (si) c.lineTo(raiz.px(x), raiz.py(q.y[i])); else c.moveTo(raiz.px(x), raiz.py(q.y[i])); si = true })
                c.stroke()
            }
            for (const r of (d.rellenos || [])) {
                c.globalAlpha = 0.22; c.fillStyle = paleta.rol(r.rol); c.beginPath()
                r.x.forEach((x, i) => i ? c.lineTo(raiz.px(x), raiz.py(r.y[i])) : c.moveTo(raiz.px(x), raiz.py(r.y[i])))
                c.closePath(); c.fill()
            }
            for (const b of (d.barras || [])) {
                const an = Math.max(2, Math.min(raiz.px(1) - raiz.px(0), Kirigami.Units.gridUnit * 3) * 0.7)
                c.globalAlpha = b.dentro ? 0.8 : 0.25; c.fillStyle = paleta.rol("azul")
                c.fillRect(raiz.px(b.x) - an / 2, raiz.py(b.y), an, raiz.py(0) - raiz.py(b.y))
            }
            for (const q of (d.campo || [])) {
                c.globalAlpha = 0.6; c.strokeStyle = paleta.rol(q.rol); c.lineWidth = 1.3; c.beginPath()
                for (const s of q.tramos) { c.moveTo(raiz.px(s[0]), raiz.py(s[1])); c.lineTo(raiz.px(s[2]), raiz.py(s[3])) }
                c.stroke()
            }
            const tope = height * 20                                  // lejos de la vista el trazo se corta: el lienzo pierde precisión
            for (const q of (d.lineas || [])) {
                c.globalAlpha = q.punteada ? 0.8 : 1; c.strokeStyle = paleta.rol(q.rol); c.lineWidth = q.punteada ? 1.5 : 2.4
                c.setLineDash(q.punteada ? [6, 4] : []); c.beginPath()
                let dentro = false, ultimo = null
                for (let i = 0; i < q.x.length; i++) {
                    if (q.x[i] === null || q.y[i] === null || q.x[i] === undefined || q.y[i] === undefined) { dentro = false; continue }
                    const x = raiz.px(q.x[i]), y = Math.max(-tope, Math.min(tope, raiz.py(q.y[i])))
                    if (dentro) c.lineTo(x, y); else c.moveTo(x, y)
                    dentro = true
                    if (y > 0 && y < height && x > 0 && x < width) ultimo = [x, y]
                }
                c.stroke(); c.setLineDash([])
                if (ultimo && q.nivel !== undefined) { c.fillStyle = paleta.rol(q.rol); c.textAlign = "right"; c.textBaseline = "bottom"; c.fillText(raiz.cifra(q.nivel), ultimo[0] - 4, ultimo[1] - 2) }
            }
            for (const q of (d.flechas || [])) {
                const x0 = raiz.px(q.p[0]), y0 = raiz.py(q.p[1]), x1 = raiz.px(q.q[0]), y1 = raiz.py(q.q[1]), w = Math.atan2(y1 - y0, x1 - x0)
                c.globalAlpha = 1; c.strokeStyle = c.fillStyle = paleta.rol(q.rol); c.lineWidth = 2.4
                c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke()
                c.beginPath(); c.moveTo(x1, y1); c.lineTo(x1 - 12 * Math.cos(w - 0.4), y1 - 12 * Math.sin(w - 0.4)); c.lineTo(x1 - 12 * Math.cos(w + 0.4), y1 - 12 * Math.sin(w + 0.4)); c.closePath(); c.fill()
            }
            for (const p of (d.puntos || [])) {
                const x = raiz.px(p.x), y = raiz.py(p.y)
                c.globalAlpha = 1; c.fillStyle = paleta.rol(p.rol); c.beginPath(); c.arc(x, y, p.libre ? 6 : 4.5, 0, 2 * Math.PI); c.fill()
                c.strokeStyle = Kirigami.Theme.backgroundColor; c.lineWidth = 1.5; c.stroke()
                if (p.nombre) { c.fillStyle = texto; c.textAlign = "left"; c.textBaseline = "bottom"; c.fillText(p.nombre, x + 8, y - 5) }
            }
            // las cifras de los ejes, encima y con su propio fondo para que una curva no las tape
            c.globalAlpha = 1; c.textBaseline = "top"; c.textAlign = "center"
            const rotulo = (t, x, y, al) => { const w = c.measureText(t).width; c.fillStyle = Kirigami.Theme.backgroundColor; c.globalAlpha = 0.7
                                              c.fillRect(al === "center" ? x - w / 2 - 1 : al === "right" ? x - w - 1 : x - 1, y, w + 2, fuente * 1.15); c.globalAlpha = 1
                                              c.fillStyle = texto; c.textAlign = al; c.fillText(t, x, y) }
            for (const v of xs) if (v !== 0) rotulo(raiz.cifra(v), raiz.px(v), Math.min(ey + 4, height - fuente * 1.3), "center")
            const izq = ex > Kirigami.Units.gridUnit * 2.5
            for (const v of ys) if (v !== 0) rotulo(raiz.cifra(v), izq ? ex - 5 : ex + 5, raiz.py(v) - fuente / 2, izq ? "right" : "left")
        }
    }
    // las imágenes van debajo de las curvas y los textos, encima
    Repeater {
        model: raiz.dibujo.imagenes || []
        Image {
            required property var modelData
            z: -1
            source: modelData.ruta
            width: modelData.ancho / (raiz.l.xMax - raiz.l.xMin) * raiz.width
            height: implicitWidth > 0 ? width * implicitHeight / implicitWidth : 0
            x: raiz.px(modelData.x)
            y: raiz.py(modelData.y) - height
            smooth: true
            Accessible.name: "Imagen de la hoja"
        }
    }
    Repeater {
        model: raiz.dibujo.textos || []
        FormulaDibujada {
            required property var modelData
            required property int index
            readonly property bool suelto: modelData.x === null || modelData.x === undefined
            tope: raiz.width * 0.7
            imagen: modelData.imagen
            texto: modelData.texto
            width: implicitWidth
            height: implicitHeight
            x: suelto ? Kirigami.Units.largeSpacing : raiz.px(modelData.x)
            y: suelto ? Kirigami.Units.largeSpacing + index * Kirigami.Units.gridUnit * 1.6 : raiz.py(modelData.y) - height
        }
    }
    MouseArea {
        id: raton
        anchors.fill: parent
        hoverEnabled: true
        property var origen: null
        property int punto: -1
        property bool movio: false
        cursorShape: !raiz.movible ? Qt.CrossCursor : pressed ? Qt.ClosedHandCursor : (cerca(mouseX, mouseY) >= 0 ? Qt.PointingHandCursor : Qt.CrossCursor)
        function cerca(x, y) {
            for (const p of (raiz.dibujo.puntos || [])) if (p.libre && Math.hypot(raiz.px(p.x) - x, raiz.py(p.y) - y) < 12) return p.linea
            return -1
        }
        onPressed: m => { raiz.forceActiveFocus(); punto = cerca(m.x, m.y); movio = false; origen = { x: m.x, y: m.y, l: Object.assign({}, raiz.l) } }
        onPositionChanged: m => {
            if (!pressed || !raiz.movible) return
            if (Math.hypot(m.x - origen.x, m.y - origen.y) > 3) movio = true
            if (!movio) return
            if (punto >= 0) { raiz.puntoMovido(punto, raiz.vx(m.x), raiz.vy(m.y)); return }
            const dx = (origen.x - m.x) / width * (origen.l.xMax - origen.l.xMin), dy = (m.y - origen.y) / height * (origen.l.yMax - origen.l.yMin)
            raiz.vistaPedida(origen.l.xMin + dx, origen.l.xMax + dx, origen.l.yMin + dy, origen.l.yMax + dy)
        }
        onReleased: m => { if (punto >= 0 && movio) raiz.puntoSoltado(); else if (!movio) raiz.pulsado(raiz.vx(m.x), raiz.vy(m.y)); punto = -1 }
        onWheel: w => {
            if (!raiz.movible) { w.accepted = false; return }
            const f = Math.pow(0.85, w.angleDelta.y / 120 || w.angleDelta.x / 120), l = raiz.l, x = raiz.vx(w.x), y = raiz.vy(w.y)
            const fx = w.modifiers & Qt.ControlModifier ? 1 : f, fy = w.modifiers & Qt.ShiftModifier ? 1 : f
            raiz.vistaPedida(x + (l.xMin - x) * fx, x + (l.xMax - x) * fx, y + (l.yMin - y) * fy, y + (l.yMax - y) * fy)
        }
    }
    QQC2.Label {
        anchors { right: parent.right; bottom: parent.bottom; margins: Kirigami.Units.smallSpacing }
        visible: raton.containsMouse
        text: "(" + raiz.cifra(raiz.vx(raton.mouseX)) + " ; " + raiz.cifra(raiz.vy(raton.mouseY)) + ")"
        font: Kirigami.Theme.smallFont
        padding: Kirigami.Units.smallSpacing
        background: Rectangle { color: Kirigami.Theme.backgroundColor; opacity: 0.85 }
    }
}
