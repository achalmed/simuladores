#!/usr/bin/python3
"""studio/capturar.py — una captura de Simuladores Studio para la documentación sobre el LABORATORIO DE MUESTRA
(`muestra.py`: el motor real con una disciplina de juguete, nunca los modelos del repo) creado en una carpeta temporal
fuera de la carpeta de inicio, con HOME, configuración, caché y datos temporales (ninguna ruta de la máquina en
pantalla), el esquema de color que se pida, el modelo, el escenario, los valores de los parámetros, la vista del
espacio de simulación y, si se pide, la paleta.

    /usr/bin/python3 studio/capturar.py docs/figuras/simuladores-studio-oscuro.png --esquema ~/Documents/lliphi/generado/esquema/LliphiOscuro.colors --modelo demo/d01 --escenario 1
    /usr/bin/python3 studio/capturar.py docs/figuras/simuladores-studio-claro.png --esquema ~/Documents/lliphi/generado/esquema/LliphiClaro.colors --modelo demo/d02 --vista 0
    /usr/bin/python3 studio/capturar.py salida.png --modelo demo/d03 --valor s=0.35 --vista 1
    /usr/bin/python3 studio/capturar.py salida.png --paleta "mercado"
    /usr/bin/python3 studio/capturar.py claro.png --esquema …/LliphiClaro.colors --vivo …/LliphiOscuro.colors   # + claro-vivo.png

`--vivo` prueba el cambio de esquema con la ventana abierta, AISLADO: corre dentro de `dbus-run-session` (un bus de
sesión propio), captura, reescribe el kdeglobals TEMPORAL con el otro esquema, emite `notifyChange` solo en ese bus y
vuelve a capturar sin reiniciar (`<salida>-vivo.png`). Nunca toca el escritorio de quien lo corre; si el bus resultara
ser el de la sesión, no emite nada y sale con error.

Antes de capturar corre de verdad, sobre la muestra, el escenario del modelo elegido y sus verificaciones (el motor
en proceso). El gráfico es un Canvas: la plataforma offscreen lo dibuja con su renderizador (`QT_QUICK_BACKEND=rhi`).
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))


CRONO = time.monotonic()


def _marca(nombre: str) -> None:
    """Con `--crono`: cuánto lleva la captura al llegar a cada fase (a la salida de error, para medir sin tocar nada)."""
    if os.environ.get("SIMULADORES_STUDIO_CRONO"):
        print(f"CRONO {time.monotonic() - float(os.environ['SIMULADORES_STUDIO_CRONO']):6.1f} s · {nombre}", file=sys.stderr, flush=True)


def caches_estables() -> dict:
    """Las dos cachés que una captura rehacía entera cada vez porque su carpeta de inicio es temporal, y que no son
    datos de nadie: el índice de tipografías de matplotlib (con miles de tipografías instaladas, unos 15 s de CPU) y el
    QML ya compilado de Qt. Van a la caché real del usuario (`~/.cache/simuladores-studio/captura/`); las preferencias,
    los datos y el resto de la caché siguen siendo temporales. `SIMULADORES_STUDIO_CACHE_CAPTURA` la cambia (pruebas)."""
    base = Path(os.environ.get("SIMULADORES_STUDIO_CACHE_CAPTURA") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "simuladores-studio" / "captura")
    for sub in ("matplotlib", "qml"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return {"MPLCONFIGDIR": str(base / "matplotlib"), "QML_DISK_CACHE_PATH": str(base / "qml")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Captura de Simuladores Studio sobre el laboratorio de muestra")
    parser.add_argument("salida")
    parser.add_argument("--esquema", help="archivo .colors de KDE (relanza con XDG_CONFIG_HOME temporal)")
    parser.add_argument("--modelo", default="demo/d01", help="la referencia del modelo (disciplina/id; vacío: ninguno)")
    parser.add_argument("--escenario", type=int, default=1, help="el índice del escenario (0 la base)")
    parser.add_argument("--operacion", default="", help="la operación elegida al capturar (id del catálogo)")
    parser.add_argument("--vista", type=int, default=0, help="la vista (0 Simulación · 1 Comparación · 2 Sensibilidad · 3 Ficha · 4 Verificaciones · 5 Laboratorio · 6 Recorrido · 7 Calculadora)")
    parser.add_argument("--paso", type=int, default=0, help="con la vista 6: el paso del recorrido (desde 0)")
    parser.add_argument("--predecir", default="", help="con la vista 6: las predicciones del experimento, en orden (p. ej. ↑↓=); además lo corre")
    parser.add_argument("--valor", action="append", default=[], help="nombre=valor de un parámetro, tras el escenario (se repite)")
    parser.add_argument("--hoja", action="append", default=[], help="con la vista 7: una línea de la calculadora (se repite)")
    parser.add_argument("--ejemplo", default="", help="con la vista 7: el nombre (o su comienzo) de una hoja de ejemplo")
    parser.add_argument("--ggb", default="", help="con la vista 7: un archivo de GeoGebra que se importa")
    parser.add_argument("--medir", action="append", default=[], help="que:curva[:otra[:a[:b]]] sobre la hoja (vista 7) o sobre el gráfico del modelo")
    parser.add_argument("--panel", default="medir", help="con la vista 7: medir · simbolico · tabla · celdas · probabilidad · ordenes")
    parser.add_argument("--rastro", action="store_true", help="con --valor: deja el rastro de las corridas anteriores")
    parser.add_argument("--sensibilidad", default="", help="parametro[:magnitud] que barre la vista Sensibilidad")
    parser.add_argument("--sin-correr", action="store_true", help="no corre ni verifica antes de capturar")
    parser.add_argument("--paleta", default=None, help="abre la paleta de órdenes con este texto")
    parser.add_argument("--vivo", default=None, help="otro .colors: tras capturar, el cambio en vivo a ese esquema (aislado) y una segunda captura")
    parser.add_argument("--espera", type=int, default=1500, help="milisegundos entre que la vista queda puesta y la captura (más, si un lienzo sale sin pintar)")
    parser.add_argument("--crono", action="store_true", help="dice cuánto tarda cada fase (a la salida de error)")
    parser.add_argument("--ancho", type=int, default=1400)
    parser.add_argument("--alto", type=int, default=860)
    args = parser.parse_args()

    if "SIMULADORES_STUDIO_CAPTURA" not in os.environ:      # primera pasada: la muestra, el entorno temporal (y esquema), y relanzar
        from sim_app import aplicacion
        aplicacion.relanzar_con_venv(sys.argv[1:], guion=Path(__file__))   # con el .venv hay fórmulas y figura académica
        from gui_comun.galeria import vivo
        from gui_comun.galeria.captura import entorno_de_captura
        import muestra
        carpeta = Path(tempfile.mkdtemp(prefix="simuladores-studio-captura-", dir="/tmp"))   # fuera de la carpeta de inicio
        m = muestra.crear(carpeta / "muestra")
        # el entorno común de la familia (gui-comun 4.6): preferencias, caché y datos temporales; iconos, esquemas y
        # tipografías del usuario solo a la vista; el esquema pedido con Kvantum a juego; sin pantalla y con `rhi`
        env = entorno_de_captura(carpeta / "entorno", args.esquema, graficos=True)
        env.update({k: v for k, v in m.entorno.items() if not k.startswith("XDG_")})      # la raíz de muestra y la casa temporal
        env.update(caches_estables())
        env.update({"SIMULADORES_STUDIO_CAPTURA": str(carpeta), "GUI_COMUN_TRANSLUCIDA": "0"})
        # con «kde» el offscreen se caía desde Qt 6.10 al pintar un gráfico (2026-11-23): por omisión, «generic». Pero solo
        # el tema de plataforma de KDE oye `notifyChange`: con «generic» el cambio en vivo no llegaba y las dos capturas
        # de `--vivo` salían iguales (2026-12-24)
        env["QT_QPA_PLATFORMTHEME"] = os.environ.get("QT_QPA_PLATFORMTHEME") or ("kde" if args.vivo else "generic")
        if args.crono:
            env["SIMULADORES_STUDIO_CRONO"] = str(CRONO)
        orden = [sys.executable, str(AQUI / "capturar.py")] + [a for a in sys.argv[1:] if not a.startswith("--esquema") and a != args.esquema]
        try:
            if args.vivo:
                if not vivo.hay_bus_propio():
                    print("--vivo necesita dbus-run-session (el bus propio): no se prueba en el bus de la sesión", file=sys.stderr)
                    return 2
                orden = [a if a != args.vivo else str(Path(args.vivo).expanduser().resolve()) for a in orden]
                # el bus propio y, al acabar, sus servicios huérfanos (el portal, ksecretd), por PID: `gui_comun.galeria.vivo`
                return vivo.correr_en_bus_propio(orden, env, carpeta)
            return subprocess.run(orden, env=env).returncode
        finally:
            shutil.rmtree(carpeta, ignore_errors=True)

    from sim_app import aplicacion
    from gui_comun.nucleo import Aplicacion
    from gui_comun.qt import QTimer

    _marca("importado el studio")
    app = Aplicacion(aplicacion.APP_ID, aplicacion.NOMBRE, version=aplicacion.APP_VERSION, organizacion=aplicacion.ORG_NAME, nombre_ajustes=aplicacion.APP_NAME)
    piezas = aplicacion.construir(app)
    modelos, operaciones, interfaz = (piezas[k] for k in ("modelos", "operaciones", "interfaz"))
    _marca("controladores construidos")
    if not app.cargar(aplicacion.QML_DIR / "Main.qml"):
        return 1
    _marca("QML cargado")
    raiz = app.motor.rootObjects()[0]
    raiz.setProperty("width", args.ancho)
    raiz.setProperty("height", args.alto)

    def listo():
        if args.modelo:
            modelos.irA(args.modelo)
            modelos.aplicarEscenarioPorIndice(args.escenario)
            if args.rastro:
                modelos.correr()
                piezas["medidas"].fijarRastro(True)
            for par in args.valor:
                nombre, _, valor = par.partition("=")
                modelos.fijarValor(nombre, float(valor))
                if args.rastro:
                    modelos.correr()
            if not args.sin_correr:
                operaciones.fijar("verificar")
                operaciones.simular()
                operaciones.fijar("correr")
                operaciones.simular()
            if args.sensibilidad:
                parametro, _, magnitud = args.sensibilidad.partition(":")
                modelos.calcularSensibilidad(parametro, magnitud)
        if args.operacion:
            operaciones.fijar(args.operacion)
        calculadora = piezas["calculadora"]
        for nombre in calculadora.ejemplos:
            if args.ejemplo and nombre.startswith(args.ejemplo):
                calculadora.ejemplo(nombre)
        if args.ggb:
            calculadora.importarGgb(args.ggb)
        for linea in args.hoja:
            calculadora.agregar(linea)
        for m in args.medir:
            que, i, j, a, b = (m.split(":") + ["-1", "", ""])[:5] if m.count(":") < 4 else m.split(":")
            (calculadora if args.vista == 7 else piezas["medidas"]).medir(que, int(i), int(j or -1), a, b)
        if args.vista == 7:
            if calculadora.funciones:
                calculadora.calcularSimbolico("derivada", calculadora.funciones[0]["i"], "0")
                calculadora.calcularTabla(calculadora.funciones[0]["i"], "0", "10", "1")
            QTimer.singleShot(600, lambda: interfaz.pedir.emit("calculadora", {"pestana": args.panel}))
        QTimer.singleShot(300, lambda: interfaz.pedir.emit("vista", {"indice": args.vista}))
        if args.vista == 6:
            QTimer.singleShot(900, ir_al_paso)
        if args.paleta is not None:
            QTimer.singleShot(900, lambda: interfaz.pedir.emit("paleta", {"texto": args.paleta}))
        # la espera se cuenta desde que la vista quedó puesta, no desde el arranque: crear la calculadora (SymPy) o
        # cambiar de vista con la máquina cargada bloquea el hilo, y una espera fija capturaba el lienzo sin pintar
        def vista_puesta():
            _marca("modelo corrido y vista puesta")
            if args.vivo:
                QTimer.singleShot(max(args.espera, 2200), capturar_y_cambiar)
            else:
                app.capturar(args.salida, espera_ms=args.espera)
        QTimer.singleShot(1000, vista_puesta)

    def ir_al_paso():
        r = piezas["recorrido"]
        r.entrar()
        r.ir(args.paso)
        for fila, signo in zip(r.predicciones, args.predecir):
            r.predecir(fila["magnitud"], signo)
        if args.predecir:
            r.observar()

    def capturar_y_cambiar():
        """El cambio de esquema en vivo, solo en el bus propio de dbus-run-session (nunca en el de la sesión)."""
        raiz.grabWindow().save(args.salida)
        print("CAPTURA", args.salida, "· texto", modelos._color_texto)
        from gui_comun.galeria import vivo
        if not vivo.aplicar_esquema_en_vivo(Path(args.vivo)):        # falso, sin tocar nada, si el bus es el de la sesión
            print("el bus es el de la sesión (o la configuración es la real): no se emite notifyChange", file=sys.stderr)
            app.app.exit(2)
            return
        segunda = str(Path(args.salida).with_name(Path(args.salida).stem + "-vivo.png"))

        antes = modelos._color_texto

        def segunda_captura():
            raiz.grabWindow().save(segunda)
            print("CAPTURA", segunda, "· texto", modelos._color_texto)
            if modelos._color_texto == antes:          # el esquema no llegó a la ventana: que no pase por bueno
                print("el cambio en vivo no llegó a la ventana (¿QT_QPA_PLATFORMTHEME distinto de «kde»?)", file=sys.stderr)
                app.app.exit(3)
                return
            app.app.quit()
        QTimer.singleShot(3500, segunda_captura)

    QTimer.singleShot(400, listo)
    codigo = app.app.exec()
    _marca("capturado")
    app.cerrar()
    print("CAPTURA", args.salida)
    return codigo


if __name__ == "__main__":
    sys.exit(main())
