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
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))


def _detener_servicios_del_bus(carpeta: str) -> None:
    """Los servicios que el bus propio activó (el portal, ksecretd) sobreviven a `dbus-run-session`: se detienen por su
    PID, solo los que llevan en su entorno la carpeta temporal de ESTA captura (nunca por nombre ni por patrón)."""
    import signal
    marca = f"SIMULADORES_STUDIO_CAPTURA={carpeta}".encode()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if marca in (proc / "environ").read_bytes().split(b"\0"):
                os.kill(int(proc.name), signal.SIGTERM)
        except (OSError, ValueError):
            continue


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
    parser.add_argument("--espera", type=int, default=2400, help="milisegundos antes de capturar (más, con la máquina cargada)")
    parser.add_argument("--ancho", type=int, default=1400)
    parser.add_argument("--alto", type=int, default=860)
    args = parser.parse_args()

    if "SIMULADORES_STUDIO_CAPTURA" not in os.environ:      # primera pasada: la muestra, el entorno temporal (y esquema), y relanzar
        from sim_app import aplicacion
        aplicacion.relanzar_con_venv(sys.argv[1:], guion=Path(__file__))   # con el .venv hay fórmulas y figura académica
        from gui_comun.galeria.esquema import entorno_con_esquema
        import muestra
        carpeta = Path(tempfile.mkdtemp(prefix="simuladores-studio-captura-", dir="/tmp"))   # fuera de la carpeta de inicio
        m = muestra.crear(carpeta / "muestra")
        hogar = Path(m.entorno["HOME"])
        config_usuario = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        for nombre in ("kdeglobals", "kcminputrc", "Kvantum", "fontconfig"):
            origen = config_usuario / nombre
            if origen.is_dir():
                shutil.copytree(origen, hogar / ".config" / nombre, dirs_exist_ok=True)
            elif origen.is_file():
                shutil.copy2(origen, hogar / ".config" / nombre)
        env = entorno_con_esquema(Path(args.esquema).expanduser(), hogar / ".config") if args.esquema else dict(os.environ, XDG_CONFIG_HOME=str(hogar / ".config"))
        if args.esquema:
            # con QApplication (gui-comun 3.0) los campos los pinta el QStyle (Kvantum) con la paleta de su tema: el tema
            # de Kvantum va a juego con el esquema forzado (LliphiOscuro.colors → LliphiOscuro), o salen claros (Git Studio)
            tema, kv = Path(args.esquema).stem, hogar / ".config" / "Kvantum"
            if (kv / tema).is_dir():
                (kv / "kvantum.kvconfig").write_text(f"[General]\ntheme={tema}\n", encoding="utf-8")
        env.update(m.entorno)
        env.update({"XDG_DATA_HOME": str(Path.home() / ".local" / "share"), "SIMULADORES_STUDIO_CAPTURA": str(carpeta), "QT_QPA_PLATFORM": "offscreen"})
        env["QT_QPA_PLATFORMTHEME"] = os.environ.get("QT_QPA_PLATFORMTHEME") or "generic"    # con «kde» el offscreen se cae desde Qt 6.10 al pintar un gráfico (2026-11-23)
        env.setdefault("QT_QUICK_BACKEND", "rhi")
        orden = [sys.executable, str(AQUI / "capturar.py")] + [a for a in sys.argv[1:] if not a.startswith("--esquema") and a != args.esquema]
        if args.vivo:
            if not shutil.which("dbus-run-session"):
                print("--vivo necesita dbus-run-session (el bus propio): no se prueba en el bus de la sesión", file=sys.stderr)
                return 2
            orden = [a if a != args.vivo else str(Path(args.vivo).expanduser().resolve()) for a in orden]
            env["SIMULADORES_STUDIO_BUS_SESION"] = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "")
            orden = ["dbus-run-session", "--"] + orden
        codigo = subprocess.run(orden, env=env).returncode
        if args.vivo:
            _detener_servicios_del_bus(str(carpeta))
        shutil.rmtree(carpeta, ignore_errors=True)
        return codigo

    from sim_app import aplicacion
    from gui_comun.nucleo import Aplicacion
    from gui_comun.qt import QTimer

    app = Aplicacion(aplicacion.APP_ID, aplicacion.NOMBRE, version=aplicacion.APP_VERSION, organizacion=aplicacion.ORG_NAME, nombre_ajustes=aplicacion.APP_NAME)
    piezas = aplicacion.construir(app)
    modelos, operaciones, interfaz = (piezas[k] for k in ("modelos", "operaciones", "interfaz"))
    if not app.cargar(aplicacion.QML_DIR / "Main.qml"):
        return 1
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
        if args.vivo:
            QTimer.singleShot(3200, lambda: capturar_y_cambiar())
            return
        app.capturar(args.salida, espera_ms=args.espera)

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
        bus = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "")
        if not bus or bus == os.environ.get("SIMULADORES_STUDIO_BUS_SESION", ""):
            print("el bus es el de la sesión: no se emite notifyChange", file=sys.stderr)
            app.app.exit(2)
            return
        from gui_comun.galeria.esquema import kdeglobals_con_esquema
        config = Path(os.environ["XDG_CONFIG_HOME"])
        vivo = Path(args.vivo)
        kdeglobals_con_esquema(vivo, config / "kdeglobals", kdeglobals=config / "kdeglobals")
        if (config / "Kvantum" / vivo.stem).is_dir():
            (config / "Kvantum" / "kvantum.kvconfig").write_text(f"[General]\ntheme={vivo.stem}\n", encoding="utf-8")
        subprocess.run(["dbus-send", "--session", "--type=signal", "/KGlobalSettings", "org.kde.KGlobalSettings.notifyChange", "int32:0", "int32:0"], check=False)
        segunda = str(Path(args.salida).with_name(Path(args.salida).stem + "-vivo.png"))

        def segunda_captura():
            raiz.grabWindow().save(segunda)
            print("CAPTURA", segunda, "· texto", modelos._color_texto)
            app.app.quit()
        QTimer.singleShot(3500, segunda_captura)

    QTimer.singleShot(400, listo)
    codigo = app.app.exec()
    app.cerrar()
    print("CAPTURA", args.salida)
    return codigo


if __name__ == "__main__":
    sys.exit(main())
