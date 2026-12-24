"""tests/studio/test_capturador.py — el capturador de la ventana (`studio/capturar.py`): toma el entorno de captura de la
base (`gui_comun.galeria`) y guarda fuera de su carpeta de inicio temporal las dos cachés que hacían lenta cada captura
(las tipografías de matplotlib y el QML compilado). Modernización del 2026-12-24."""
from __future__ import annotations

import re
from pathlib import Path

from conftest import STUDIO


def test_el_capturador_usa_el_entorno_comun_y_caches_estables(tmp_path, monkeypatch):
    codigo = (STUDIO / "capturar.py").read_text(encoding="utf-8")
    assert "entorno_de_captura(" in codigo and "vivo.correr_en_bus_propio(" in codigo and "vivo.aplicar_esquema_en_vivo(" in codigo
    assert "_detener_servicios_del_bus" not in codigo                             # pendiente de gui-comun/estado.md: ya es de la base
    assert not re.search(r"XDG_DATA_HOME.*Path\.home\(\)", codigo)                # los datos de la captura no van a la casa real
    import importlib.util
    spec = importlib.util.spec_from_file_location("capturar_studio", STUDIO / "capturar.py")
    capturar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(capturar)
    monkeypatch.setenv("SIMULADORES_STUDIO_CACHE_CAPTURA", str(tmp_path / "cache"))
    caches = capturar.caches_estables()
    assert caches == {"MPLCONFIGDIR": str(tmp_path / "cache" / "matplotlib"), "QML_DISK_CACHE_PATH": str(tmp_path / "cache" / "qml")}
    assert all(Path(v).is_dir() for v in caches.values())


def test_el_cambio_en_vivo_pide_el_tema_de_plataforma_de_kde_y_falla_si_no_llega():
    codigo = (STUDIO / "capturar.py").read_text(encoding="utf-8")
    assert '("kde" if args.vivo else "generic")' in codigo            # solo el tema de KDE oye notifyChange
    assert "if modelos._color_texto == antes:" in codigo and "app.app.exit(3)" in codigo   # dos capturas iguales no pasan por buenas
