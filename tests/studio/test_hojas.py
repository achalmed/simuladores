"""tests/studio/test_hojas.py — las hojas guardadas del laboratorio se abren, se calculan y se dibujan sin errores, y se guardan igual."""
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "studio"))
from sim_app.servicios.calculadora import Hoja  # noqa: E402


@pytest.mark.parametrize("ruta", sorted((RAIZ / "hojas").rglob("*.json")), ids=lambda r: r.stem)
def test_la_hoja_se_abre_y_se_dibuja(ruta):
    h = Hoja.de_json(ruta.read_text(encoding="utf-8"))
    h.dibujo(*h.vista)
    assert h.lineas and not any(h.errores), [e for e in h.errores if e]
    for q in h.objetos:
        if q and q.clase == "imagen":
            assert (ruta.parent / q.datos["ruta"]).is_file()
    assert json.loads(h.a_json())["lineas"] == json.loads(ruta.read_text(encoding="utf-8"))["lineas"]
