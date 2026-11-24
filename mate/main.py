#!/usr/bin/env python3
"""simuladores/mate/main.py — Matemática para Economistas: la disciplina sobre el motor común (disciplina.py).

USO: python3 main.py [app | listar | ficha <m> | simular <m> | comparar <m> <esc…> | sensibilidad <m> --param p |
     reporte <m> | verificar [<m>] | fuentes [<m>]]   (sin argumentos abre la aplicación)
"""

import sys
from pathlib import Path

_AQUI = Path(__file__).resolve().parent          # la disciplina (config, modelos)
sys.path.insert(0, str(_AQUI.parent))            # simuladores/ (el motor)
sys.path.insert(0, str(_AQUI))                   # la disciplina primero: su config y sus modelos ganan
import disciplina  # noqa: E402

if __name__ == "__main__":
    disciplina.main("mate", "Laboratorio de Matemática para Economistas (disciplina de simuladores).")
