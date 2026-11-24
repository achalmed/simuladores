#!/usr/bin/env python3
"""simuladores/estadistica/main.py — Laboratorio de Estadística Computacional (simuladores/estadistica).

Disciplina hermana de macro/ bajo el paraguas simuladores/: reusa el MOTOR de
la raíz (base/graficos/reporte/laboratorio) y aporta su propio config + modelos.

USO:
  python3 main.py            ← abre el laboratorio interactivo 
  verificar [<modelo>]       control de calidad: los TEOREMAS como chequeos numéricos
  reporte [<modelo>|--todos] informes MD + figuras en salidas/
  listar · ficha · simular · comparar · sensibilidad · fuentes

<modelo> acepta id (e02), slug (poblacion_muestra) o archivo (e02_poblacion_muestra).
Currículo: docs/laboratorio-estadistica.md (239 temas, 20 secciones).
"""

import sys
from pathlib import Path

_AQUI = Path(__file__).resolve().parent          # la disciplina (config, modelos)
sys.path.insert(0, str(_AQUI.parent))            # simuladores/ (el motor)
sys.path.insert(0, str(_AQUI))                   # la disciplina primero: su config y sus modelos ganan
import disciplina  # noqa: E402

if __name__ == "__main__":
    disciplina.main("estadistica", "Laboratorio de Estadística Computacional (disciplina de simuladores).")
