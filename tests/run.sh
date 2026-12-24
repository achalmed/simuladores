#!/usr/bin/env bash
# tests/run.sh — corre las pruebas de Simuladores Studio (tests/studio) y de la ficha pedagógica del motor (tests/motor) con pytest, con la carpeta temporal en disco y sin caché.
# Uso: tests/run.sh [opciones de pytest]   (p. ej. -k corridas)
#      tests/run.sh -m "not ventana"      la pasada rápida: sin las pruebas que abren la ventana (marcadas solas en conftest.py)
# Las del motor (cada disciplina al 100 %) se corren aparte: `python3 main.py verificar` desde la raíz, como dice CLAUDE.md.
# La carpeta temporal va a ~/.cache (no a /tmp, que es RAM). Nada toca los modelos reales ni catalogo.json: cada prueba
# parte del laboratorio de muestra (studio/muestra.py) en un temporal. Las pruebas en proceso usan el binding del Python
# que corre pytest; las de QML y la de humo abren un proceso hijo con el Python del sistema (/usr/bin/python3, el del Qt
# con Kirigami; el .venv del repo si existe) sin pantalla y con HOME, XDG_CONFIG_HOME y XDG_CACHE_HOME temporales.
set -euo pipefail

DIR_PRUEBAS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/studio"
DIR_MOTOR="$(dirname "$DIR_PRUEBAS")/motor"   # la ficha pedagógica del motor (pedagogia.py), sin Qt
BASE_TMP="${XDG_CACHE_HOME:-$HOME/.cache}/pytest/simuladores-studio"
mkdir -p "$BASE_TMP"

export PYTHONDONTWRITEBYTECODE=1
export QT_QPA_PLATFORM=offscreen
# El intérprete es el .venv del repo (suite.yml: `entorno: venv`), que es quien tiene pytest y
# matplotlib; el Python del sistema no los trae desde que se retiró Anaconda. Si no hay .venv se
# intenta con python3, y si tampoco puede, se dice cómo crearlo en vez de fallar sin explicación.
RAIZ="$(dirname "$(dirname "$DIR_PRUEBAS")")"
PY_PRUEBAS="$RAIZ/.venv/bin/python"
[ -x "$PY_PRUEBAS" ] || PY_PRUEBAS="$(command -v python3)"
if ! "$PY_PRUEBAS" -c 'import pytest' 2>/dev/null; then
    echo "tests/run.sh: $PY_PRUEBAS no tiene pytest. Crea el entorno del repo:" >&2
    echo "  /usr/bin/python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi
exec "$PY_PRUEBAS" -m pytest "$DIR_PRUEBAS" "$DIR_MOTOR" --basetemp "$BASE_TMP" -p no:cacheprovider -q "$@"
