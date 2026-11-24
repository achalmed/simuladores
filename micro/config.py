"""simuladores/micro/config.py — lo propio de la disciplina Microeconomía; la paleta y la tipografía son las de estilo.py."""

from pathlib import Path

from estilo import *  # noqa: F401,F403  (AZUL…, DPI, aplicar_estilo, EXIGIR_FUENTES)

DIR_BASE = Path(__file__).resolve().parent
DIR_MODELOS = DIR_BASE / "modelos"
DIR_SALIDAS = DIR_BASE / "salidas"                   # reportes y figuras (regenerable, fuera de git)

# Área del currículo (vocabulario cerrado de docencia/config/areas.yml): decide el pub que la publica (catalogo.json).
AREA = "microeconomia"

SECCIONES = {
    1: "I · Fundamentos y mercado",
    2: "II · Consumidor",
    3: "III · Empresa",
    4: "IV · Estructuras de mercado",
    5: "V · Teoría de juegos",
    6: "VI · Información asimétrica",
    7: "VII · Riesgo e incertidumbre",
    8: "VIII · Equilibrio general",
    9: "IX · Bienestar y economía pública",
    10: "X · Subastas, mecanismos y emparejamiento",
    11: "XI · Economía laboral",
    12: "XII · Economía conductual",
    13: "XIII · Recursos naturales y comercio",
}

APP_VENTANA = "Laboratorio de Microeconomía"
APP_NOMBRE = "LABORATORIO DE MICROECONOMÍA"
APP_TITULO = "Laboratorio Interactivo de Microeconomía"
APP_RECORRIDO = ("Elige un modelo y recórrelo: pregunta → predicción → construcción → experimento → explicación.  "
                 "(↑/↓ y Enter)")
