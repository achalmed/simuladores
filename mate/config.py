"""simuladores/mate/config.py — lo propio de la disciplina Matemática para Economistas; la paleta y la tipografía son las de estilo.py."""

from pathlib import Path

from estilo import *  # noqa: F401,F403  (AZUL…, DPI, aplicar_estilo, EXIGIR_FUENTES)

DIR_BASE = Path(__file__).resolve().parent
DIR_MODELOS = DIR_BASE / "modelos"
DIR_SALIDAS = DIR_BASE / "salidas"                   # reportes y figuras (regenerable, fuera de git)

# Área del currículo (vocabulario cerrado de docencia/config/areas.yml): decide el pub que la publica (catalogo.json).
AREA = "matematicas"

SECCIONES = {
    1: "I · Funciones y sucesiones",
    2: "II · Cálculo diferencial",
    3: "III · Optimización",
    4: "IV · Optimización con restricciones",
    5: "V · Varias variables",
    6: "VI · Álgebra lineal",
    7: "VII · Estática comparativa",
    8: "VIII · Integración",
    9: "IX · Matemática financiera",
    10: "X · Ecuaciones en diferencias",
    11: "XI · Ecuaciones diferenciales y fases",
    12: "XII · Optimización dinámica",
    13: "XIII · Métodos numéricos",
}

APP_VENTANA = "Laboratorio de Matemática para Economistas"
APP_NOMBRE = "LABORATORIO DE MATEMÁTICA PARA ECONOMISTAS"
APP_TITULO = "Laboratorio Interactivo de Matemática para Economistas"
APP_RECORRIDO = ("Elige un modelo y recórrelo: pregunta → predicción → construcción → experimento → explicación.  "
                 "(↑/↓ y Enter)")
