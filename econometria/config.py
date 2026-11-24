"""simuladores/econometria/config.py — lo propio de la disciplina Econometría; la paleta y la tipografía son las de estilo.py."""

from pathlib import Path

from estilo import *  # noqa: F401,F403  (AZUL…, DPI, aplicar_estilo, EXIGIR_FUENTES)

DIR_BASE = Path(__file__).resolve().parent
DIR_MODELOS = DIR_BASE / "modelos"
DIR_SALIDAS = DIR_BASE / "salidas"                   # reportes y figuras (regenerable, fuera de git)

# Área del currículo (vocabulario cerrado de docencia/config/areas.yml): decide el pub que la publica (catalogo.json).
AREA = "estadistica-econometria"

SECCIONES = {
    1: "I · Regresión lineal y geometría de MCO",
    2: "II · Propiedades e inferencia",
    3: "III · Especificación",
    4: "IV · Perturbaciones no esféricas",
    5: "V · Endogeneidad e instrumentos",
    6: "VI · Verosimilitud y momentos",
    7: "VII · Variable dependiente limitada",
    8: "VIII · Datos de panel",
    9: "IX · Series de tiempo",
    10: "X · Volatilidad y pronóstico",
    11: "XI · Econometría espacial",
    12: "XII · Inferencia causal",
    13: "XIII · Aprendizaje automático causal",
    14: "XIV · Econometría bayesiana",
    15: "XV · Aplicaciones al Perú",
}

APP_VENTANA = "Laboratorio de Econometría"
APP_NOMBRE = "LABORATORIO DE ECONOMETRÍA"
APP_TITULO = "Laboratorio Interactivo de Econometría"
APP_RECORRIDO = ("Elige un modelo y recórrelo: pregunta → predicción → construcción → experimento → explicación.  "
                 "(↑/↓ y Enter)")
