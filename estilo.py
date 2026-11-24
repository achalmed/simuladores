"""simuladores/estilo.py — la identidad visual común del laboratorio (MOTOR COMPARTIDO, raíz).

La paleta y la tipografía de las figuras, una sola vez: el `config.py` de cada disciplina nueva hace
`from estilo import *` y añade solo lo suyo (rutas, SECCIONES, AREA, etiquetas APP_*). macro/ y estadistica/ conservan
la suya, idéntica, hasta que se unifiquen.
"""

import os

import matplotlib

# Plasma/Wayland: xcb (X11) es el fallback estable para los modos interactivos de matplotlib.
if os.environ.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

AZUL = "#1F3864"      # títulos, anotaciones
AZUL2 = "#2E5496"     # primera serie / curva principal
ROJO = "#9E2A2B"      # segunda serie / choques / lo que falla
DORADO = "#C9A227"    # equilibrio, referencia teórica
GRIS = "#B0B7C3"      # rejilla, líneas auxiliares
VERDE = "#3A7D44"     # tercera serie
MORADO = "#6B4C9A"    # cuarta serie
CIAN = "#2A7F8E"      # quinta serie

DPI = 150
TAMANO_FIGURA = (9.0, 5.5)
USAR_TEX_COMPLETO = False

# Con True, un modelo sin citas comprobadas contra la edición (fuentes.py) hace fallar `verificar`.
EXIGIR_FUENTES = True
PROCEDENCIA_POR_DEFECTO = "fuentes citadas por página y comprobadas contra la edición (Ficha.fuentes)"

APP_UNIDAD_NIVEL = "Sección"
APP_PASO_RESULTADOS = "Resultados y propiedades"
APP_PANEL_RESULTADOS = "RESULTADOS"
APP_PASO_COMPARACION = "Comparación de escenarios"


def aplicar_estilo():
    """Tipografía académica de las figuras (serif + mathtext STIX), global."""
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.unicode_minus": False, "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 11.5, "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
    })
    if USAR_TEX_COMPLETO:
        matplotlib.rcParams.update({"text.usetex": True,
                                    "text.latex.preamble": r"\usepackage{amsmath}\usepackage[utf8]{inputenc}"})
