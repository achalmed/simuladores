"""studio/sim_app/servicios/calculadora_datos.py — los nombres de la calculadora que el menú necesita al arrancar, aparte para no importar SymPy (dos segundos) hasta abrirla."""
from __future__ import annotations

ROLES = ("azul", "rojo", "verde", "dorado", "morado", "cian")

SIMBOLICO = {"derivada": "Derivada", "derivada2": "Segunda derivada", "integral": "Primitiva", "simplificar": "Simplificar", "factorizar": "Factorizar", "desarrollar": "Desarrollar",
             "parciales": "Fracciones parciales", "resolver": "Resolver f(x) = 0", "limite_inf": "Límite en +∞", "limite_menos": "Límite en −∞", "limite": "Límite en un punto",
             "taylor": "Polinomio de Taylor (orden 3)", "elasticidad": "Elasticidad"}

EJEMPLOS = {
    "Oferta y demanda con impuesto": ["D(x) = a - b*x", "S(x) = c + d*x", "S_t(x) = S(x) + t0", "a = 100", "b = 2", "c = 10", "d = 1", "t0 = 15"],
    "Monopolio": ["P(x) = 100 - x", "IMg(x) = 100 - 2x", "CMg(x) = c", "CMe(x) = c + 400/x", "c = 20"],
    "Función de producción y PMg": ["f(x) = A x^α", "g(x) = f'(x)", "A = 4", "α = 0.5"],
    "Curvas de indiferencia y presupuesto": ["z = x^a y^(1 - a)", "p x + q y = m", "a = 0.5", "p = 1", "q = 2", "m = 10"],
    "Solow: inversión y depreciación": ["i(x) = s A x^α", "h(x) = (n + δ) x", "s = 0.3", "A = 1", "α = 0.4", "n = 0.02", "δ = 0.05"],
    "Ecuación diferencial logística": ["y' = r y (1 - y/K)", "r = 0.8", "K = 5"],
    "Geometría: triángulo": ["A = (0, 0)", "B = (4, 1)", "C = (1, 3)", "Poligono(A, B, C)", "Circunferencia(A, 2)"],
}
