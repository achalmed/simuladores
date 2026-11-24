"""simuladores/econometria/modelos/nivel_08/r25_panel_dinamico.py — panel dinámico: sesgo de Nickell y Arellano-Bond (sección VIII).

Autorregresivo de primer orden con efecto individual, en su distribución estacionaria (Croissant y Millo, 7.1):
  y_nt = ρ·y_n(t−1) + η_n + ν_nt,   t = 2…T
  MCO:    plim ρ̂ = ρ + (1 − ρ²)σ_η²/[(1 + ρ)σ_η² + (1 − ρ)σ_ν²]   (hacia arriba)
  intra:  el sesgo de Nickell, hacia abajo, de orden 1/T
  Anderson y Hsiao: en diferencias, con y_n(t−2) de instrumento;  Arellano y Bond: MGM con todos los niveles atrasados
Con errores normales todo depende de S = Σ_n y_n y_n′, que es de Wishart: se simula S y no el panel. `rez` limita los niveles
atrasados que se usan como instrumentos.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config


def _cov(T, rho, rel):
    """Covarianza de (y_1…y_T) de un individuo en la distribución estacionaria, con σ_ν = 1 y σ_η = rel."""
    d = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    return rel ** 2 / (1 - rho) ** 2 + rho ** d / (1 - rho ** 2)


def _plim_mco(rho, rel):
    return rho + (1 - rho ** 2) * rel ** 2 / ((1 + rho) * rel ** 2 + (1 - rho))


def _plim_intra(rho, T):
    """Límite del intra con N → ∞; m = T − 1 es el número de ecuaciones (la T de la fórmula publicada)."""
    m = T - 1
    c = 1 - (1 - rho ** m) / (m * (1 - rho))
    return rho - (1 + rho) / (m - 1) * c / (1 - 2 * rho / ((1 - rho) * (m - 1)) * c)


def _primera_etapa(rho, rel):
    """Coeficiente de la primera etapa con T = 3: Δy_2 sobre y_1 (7.19)."""
    k = (1 - rho) ** 2 / (1 - rho ** 2)
    return (rho - 1) * k / (rel ** 2 + k)


def _instrumentos(T, rez):
    """Pares (t, s): en la ecuación de t (desde la tercera) sirve de instrumento el nivel de s ≤ t − 2, hasta `rez` rezagos."""
    pares = [(t, s) for t in range(2, T) for s in range(max(0, t - 1 - rez), t - 1)]
    return np.array([a for a, _ in pares]), np.array([b for _, b in pares])


def _wishart(N, T, rho, rel, R, semilla):
    """R matrices S = Σ_n y_n y_n′ por la descomposición de Bartlett."""
    rng = np.random.default_rng(semilla)
    A = np.tril(rng.standard_normal((R, T, T)), -1)
    i = np.arange(T)
    A[:, i, i] = np.sqrt(rng.chisquare(N - i, (R, T)))
    B = np.linalg.cholesky(_cov(T, rho, rel)) @ A
    return B @ B.transpose(0, 2, 1)


def _estimar(S, rez):
    """(MCO, intra, Anderson-Hsiao, Arellano-Bond de un paso) de cada S (R×T×T)."""
    T = S.shape[-1]
    i, j = np.arange(1, T), np.arange(T - 1)
    num, den = S[:, i, j].sum(1), S[:, j, j].sum(1)
    mco = num / den
    c = S[:, i[:, None], j[None, :]].sum((1, 2)) / (T - 1)
    d = S[:, j[:, None], j[None, :]].sum((1, 2)) / (T - 1)
    intra = (num - c) / (den - d)
    k = np.arange(2, T)
    ah = (S[:, k, k - 2] - S[:, k - 1, k - 2]).sum(1) / (S[:, k - 1, k - 2] - S[:, k - 2, k - 2]).sum(1)
    t, s = _instrumentos(T, rez)
    zx, zy = S[:, s, t - 1] - S[:, s, t - 2], S[:, s, t] - S[:, s, t - 1]
    dif = np.abs(np.subtract.outer(t, t))
    h = np.where(dif == 0, 2.0, np.where(dif == 1, -1.0, 0.0))
    W = S[:, s[:, None], s[None, :]] * h
    sol = np.linalg.solve(W, zx[:, :, None])[:, :, 0]
    return mco, intra, ah, np.einsum("ij,ij->i", sol, zy) / np.einsum("ij,ij->i", sol, zx)


@lru_cache(maxsize=64)
def _simular(N, T, rho, rel, rez):
    J = len(_instrumentos(T, rez)[0])
    R = 1500 if J <= 10 else 800 if J <= 25 else 400
    return _estimar(_wishart(N, T, rho, rel, R, _mc.SEMILLA + 25), rez), J


def _sim(p):
    T = int(round(p["T"]))
    return _simular(int(round(p["N"])), T, float(p["rho"]), float(p["rel"]), min(int(round(p["rez"])), T - 2))


def _dispersion(v):
    a, b = np.percentile(v, [25, 75])
    return float(b - a) / 1.349


def _resultados(p):
    (mco, intra, ah, ab), J = _sim(p)
    T = int(round(p["T"]))
    return {"MCO: límite": _plim_mco(p["rho"], p["rel"]), "intra: límite (Nickell)": _plim_intra(p["rho"], T),
            "MCO simulado (mediana)": float(np.median(mco)), "intra simulado (mediana)": float(np.median(intra)),
            "Anderson-Hsiao simulado (mediana)": float(np.median(ah)), "Arellano-Bond simulado (mediana)": float(np.median(ab)),
            "Anderson-Hsiao: dispersión": _dispersion(ah), "Arellano-Bond: dispersión": _dispersion(ab),
            "primera etapa con T = 3": _primera_etapa(p["rho"], p["rel"])}


def _curvas(p):
    (mco, intra, ah, ab), J = _sim(p)
    T, r = int(round(p["T"])), np.linspace(0.0, 0.95, 191)
    med = [float(np.median(v)) for v in (mco, intra, ab)]
    return {"lineas": {"MCO": (r, _plim_mco(r, p["rel"]), config.ROJO), "consistente: $\\rho$": (r, r, config.GRIS),
                       "intra": (r, _plim_intra(r, T), config.AZUL2)},
            "puntos": [(p["rho"], med[0], ""), (p["rho"], med[1], ""), (p["rho"], med[2], "")],
            "anotacion": (f"puntos: MCO {med[0]:.2f}; Arellano-Bond {med[2]:.2f}; intra {med[1]:.2f}\n"
                          f"con $\\rho = {p['rho']:.2f}$ y {J} instrumento(s)\n"
                          f"dispersión: A-B {_dispersion(ab):.3f}; Anderson-Hsiao {_dispersion(ah):.3f}")}


def _ecuaciones_calibradas(p):
    T, rho, rel = int(round(p["T"])), p["rho"], p["rel"]
    return [f"y_{{nt}} = {rho:.2f}\\,y_{{n(t-1)}} + \\eta_n + \\nu_{{nt}}, \\quad \\sigma_\\eta = {rel:.2f}\\,\\sigma_\\nu",
            f"plim\\,\\hat\\rho_{{MCO}} = {rho:.2f} + {_plim_mco(rho, rel) - rho:.3f} = {_plim_mco(rho, rel):.3f}",
            f"plim\\,\\hat\\rho_{{intra}} = {rho:.2f} - {rho - _plim_intra(rho, T):.3f} = {_plim_intra(rho, T):.3f}",
            f"plim\\,\\hat\\pi = {_primera_etapa(rho, rel):.3f}, \\quad J = {len(_instrumentos(T, min(int(round(p['rez'])), T - 2))[0])}"]


_P0 = {"rho": 0.4, "rel": 1.0, "T": 7.0, "N": 100.0, "rez": 10.0}


def _panel(N, T, rho, rel, R, semilla):
    """R paneles N×T completos, para contrastar con el atajo de Wishart."""
    rng = np.random.default_rng(semilla)
    return rng.standard_normal((R, N, T)) @ np.linalg.cholesky(_cov(T, rho, rel)).T


def _v_limites_exactos():
    """MCO e intra: el cociente de esperanzas con la covarianza exacta y la matriz que quita la media, contra las fórmulas."""
    peor = 0.0
    for T in (4, 7, 12, 30):
        for rho in (0.0, 0.3, 0.6, 0.9):
            C = _cov(T, rho, 0.7)
            M = np.eye(T - 1) - 1 / (T - 1)
            xx, xy = C[:-1, :-1], C[1:, :-1]
            peor = max(peor, abs(np.trace(M @ xy) / np.trace(M @ xx) - _plim_intra(rho, T)),
                       abs(np.trace(xy) / np.trace(xx) - _plim_mco(rho, 0.7)))
    C = _cov(3, 0.6, 0.7)
    pi = (C[0, 1] - C[0, 0]) / C[0, 0]
    return peor < 1e-9 and abs(pi - _primera_etapa(0.6, 0.7)) < 1e-12, \
        f"error máximo {peor:.1e}; primera etapa {pi:.5f} = {_primera_etapa(0.6, 0.7):.5f}"


def _v_publicados():
    """Cifras publicadas: −0,167 con diez periodos y ρ = 0,5 (es el primer factor) y 20 % del coeficiente con T = 30 (Judson y Owen)."""
    f, ent = -(1.5) / 9, _plim_intra(0.5, 11) - 0.5
    rel = (_plim_intra(0.2, 31) - 0.2) / 0.2
    return abs(f + 0.167) < 5e-4 and abs(ent - f) < 0.01 and abs(rel + 0.20) < 0.02, \
        f"−(1 + ρ)/(T − 1) = {f:.3f}; fórmula entera {ent:.3f}; con T = 30 y ρ = 0,2: {100 * rel:.1f} % del coeficiente"


def _v_matrices():
    """Los estimadores por S, contra las matrices del panel: y − media, matriz L de instrumentos (7.4) y G de Baltagi (8.8)."""
    T = 6
    peor = 0.0
    for rez in (1, 2, 4):
        y = _panel(40, T, 0.5, 1.0, 1, 250 + rez)[0]
        est = [float(v[0]) for v in _estimar((y.T @ y)[None], rez)]
        x, z = y[:, :-1], y[:, 1:]
        xd = x - x.mean(1, keepdims=True)
        dy = np.diff(y, axis=1)
        t, s = _instrumentos(T, rez)
        Zx, Zy, W = 0.0, 0.0, 0.0
        G = 2 * np.eye(T - 2) - np.eye(T - 2, k=1) - np.eye(T - 2, k=-1)
        for n in range(40):
            L = np.zeros((T - 2, len(t)))
            L[t - 2, np.arange(len(t))] = y[n, s]
            Zx, Zy, W = Zx + L.T @ dy[n, :-1], Zy + L.T @ dy[n, 1:], W + L.T @ G @ L
        Wi = np.linalg.inv(W)
        d = [np.sum(x * z) / np.sum(x * x), np.sum(xd * z) / np.sum(xd * xd),
             np.sum(y[:, :-2] * dy[:, 1:]) / np.sum(y[:, :-2] * dy[:, :-1]), (Zx @ Wi @ Zy) / (Zx @ Wi @ Zx)]
        peor = max(peor, max(abs(a - b) for a, b in zip(d, est)))
    return peor < 1e-9, f"cuatro estimadores y tres juegos de instrumentos: error máximo {peor:.1e}"


def _v_sargan():
    """Bowsher (citado por Baltagi): con N = 100, T = 5 y ρ = 0,4, la Sargan de dos pasos tiene media 5,12 y rechaza 5,2 %."""
    R, N, T = 3000, 100, 5
    y = _panel(N, T, 0.4, 1.0, R, 251)
    dy = np.diff(y, axis=2)
    t, s = _instrumentos(T, T)
    Z = y[:, :, s]
    zx, zy = Z * dy[:, :, t - 2], Z * dy[:, :, t - 1]
    a, b = zx.sum(1), zy.sum(1)
    S = y.transpose(0, 2, 1) @ y
    d1 = _estimar(S, T)[3]
    e = zy - d1[:, None, None] * zx
    W = e.transpose(0, 2, 1) @ e
    sol = np.linalg.solve(W, a[:, :, None])[:, :, 0]
    d2 = np.einsum("ij,ij->i", sol, b) / np.einsum("ij,ij->i", sol, a)
    m = b - d2[:, None] * a
    J = np.einsum("ij,ij->i", m, np.linalg.solve(W, m[:, :, None])[:, :, 0])
    med, rech = float(J.mean()), float(np.mean(J > _mc.chi2_critico(5)))
    return abs(med - 5.12) < 4 * math.sqrt(10 / R) + 0.1 and abs(rech - 0.052) < 4 * _mc.ee_prop(0.052, R), \
        f"media {med:.2f} (5,12), rechazo {100 * rech:.1f} % (5,2 %); {R} paneles"


def _v_consistencia():
    """Con N grande, Arellano-Bond queda en ρ, MCO e intra en sus límites; con T = 3, Arellano-Bond = Anderson-Hsiao."""
    S = _wishart(20000, 7, 0.4, 1.0, 200, 252)
    mco, intra, ah, ab = _estimar(S, 5)
    z = [abs(float(np.mean(v)) - c) / (float(np.std(v)) / math.sqrt(200)) for v, c in
         ((mco, _plim_mco(0.4, 1.0)), (intra, _plim_intra(0.4, 7)), (ab, 0.4))]
    S3 = _wishart(100, 3, 0.4, 1.0, 50, 253)
    e3 = _estimar(S3, 1)
    d = float(np.abs(e3[2] - e3[3]).max())
    return max(z) < 4 and d < 1e-9 and np.std(ab) < np.std(ah), \
        f"|z| = {z[0]:.1f}, {z[1]:.1f}, {z[2]:.1f}; T = 3: diferencia {d:.1e}; desviaciones A-B {np.std(ab):.4f} < A-H {np.std(ah):.4f}"


_F_MOD = Fuente(2083, "163", 184, "The simplest dynamic model is the ﬁrst order auto-regressive model", "el modelo dinámico con efecto individual")
_F_NIC = Fuente(2083, "165", 186, "so that the bias is negative", "el sesgo del intra")

MODELO = Modelo(
    id="r25", nivel=8, nombre="Panel dinámico: el sesgo de Nickell y Arellano-Bond",
    xlabel="Persistencia verdadera ($\\rho$)", ylabel="Límite del estimador de $\\rho$",
    parametros=[
        Parametro("rho", _P0["rho"], 0.0, 0.95, 0.05, "Persistencia ρ", grupo="proceso generador", unidad="—",
                  definicion="parte del valor pasado que pasa al presente: lo que se quiere estimar"),
        Parametro("rel", _P0["rel"], 0.0, 3.0, 0.1, "Efecto individual σ_η/σ_ν", grupo="proceso generador", unidad="veces σ_ν",
                  definicion="dispersión de lo propio y fijo de cada individuo frente a la del error de cada periodo"),
        Parametro("T", _P0["T"], 4, 12, 1, "Periodos T", grupo="muestra", unidad="periodos", definicion="observaciones de cada individuo; con rezago quedan T − 1"),
        Parametro("N", _P0["N"], 40, 500, 10, "Individuos N", grupo="muestra", unidad="individuos", definicion="individuos del panel"),
        Parametro("rez", _P0["rez"], 1, 10, 1, "Rezagos usados como instrumentos", grupo="estimación", unidad="rezagos como máximo",
                  definicion="cuántos niveles atrasados usa Arellano-Bond en cada ecuación; si hay menos, los usa todos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si lo de hoy depende de lo de ayer y cada individuo tiene algo propio que no se ve, ¿por qué fallan a la vez MCO y los "
                 "efectos fijos, y qué se puede usar en su lugar?",
        contexto="Balestra y Nerlove (1966) abrieron el estudio de los paneles dinámicos. Nickell (1981) calculó el sesgo de los efectos fijos "
                 "con pocos periodos; Anderson y Hsiao (1982) propusieron instrumentos y Arellano y Bond (1991), usarlos todos.",
        autores="Nickell (1981); Anderson y Hsiao (1982); Arellano y Bond (1991); exposición de Croissant y Millo, y de Baltagi.",
        supuestos=["Los errores no se relacionan entre sí ni con el efecto individual.", "El proceso empezó hace mucho: es estacionario (|ρ| < 1).",
                   "Panel completo, sin otros regresores; errores normales y homocedásticos.", "Arellano-Bond de un paso."],
        variables=[("\\hat\\rho", "estimadores: MCO, intra, Anderson-Hsiao y Arellano-Bond — endógenos"),
                   ("\\rho, \\sigma_\\eta/\\sigma_\\nu", "proceso generador — exógenos"), ("N, T, rezagos", "muestra e instrumentos — exógenos")],
        ecuaciones=[
            Ecuacion("y_{nt} = \\rho\\,y_{n(t-1)} + \\eta_n + \\nu_{nt}", "modelo dinámico", "el rezago y el efecto individual son dos fuentes de persistencia",
                     _F_MOD, "s. n.", relacion="literal"),
            Ecuacion("\\mathrm{plim}\\,\\hat\\rho_{MCO} = \\rho + \\frac{(1-\\rho^2)\\,\\sigma_\\eta^2}{(1+\\rho)\\,\\sigma_\\eta^2 + (1-\\rho)\\,\\sigma_\\nu^2}", "MCO se pasa",
                     "el rezago se relaciona con el efecto individual y se lleva parte de él",
                     Fuente(2083, "164", 185, "estimator converges then to"), "s. n.", relacion="literal"),
            Ecuacion("\\mathrm{plim}\\,\\hat\\rho_{intra} = \\rho - \\frac{1+\\rho}{T-1}\\;\\frac{1 - \\frac{1}{T}\\frac{1-\\rho^T}{1-\\rho}}"
                     "{1 - \\frac{2\\rho}{(1-\\rho)(T-1)}\\left(1 - \\frac{1-\\rho^T}{T(1-\\rho)}\\right)}", "sesgo de Nickell",
                     "al quitar la media, el rezago queda relacionado con el error medio; se diluye con T", _F_NIC, "s. n.", relacion="literal",
                     notacion="T es aquí el número de periodos con rezago (T − 1 del panel)"),
            Ecuacion("\\Delta y_{nt} = \\rho\\,\\Delta y_{n(t-1)} + \\Delta\\nu_{nt}, \\quad E(y_{ns}\\,\\Delta\\nu_{nt}) = 0, \\; s \\le t-2", "en diferencias, con instrumentos",
                     "el efecto individual desaparece y los niveles de dos o más periodos atrás no se relacionan con el error",
                     Fuente(425, "137", 151, "One can continue in this fashion, adding an extra valid"), "(8.4)", relacion="algebra",
                     pasos="(8.4), impresa al pie de la p. 136, escrita con diferencias; el conjunto de instrumentos válidos (y_i1, …, y_i,T−2) que la obra da periodo a periodo, en una sola condición",
                     notacion="δ → ρ; i → n"),
            Ecuacion("\\hat\\rho = [\\Delta X'L\\,(L'HL)^{-1}L'\\Delta X]^{-1}\\,\\Delta X'L\\,(L'HL)^{-1}L'\\Delta y", "Arellano-Bond de un paso",
                     "combina todos los instrumentos con el peso que corresponde a errores en diferencias",
                     Fuente(2083, "170", 191, "The generalized moments estimator and its variance can be expressed more compactly"), "(7.13)", relacion="literal"),
            Ecuacion("\\mathrm{plim}\\,\\hat\\pi = (\\rho - 1)\\,\\frac{k}{\\sigma_\\eta^2/\\sigma_\\nu^2 + k}, \\quad k = \\frac{(1-\\rho)^2}{1-\\rho^2}", "instrumentos débiles",
                     "primera etapa con tres periodos: cerca de cero, el instrumento casi no informa",
                     Fuente(2083, "174", 195, "Supposing that the process began many periods ago, one can calculate the limit"), "(7.19)", relacion="literal"),
        ],
        derivacion=["E(\\eta_n\\,y_{n(t-1)}) = \\frac{\\sigma_\\eta^2}{1-\\rho}, \\quad E(y_{nt}^2) = \\frac{\\sigma_\\eta^2}{(1-\\rho)^2} + \\frac{\\sigma_\\nu^2}{1-\\rho^2}",
                    "\\mathrm{plim}\\,\\hat\\rho_{MCO} = \\rho + \\frac{\\sigma_\\eta^2/(1-\\rho)}{\\sigma_\\eta^2/(1-\\rho)^2 + \\sigma_\\nu^2/(1-\\rho^2)}",
                    "\\Delta y_{nt} = \\rho\\,\\Delta y_{n(t-1)} + \\Delta\\nu_{nt}, \\quad \\Delta\\nu_{nt} = \\nu_{nt} - \\nu_{n(t-1)}",
                    "E(\\Delta y_{n(t-1)}\\,\\Delta\\nu_{nt}) \\ne 0, \\quad E(y_{n(t-2)}\\,\\Delta\\nu_{nt}) = 0",
                    "J = 1 + 2 + \\ldots + (T-2) = \\frac{(T-1)(T-2)}{2}"],
        intuicion="MCO confunde dos clases de persistencia: que el pasado influya y que cada quien sea como es. Quitar la media de cada "
                  "individuo elimina lo segundo, pero esa media contiene los errores de todos los periodos, también los que ya están en el "
                  "rezago. La salida es diferenciar y usar como instrumento un nivel bastante antiguo.",
        equilibrio="El verdadero ρ queda entre el intra y MCO: si un estimador consistente cae fuera de esa franja, algo falla.",
        limitaciones=["Con ρ cerca de uno o efectos individuales grandes los instrumentos son débiles: Arellano-Bond se dispersa y se sesga hacia abajo.",
                      "Con muchos instrumentos para pocos individuos, Arellano-Bond se parece al estimador que quería evitar.",
                      "Si los errores están autocorrelacionados, los instrumentos dejan de valer.",
                      "El estimador de sistema, que añade las ecuaciones en niveles, no está simulado.",
                      "N = 100, T = 7 y ρ = 0,4 son de los experimentos que cita la obra; σ_η/σ_ν = 1 es ilustrativa."],
        evolucion="Es el panel de r23 con la dependiente rezagada; los instrumentos débiles son los de r17 y el estimador, el MGM de r18.",
        fuentes=[_F_MOD, _F_NIC, Fuente(425, "141", 155, "a simple", "el diseño N = 100 y T = 7 del experimento de Arellano y Bond"),
                 Fuente(425, "142", 156, "statistic is 5.12", "la Sargan publicada con T = 5 y ρ = 0,4"),
                 Fuente(425, "136", 150, "20% of the true value of the coefﬁcient of interest", "el sesgo del intra con T = 30")],
        graficos=[FuenteGrafica("deriva", _F_NIC,
                                "s. n.", "la persistencia verdadera en el horizontal y el límite de cada estimador en el vertical",
                                "las dos fórmulas de los límites de MCO y del intra como función de ρ, y la diagonal, límite de los estimadores con "
                                "instrumentos; los puntos son medianas simuladas con N finito", busqueda=[2083, 425, 1203, 726, 955])],
    ),
    escenarios=[
        Escenario("sin_efecto", "no hay efecto individual (σ_η = 0)", {"rel": 0.0},
                  "MCO deja de estar sesgado: lo que lo desviaba era el efecto individual. El intra sigue sesgado, porque su problema es la media que resta.",
                  cadena=["σ_η = 0", "el rezago no se relaciona con el error", "MCO → ρ", "el intra sigue por debajo"],
                  fuente=Fuente(2083, "164", 185, "In view of this expression, the")),
        Escenario("panel_largo", "doce periodos por individuo", {"T": 12.0},
                  "El sesgo del intra se reduce casi a la mitad: con más periodos, cada error pesa menos en la media. El de MCO no cambia.",
                  cadena=["↑T", "cada error pesa menos en la media", "↓ sesgo del intra", "MCO igual"],
                  fuente=Fuente(2083, "165", 186, "This bias cannot therefore be ignored in the case of micro-panels, where")),
        Escenario("casi_raiz_unitaria", "persistencia muy alta (ρ = 0,9)", {"rho": 0.9},
                  "El nivel pasado casi no predice el cambio: los instrumentos son débiles. Arellano-Bond se dispersa y cae muy por debajo de 0,9.",
                  cadena=["ρ → 1", "primera etapa → 0", "instrumentos débiles", "Arellano-Bond disperso y sesgado"],
                  fuente=Fuente(2083, "174", 195, "The instruments are therefore weak, and the quality of the second step")),
        Escenario("efecto_enorme", "el efecto individual triplica al error (σ_η = 3σ_ν)", {"rel": 3.0},
                  "El nivel de cada individuo refleja casi solo lo propio y fijo, que no dice nada de sus cambios: los instrumentos también son débiles.",
                  cadena=["↑σ_η", "primera etapa → 0", "↑ dispersión de los instrumentales", "MCO → 1"],
                  fuente=Fuente(2083, "174", 195, "The instruments will be equally weak if the variance of the individual")),
        Escenario("demasiados_instrumentos", "cuarenta individuos y doce periodos: 55 instrumentos", {"N": 40.0, "T": 12.0},
                  "Los instrumentos crecen con el cuadrado de los periodos. Con más instrumentos que individuos la primera etapa ajusta de más y el sesgo vuelve.",
                  cadena=["↑T, ↓N", "J = 55 > N", "la primera etapa ajusta de más", "Arellano-Bond cae hacia el intra"],
                  fuente=Fuente(2083, "172", 193, "The bigger the number of instruments J, the better the ﬁrst")),
    ],
    verificaciones=[
        Verificacion("límites contra la covarianza exacta", _v_limites_exactos),
        Verificacion("sesgos publicados", _v_publicados),
        Verificacion("por S = matrices del panel", _v_matrices),
        Verificacion("Sargan publicada (T = 5, ρ = 0,4)", _v_sargan),
        Verificacion("consistencia y eficiencia", _v_consistencia),
    ],
)
