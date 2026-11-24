"""simuladores/macro/modelos/nivel_03/m17_ciclo_economico.py — ciclo económico como impulso-propagación (nivel 3).

La brecha (ln Y − ln Y*) regresa a su tendencia y recibe shocks aleatorios (Romer, 377, ec. 4.54, con ρ = 1 + b):
  brecha_t = ρ·brecha_{t−1} + ε_t ,   ε_t ~ N(0, σ²)
Propiedades teóricas verificables: sd(brecha) = σ/√(1−ρ²), autocorr(1) = ρ.
La semilla es un PARÁMETRO: misma semilla → misma historia (reproducible).

Procedencia: Romer (377, ec. 4.54) y los momentos del AR(1) de Wooldridge
(1204, ecs. 11.3 y 11.4); las citas están en Ficha.fuentes.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _simular(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    rng = np.random.default_rng(int(round(p["semilla"])))
    eps = rng.normal(0.0, p["sigma"], T + 1)
    brecha = np.zeros(T + 1)
    for t in range(1, T + 1):
        brecha[t] = p["rho"] * brecha[t - 1] + eps[t]
    t = np.arange(T + 1)
    Ypot = p["Y0"] * np.exp(p["g_pot"] / 100 * t)            # ln Y* = α + β·t
    return t, Ypot, Ypot * np.exp(brecha / 100), brecha


def _curvas(p):
    t, Ypot, Y, brecha = _simular(p)
    sd_teo = p["sigma"] / np.sqrt(1 - p["rho"] ** 2)
    recesiones = int(np.sum((brecha[1:] < 0) & (brecha[:-1] >= 0)))
    return {"lineas": {"PIB potencial $Y^*$": (t, Ypot, config.GRIS),
                       "PIB observado $Y$ (shocks AR(1))": (t, Y, config.AZUL2)},
            "anotacion": (f"$\\rho = {p['rho']:.2f}$,  $\\sigma = {p['sigma']:.2f}$,  "
                          f"semilla $= {int(p['semilla'])}$\n"
                          f"sd teórica $= \\sigma/\\sqrt{{1-\\rho^2}} = {sd_teo:.2f}\\%$\n"
                          f"episodios recesivos en la muestra: {recesiones}")}


def _resultados(p):
    _, _, _, brecha = _simular(p)
    sd_teo = p["sigma"] / np.sqrt(1 - p["rho"] ** 2)
    en_recesion = brecha < 0
    rachas, actual = [], 0
    for r in en_recesion:
        actual = actual + 1 if r else 0
        if actual:
            rachas.append(actual)
    return {"sd teórica de la brecha (%)": sd_teo,
            "sd simulada (%)": float(np.std(brecha)),
            "autocorrelación(1) simulada": float(np.corrcoef(brecha[:-1], brecha[1:])[0, 1]),
            "% de períodos en brecha negativa": 100 * float(np.mean(en_recesion)),
            "racha recesiva más larga": float(max(rachas) if rachas else 0)}


def _ecuaciones_calibradas(p):
    sd = p["sigma"] / np.sqrt(1 - p["rho"] ** 2)
    return [f"$b_t = {p['rho']:.2f}\\,b_{{t-1}} + \\varepsilon_t, \\quad \\varepsilon_t \\sim N(0,\\,{p['sigma']:.2f}^2)$",
            f"$sd(b) = {p['sigma']:.2f}/\\sqrt{{1-{p['rho']:.2f}^2}} = {sd:.2f}$",
            f"$corr(b_t, b_{{t-1}}) = {p['rho']:.2f}$"]


_P0 = {"rho": 0.7, "sigma": 1.5, "T": 40.0, "semilla": 42.0, "g_pot": 3.0, "Y0": 100.0}


def _v_reproducible():
    _, _, Y1, _ = _simular(_P0)
    _, _, Y2, _ = _simular(_P0)
    return bool(np.all(Y1 == Y2)), "misma semilla → la misma historia, siempre (reproducibilidad)"


def _v_momentos():
    _, _, _, brecha = _simular(_P0, T=20000)
    sd_teo = _P0["sigma"] / np.sqrt(1 - _P0["rho"] ** 2)
    sd_sim = float(np.std(brecha))
    ac1 = float(np.corrcoef(brecha[:-1], brecha[1:])[0, 1])
    ok = abs(sd_sim - sd_teo) / sd_teo < 0.03 and abs(ac1 - _P0["rho"]) < 0.02
    return ok, (f"con T=20000: sd simulada {sd_sim:.2f} ≈ teórica {sd_teo:.2f}; "
                f"autocorr {ac1:.3f} ≈ ρ={_P0['rho']}")


def _v_estacionario():
    _, _, _, brecha = _simular(_P0, T=20000)
    sd_teo = _P0["sigma"] / np.sqrt(1 - _P0["rho"] ** 2)
    return bool(np.max(np.abs(brecha)) < 8 * sd_teo), ("|ρ|<1 → proceso estacionario: en 20000 períodos "
                                                       "la brecha no pasa de ±8 sd")


MODELO = Modelo(
    id="m17", nivel=3,
    nombre="Ciclo económico (impulso-propagación)",
    xlabel="Período $t$", ylabel="PIB (índice, $Y_0=100$)",
    parametros=[
        Parametro("rho", _P0["rho"], 0.0, 0.95, 0.05, "Persistencia ρ (propagación)", grupo="propagación",
                  definicion="fracción de la brecha que pasa al período siguiente"),
        Parametro("sigma", _P0["sigma"], 0.3, 4.0, 0.1, "Volatilidad de shocks σ (impulso)",
                  grupo="impulso", unidad="pp",
                  definicion="desviación estándar del choque de cada período"),
        Parametro("semilla", _P0["semilla"], 1, 999, 1, "Semilla (reproducibilidad)", grupo="simulación",
                  definicion="fija la historia de choques que se sortea"),
        Parametro("T", _P0["T"], 20, 120, 5, "Períodos simulados", grupo="simulación", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
        Parametro("g_pot", _P0["g_pot"], 0.0, 6.0, 0.25, "Crecimiento potencial (%)", grupo="tendencia", unidad="%",
                  definicion="crecimiento del producto potencial por período"),
        Parametro("Y0", _P0["Y0"], 50, 200, 10, "PIB inicial (índice)", grupo="tendencia", unidad="índice",
                  definicion="producto potencial en el período 0"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Pueden shocks aleatorios sin ningún ciclo dentro generar los ciclos que vemos?",
        contexto=("¿Por qué hay ciclos? La economía es sacudida constantemente por "
                  "perturbaciones, y cada una produce efectos dinámicos en la producción "
                  "(Blanchard, 1093, p. 200): impulsos aleatorios más una estructura que "
                  "los propaga con inercia dan fluctuaciones recurrentes sin reloj interno. "
                  "Los modelos del ciclo del nivel 8 (RBC, nuevo keynesiano) siguen ese "
                  "esquema."),
        autores=("La distinción entre impulso y propagación viene de Frisch (1933) y la idea de "
                 "sumar fuerzas aleatorias, de Slutsky (Snowdon y Vane, 336, pp. 223 y 209); "
                 "el regreso a la tendencia es el de Romer (377) y los momentos del AR(1), los "
                 "de Wooldridge (1204)."),
        supuestos=[
            "Los shocks ε son exógenos, imprevisibles y sin estructura (ruido blanco): TODO el patrón visible viene de la propagación ρ.",
            "Propagación lineal y constante (un solo ρ resume mercados, políticas y expectativas).",
            "La tendencia Y* es independiente del ciclo (sin histéresis, igual que m16).",
        ],
        ecuaciones=[
            Ecuacion("\\text{brecha}_t = \\rho\\,\\text{brecha}_{t-1} + \\varepsilon_t", "AR(1)",
                     "ρ es la memoria de la economía: contratos, inventarios, hábitos. Con ρ=0 no habría ciclos, "
                     "solo ruido; con ρ→1 los shocks serían casi permanentes.",
                     fuente=Fuente(377, "207", 229, "es la diferencia entre el logaritmo de la producción",
                                   "Δln y = a + b{ln y(−1) − [α + β(t − 1)]} + ε"), numero="(4.54)",
                     relacion="algebra",
                     pasos="en (4.54) con a = β se resta β a los dos lados: ln yt − (α + βt) = (1 + b){ln yt−1 − [α "
                           "+ β(t − 1)]} + εt, y ρ = 1 + b",
                     notacion="ln y − [α + βt] → brecha; 1 + b → ρ"),
            Ecuacion("sd(\\text{brecha}) = \\frac{\\sigma}{\\sqrt{1-\\rho^2}}", "volatilidad del ciclo",
                     "la propagación AMPLIFICA los shocks: con ρ=0.7 la sd de la brecha es 40% mayor que "
                     "la de sus impulsos.",
                     fuente=Fuente(1204, "380", 401, "it is useful to assume that the process is covariance stationary",
                                   "Var(y) = σe²/(1 − ρ²)"), numero="11.3",
                     relacion="algebra", pasos="raíz cuadrada de (11.3), σy² = σe²/(1 − ρ1²)",
                     notacion="y → brecha; ρ1 → ρ; σe → σ"),
            Ecuacion("corr(\\text{brecha}_t, \\text{brecha}_{t-1}) = \\rho", "persistencia",
                     "la firma estadística del ciclo: momentos verificables contra la simulación.",
                     fuente=Fuente(1204, "381", 402, "is the correlation coefficient between any two adja",
                                   "Corr(yt, yt+1) = ρ"), numero="11.4",
                     relacion="literal",
                     notacion="y → brecha; ρ1 → ρ; (11.4) con h = 1"),
        ],
        intuicion=("El ciclo no necesita causa cíclica: basta mala suerte con memoria. "
                   "Dos perillas separan mundos: σ (cuán fuerte golpea la suerte) y ρ "
                   "(cuánto dura el golpe). La política estabilizadora, vista así, es "
                   "una disputa por ρ — amortiguar la propagación — más que por los "
                   "impulsos, que nadie controla."),
        equilibrio=("Con |ρ|<1 el proceso es ESTACIONARIO: la brecha fluctúa "
                    "alrededor de 0 con varianza constante (la simulación parte de brecha 0 "
                    "y la alcanza en pocos períodos). No hay equilibrio puntual "
                    "sino una distribución de equilibrio — el primer encuentro del "
                    "currículo con esa idea."),
        limitaciones=[
            "ρ y σ son cajas negras: no dicen QUÉ propaga (inventarios, crédito, rigideces) ni QUÉ golpea (tecnología, política, exterior) — eso lo disputan RBC (m57) y los nuevos keynesianos.",
            "Shocks normales, independientes y de varianza constante: no hay crisis financieras (nivel 10) ni volatilidad que cambie en el tiempo.",
            "Simetría: sube y baja igual; el modelo no distingue recesiones abruptas de expansiones lentas.",
        ],
        evolucion=("Es el esqueleto estadístico sobre el que el nivel 8 pondrá economía: "
                   "los RBC (m57) microfundamentan ρ con decisiones intertemporales y "
                   "leen ε como shocks de productividad; m18-m19 tipifican los impulsos "
                   "(demanda vs oferta); y m98 estima la brecha peruana con el PBI del "
                   "BCRP."),
        procedencia=("Romer (377, ec. 4.54) y Wooldridge (1204, ecs. 11.3 y 11.4); calibración "
                     "ilustrativa"),
        variables=[
            ("brecha, Y", "desviación del potencial y producto — endógenas"),
            ("ε", "choque normal de media cero — exógena"),
            ("ρ, σ", "persistencia y volatilidad — parámetros"),
        ],
        derivacion=[
            "b_t = \\rho\\,b_{t-1} + \\varepsilon_t = \\sum_{j=0}^{\\infty} \\rho^j\\,\\varepsilon_{t-j}",
            "Var(b) = \\sigma^2 \\sum_j \\rho^{2j} = \\frac{\\sigma^2}{1-\\rho^2}",
            "Cov(b_t, b_{t-1}) = \\rho\\,Var(b) \\;\\Rightarrow\\; corr = \\rho",
        ],
        fuentes=[Fuente(1093, "200", 233, "Cada perturbación produce efectos dinámicos en la producción y en sus componentes",
                        "perturbaciones y mecanismos de propagación"),
                 Fuente(377, "207", 229, "la diferencia entre el logaritmo de la producción",
                        "la desviación de la tendencia, que regresa a cero, con perturbación de media cero")],
        graficos=[FuenteGrafica("deriva", Fuente(377, "207", 229, "es la diferencia entre el logaritmo de la producción",
                                "Δln y = a + b{ln y(−1) − [α + β(t − 1)]} + ε"),
                                "(4.54)",
                                ejes="tiempo en abscisas; producción y tendencia en ordenadas",
                                como="La tendencia y la producción que sale de (4.54) con una perturbación cada "
                                     "período. La FIGURA 1-7 de 746 (p. 14) dibuja una oscilación estilizada "
                                     "alrededor de la tendencia: se toma la idea, no la curva.",
                                busqueda=[746, 336, 377, 378])],
    ),
    escenarios=[
        Escenario("shocks_persistentes", "economía con mucha inercia (ρ = 0.9)",
                  {"rho": 0.9},
                  "la misma mala suerte dura años: la sd teórica del ciclo sube de 2.1 a 3.4 "
                  "sin tocar σ — la propagación, no el impulso, hace la diferencia.",
                  cadena=["↑ρ", "cada shock deja huella más larga",
                          "sd = σ/√(1−ρ²) crece", "ciclos amplios sin tocar σ"],
                  fuente=Fuente(1204, "380", 401, "under covariance stationarity",
                                "con ρ mayor, la varianza de (11.3) sube con la misma σe")),
        Escenario("shocks_violentos", "impulsos grandes (σ = 3)",
                  {"sigma": 3.0},
                  "con σ el doble, la sd teórica del ciclo también se duplica (2.1 → 4.2) "
                  "sin tocar la propagación.",
                  cadena=["↑σ", "impulsos mayores", "misma propagación ρ",
                          "sd de la brecha ×2"],
                  fuente=Fuente(1204, "380", 401, "under covariance stationarity",
                                "la varianza de (11.3) es proporcional a σe²")),
        Escenario("economia_estable", "poca inercia y shocks suaves (ρ=0.4, σ=0.8)",
                  {"rho": 0.4, "sigma": 0.8},
                  "ciclos apenas visibles: la sd teórica de la brecha baja de 2.1 a 0.87.",
                  cadena=["↓ρ y ↓σ", "poca memoria, golpes suaves",
                          "sd de la brecha 0.87", "ciclos apenas visibles"],
                  fuente=Fuente(1204, "380", 401, "under covariance stationarity",
                                "con ρ y σe menores, la varianza de (11.3) baja")),
        Escenario("otra_historia", "la misma economía con otra suerte (semilla 7)",
                  {"semilla": 7.0},
                  "idénticos parámetros, historia distinta: separar estructura de azar "
                  "es LA lección metodológica de este modelo.",
                  cadena=["misma estructura (ρ, σ)", "otra semilla", "otra secuencia de shocks",
                          "otra historia: separar azar de estructura"],
                  fuente=Fuente(1093, "200", 233, "La economía es sacudida constantemente por perturbaciones de la oferta agregada",
                                "otra sucesión de perturbaciones, la misma economía")),
    ],
    verificaciones=[
        Verificacion("reproducibilidad exacta por semilla", _v_reproducible),
        Verificacion("momentos simulados = teóricos (T grande)", _v_momentos),
        Verificacion("estacionariedad: la brecha vuelve a cero", _v_estacionario),
    ],
    notas="Primer modelo ESTOCÁSTICO del laboratorio: el equilibrio es una distribución, no un punto.",
)
