"""studio/sim_app/servicios/simbolos.py — la variable de un parámetro, separada de su nombre (sin Qt): «Arancel por unidad T»
es «Arancel por unidad» y T. Vale el símbolo que va al final, al principio («c: efecto…») o solo entre paréntesis («(α)»), o el
propio nombre del parámetro si aparece en la etiqueta; una palabra corta cualquiera («país», «cero») no."""
from __future__ import annotations

import re

_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₐₑᵢⱼₖₘₙₚₛₜₓ", "0123456789aeijkmnpstx")
_SUBS = "₀₁₂₃₄₅₆₇₈₉ₐₑᵢⱼₖₘₙₚₛₜₓ"
_GRIEGAS = "α-ωΑ-Ωϕϵ"
# una letra (con Δ, d, log… delante), y detrás subíndices, primas, asteriscos, acentos combinados o un cociente
_SIMBOLO = re.compile(rf"^(?:Δ|log₁₀ ?|ln ?|\|)?(?:[A-Za-z{_GRIEGAS}][̀-ͯ]?|[A-Za-zÁ-ú][̀-ͯ])"
                      rf"(?:[{_SUBS}0-9*'′]|_\{{?[A-Za-z0-9{_GRIEGAS}]{{1,4}}\}}?|[A-Z]|m(?=$))*\|?(?:/[A-Za-z{_GRIEGAS}][{_SUBS}0-9]*)?$")


# siglas e identificadores que no son la variable: el filtro de Hodrick y Prescott, la PPP, «(m50)», que es otro modelo
_SIGLAS = {"MCO", "PPP", "USD", "IPC", "FED", "RESET", "II", "HP", "CC", "NK", "SM", "SP", "ZLB", "ATE", "RN"}
_GRIEGO = {"rho": "ρ", "sigma": "σ", "theta": "θ", "alfa": "α", "beta": "β", "gamma": "γ", "gam": "γ", "lam": "λ", "phi": "φ", "delta": "δ",
           "eta": "η", "tau": "τ", "kappa": "κ", "mu": "μ", "nu": "ν", "omega": "ω", "psi": "ψ", "eps": "ε"}


def _de_nombre(nombre: str) -> str:
    """La variable por el nombre del parámetro en el código, si la etiqueta no la trae: p2, rho, A1."""
    m = re.match(r"^([a-z]+?)(\d?)$", nombre)
    if m and m.group(1) in _GRIEGO:
        return _GRIEGO[m.group(1)] + m.group(2)
    return nombre if re.match(r"^[A-Za-z][a-z]?\d?$", nombre) else ""


def _es_simbolo(t: str, nombre: str) -> bool:
    return bool(t) and t not in _SIGLAS and not re.search(r"m\d{2}", t) and (t == nombre and len(t) <= 3 or bool(_SIMBOLO.match(t)))


def separar(etiqueta: str, nombre: str) -> tuple[str, str]:
    """(el nombre sin la variable, la variable), o (etiqueta, la del código, o nada) si la etiqueta no trae ninguna."""
    e = (etiqueta or "").strip()
    m = re.match(r"^(\S+): (.+)$", e)
    if m and _es_simbolo(m.group(1), nombre):
        return m.group(2)[:1].upper() + m.group(2)[1:], m.group(1)
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*(.*)$", e)
    if m and _es_simbolo(m.group(2).strip(), nombre):
        return " ".join(x for x in (m.group(1), m.group(3)) if x), m.group(2).strip()
    cuerpo, cola = e, ""
    m = re.match(r"^(.*\S)\s*(\([^()]*\))$", e)
    if m:
        cuerpo, cola = m.group(1), " " + m.group(2)
    palabras = cuerpo.split(" ")
    if len(palabras) > 1 and _es_simbolo(palabras[-1], nombre):
        return " ".join(palabras[:-1]) + cola, palabras[-1]
    return e, _de_nombre(nombre)


def latex(simbolo: str) -> str:
    """El símbolo como fórmula: «x₁» → x_{1}; «α_x» → α_{x}; «Pm» → P_{m}."""
    s = re.sub(rf"[{_SUBS}]+", lambda m: "_{" + m.group(0).translate(_SUB) + "}", simbolo)
    s = re.sub(r"_([A-Za-z0-9]{2,4})(?![}\w])", r"_{\1}", s)
    s = re.sub(r"^([A-Z])([a-z0-9]{1,2})$", r"\1_{\2}", s)
    s = re.sub(rf"^([a-z{_GRIEGAS}])([0-9]{{1,2}})$", r"\1_{\2}", s)
    s = re.sub(r"^log_\{10\} ?", r"\\log_{10} ", s)
    return s.replace("′", "'").replace("ẏ", r"\dot{y}")
