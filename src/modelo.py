"""Modelo físico: ley de Beer-Lambert, HVL, alcance de electrones y lectura de datos.

Este módulo solo contiene física y lectura de archivos de entrada.
No genera gráficas ni ejecuta simulaciones.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


# ----------------------------------------------------------------
# Lectura de datos de entrada
# ----------------------------------------------------------------
def _a_numero(token):
    """Convierte un texto a float si es posible; si no, lo deja como texto."""
    try:
        return float(token)
    except ValueError:
        return token


def cargar_parametros(ruta):
    """Lee datos/parametros.txt y devuelve {clave: [valores]}."""
    params = {}
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.split("#")[0].strip()
            if not linea:
                continue
            clave, *valores = linea.split()
            params[clave] = [_a_numero(v) for v in valores]
    return params


def cargar_datos(ruta, energias):
    """Lee datos/datos.txt y devuelve {material: dict con rho, mu_rho, mu, ...}."""
    datos = {}
    n = len(energias)
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.split("#")[0].strip()
            if not linea:
                continue
            t = linea.split()
            rho, xmax, ex, eb, esp_mc = map(float, t[1:6])
            mu_rho = np.array(t[6:6 + n], dtype=float)
            datos[t[0]] = dict(
                rho=rho, xmax=xmax, Ex=ex, Eb=eb, esp_mc=esp_mc,
                mu_rho=mu_rho, mu=rho * mu_rho,
            )
    return datos


# ----------------------------------------------------------------
# Ley de Beer-Lambert (ecuación de la literatura)
# ----------------------------------------------------------------
def intensidad(I0, mu, x):
    """I = I0 * exp(-mu * x)."""
    return I0 * np.exp(-mu * x)


def hvl(mu):
    """Capa hemirreductora: x1/2 = ln(2) / mu."""
    return np.log(2) / mu


def verificaciones_analiticas():
    """Casos límite de la ley de Beer-Lambert (lanza AssertionError si falla)."""
    assert np.isclose(intensidad(1.0, 0.5, 0.0), 1.0)                   # x = 0 -> sin atenuación
    assert intensidad(1.0, 0.5, 2.0) < intensidad(1.0, 0.5, 1.0)        # decrece con x
    mu = 0.693147
    assert np.isclose(intensidad(1.0, mu, np.log(2) / mu), 0.5)         # en la HVL, I/I0 = 1/2
    return True


# ----------------------------------------------------------------
# Interpolación y búsqueda de mu
# ----------------------------------------------------------------
def malla_energia(energias, n=300):
    """Malla fina de energías en escala logarítmica."""
    return np.logspace(np.log10(energias[0]), np.log10(energias[-1]), n)


def mu_suave(energias, mu_vals, e_fina):
    """Interpolación PCHIP en escala log-log de mu(E) (hipótesis: ley de potencias local)."""
    f = PchipInterpolator(np.log(energias), np.log(mu_vals))
    return np.exp(f(np.log(e_fina)))


def mu_en_energia(datos_material, energias, E):
    """Devuelve mu (cm^-1) del material para una energía tabulada E (keV)."""
    i = int(np.argmin(np.abs(energias - E)))
    if not np.isclose(energias[i], E):
        raise ValueError(f"La energía {E} keV no está tabulada: {energias}")
    return datos_material["mu"][i]


# ----------------------------------------------------------------
# Modelo simplificado de interacción y alcance del electrón (hipótesis)
# ----------------------------------------------------------------
def prob_fotoelectrica(E, Ex):
    """Probabilidad fotoeléctrica simplificada: 1 / (1 + (E/Ex)^3)."""
    return 1.0 / (1.0 + (E / Ex) ** 3)


def rango_electron_cm(T_keV, rho):
    """Alcance del electrón (cm) para energía cinética T (keV) y densidad rho (g/cm3)."""
    T = np.maximum(T_keV, 1.0) / 1000.0  # MeV
    return 0.412 * T ** (1.265 - 0.0954 * np.log(T)) / rho


# ----------------------------------------------------------------
# Tabla de atenuación
# ----------------------------------------------------------------
def tabla_atenuacion(datos, energias, espesores_ref):
    """Tabla con mu, HVL y transmitancias de referencia para cada material y energía."""
    filas = []
    for m, d in datos.items():
        for E, mr, mu in zip(energias, d["mu_rho"], d["mu"]):
            fila = [m, E, d["rho"], mr, mu, hvl(mu)]
            fila += [100 * intensidad(1.0, mu, x) for x in espesores_ref]
            filas.append(fila)
    columnas = ["Material", "Energía (keV)", "Densidad (g/cm³)",
                "μ/ρ (cm²/g)", "μ (cm⁻¹)", "HVL (cm)"]
    columnas += [f"Transmitancia {x:g} cm (%)" for x in espesores_ref]
    return pd.DataFrame(filas, columns=columnas)
