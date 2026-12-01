"""Simulación Monte Carlo de fotones y electrones secundarios.

El generador de números aleatorios (rng) se recibe como argumento
para que los resultados sean reproducibles con una semilla fija.
"""
import numpy as np
import pandas as pd

from modelo import (intensidad, mu_en_energia, prob_fotoelectrica,
                    rango_electron_cm)


def monte_carlo(d, mu, E, Lx, N, rng):
    """Simula N fotones de energía E (keV) sobre un material de espesor Lx (cm).

    d  : dict del material (rho, Ex, Eb, ...)
    mu : coeficiente lineal de atenuación (cm^-1) a la energía E
    """
    # Profundidad de la primera interacción: x = -ln(u)/mu
    prof = -np.log(rng.random(N)) / mu
    inter = prof < Lx                      # fotones que interactúan dentro del material
    n = int(inter.sum())
    prof_i = prof[inter]

    # Tipo de interacción
    p_pe = prob_fotoelectrica(E, d["Ex"])
    es_pe = rng.random(n) < p_pe

    T_e = np.empty(n)
    T_e[es_pe] = E - d["Eb"]               # fotoeléctrico

    nc = int((~es_pe).sum())               # Compton
    cos_t = rng.uniform(-1, 1, nc)
    alpha = E / 511.0
    E_disp = E / (1 + alpha * (1 - cos_t))
    T_e[~es_pe] = E - E_disp

    return {
        "T_mc": 1 - inter.mean(),
        "n_trans": N - n,
        "prof": prof_i,
        "T_e": T_e,
        "alcance": rango_electron_cm(T_e, d["rho"]),
        "p_pe": p_pe,
        "n_int": n,
        "N": N,
    }


def validar(datos, energias, E, N, rng):
    """Compara Monte Carlo con Beer-Lambert para cada material a la energía E.

    Incertidumbre estadística:
      sigma_N = sqrt(N_trans)                    (conteo de fotones transmitidos)
      sigma_T = sqrt(N_trans) / N                (equivale a sigma_R = sqrt(N)/t con t -> N fotones emitidos)
      sigma_binom = sqrt(T(1-T)/N)               (valor exacto binomial, usado para la desviación)
    """
    filas = []
    for m, d in datos.items():
        Lx = d["esp_mc"]
        mu = mu_en_energia(d, energias, E)
        r = monte_carlo(d, mu, E, Lx, N, rng)
        T_teo = float(intensidad(1.0, mu, Lx))
        sigma_N = np.sqrt(r["n_trans"])
        sigma_T = sigma_N / N
        sigma_b = np.sqrt(T_teo * (1 - T_teo) / N)
        filas.append([
            m, Lx, T_teo, r["T_mc"], r["n_trans"], sigma_N, sigma_T, sigma_b,
            (r["T_mc"] - T_teo) / sigma_b,
            r["alcance"].mean() * 10, r["T_e"].mean(),
        ])
    columnas = ["Material", "Espesor (cm)", "Transmitancia teórica",
                "Transmitancia Monte Carlo", "N transmitidos", "σ_N = √N",
                "σ_T = √N/N_fotones", "σ binomial", "Desviación (σ)",
                "Alcance medio (mm)", "Energía media electrón (keV)"]
    return pd.DataFrame(filas, columns=columnas)


def convergencia(mu, Lx, lista_N, repeticiones, rng):
    """Error |T_mc - T_teo| promedio en función del número de fotones N."""
    T_teo = float(intensidad(1.0, mu, Lx))
    filas = []
    for N in lista_N:
        N = int(N)
        errores = []
        for _ in range(int(repeticiones)):
            prof = -np.log(rng.random(N)) / mu
            T_mc = (prof >= Lx).mean()
            errores.append(abs(T_mc - T_teo))
        sigma_esp = np.sqrt(T_teo * (1 - T_teo) / N)
        filas.append([N, T_teo, np.mean(errores), np.std(errores), sigma_esp])
    return pd.DataFrame(filas, columns=["N", "T teórica", "Error medio |ΔT|",
                                        "Desv. estándar del error", "σ binomial esperada"])
