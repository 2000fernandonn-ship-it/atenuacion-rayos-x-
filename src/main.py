"""Programa principal: lee datos/, ejecuta el modelo y la simulación, guarda resultados y figuras.

Uso (desde la carpeta Proyecto/ o desde cualquier otra):
    python src/main.py
"""
from pathlib import Path

import numpy as np

import graficas
import modelo
import simulacion

BASE = Path(__file__).resolve().parent.parent
DATOS = BASE / "datos"
RESULTADOS = BASE / "resultados"
FIGURAS = BASE / "figuras"


def main():
    RESULTADOS.mkdir(exist_ok=True)
    FIGURAS.mkdir(exist_ok=True)

    # ---------------- Entrada ----------------
    p = modelo.cargar_parametros(DATOS / "parametros.txt")
    energias = np.array(p["energias_keV"])
    datos = modelo.cargar_datos(DATOS / "datos.txt", energias)
    N = int(p["n_fotones"][0])
    E_val = p["energia_validacion_keV"][0]

    # ---------------- Parte 1: Beer-Lambert ----------------
    modelo.verificaciones_analiticas()
    print("Verificaciones analíticas: OK")

    tabla = modelo.tabla_atenuacion(datos, energias, p["espesores_ref_cm"])
    tabla.to_csv(RESULTADOS / "resultados_atenuacion.csv", index=False, encoding="utf-8-sig")
    print("\nTABLA DE ATENUACIÓN\n", tabla.round(4).to_string(index=False))

    e_fina = modelo.malla_energia(energias)
    graficas.figura_01(datos, energias, FIGURAS)
    graficas.figura_02(datos, energias, e_fina, FIGURAS)
    graficas.figura_03(datos, energias, e_fina, FIGURAS)

    # ---------------- Parte 2: Monte Carlo ----------------
    # Un único generador con semilla fija; el orden de las llamadas se mantiene
    # (validación -> histogramas) para que los resultados sean reproducibles.
    rng = np.random.default_rng(int(p["semilla"][0]))

    val = simulacion.validar(datos, energias, E_val, N, rng)
    val.to_csv(RESULTADOS / "resultados.csv", index=False, encoding="utf-8-sig")
    (DATOS / "resultados.txt").write_text(val.round(5).to_string(index=False), encoding="utf-8")
    print(f"\nVALIDACIÓN MONTE CARLO ({E_val:.0f} keV, N = {N:,})\n", val.round(4).to_string(index=False))

    graficas.figura_04(val, E_val, FIGURAS)
    graficas.figura_05(val, E_val, FIGURAS)

    E_hist = p["hist_energia_keV"][0]
    casos = []
    for m, Lx in zip(p["hist_materiales"], p["hist_espesores_cm"]):
        mu = modelo.mu_en_energia(datos[m], energias, E_hist)
        r = simulacion.monte_carlo(datos[m], mu, E_hist, Lx, N, rng)
        casos.append((m, Lx, r))
        print(f"\n{m} a {E_hist:.0f} keV: interacciones {r['n_int']}/{r['N']}, "
              f"P fotoeléctrica {r['p_pe']:.3f}, E media e⁻ {r['T_e'].mean():.2f} keV, "
              f"alcance medio {r['alcance'].mean() * 10:.3f} mm")
    graficas.figura_06(casos, E_hist, FIGURAS)

    # ---------------- Convergencia (generador independiente) ----------------
    m_conv = p["conv_material"][0]
    Lx_conv = p["conv_espesor_cm"][0]
    mu_conv = modelo.mu_en_energia(datos[m_conv], energias, E_val)
    rng_conv = np.random.default_rng(int(p["semilla_conv"][0]))
    conv = simulacion.convergencia(mu_conv, Lx_conv, p["conv_N"], p["conv_repeticiones"][0], rng_conv)
    conv.to_csv(RESULTADOS / "convergencia.csv", index=False, encoding="utf-8-sig")
    graficas.figura_07(conv, m_conv, Lx_conv, E_val, FIGURAS)

    print("\nListo. Resultados en 'resultados/' y figuras en 'figuras/'.")


if __name__ == "__main__":
    main()
