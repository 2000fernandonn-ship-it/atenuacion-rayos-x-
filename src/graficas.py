"""Generación de figuras (PNG a 300 dpi y PDF vectorial)."""
import matplotlib
matplotlib.use("Agg")  # no requiere pantalla
import matplotlib.pyplot as plt
import numpy as np

from modelo import intensidad, hvl, mu_suave

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 10})


def guardar(fig, carpeta, nombre):
    """Guarda la figura en PNG y PDF con el mismo nombre."""
    fig.savefig(f"{carpeta}/{nombre}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{carpeta}/{nombre}.pdf", bbox_inches="tight")
    plt.close(fig)


def figura_01(datos, energias, carpeta):
    """Transmitancia vs espesor (Beer-Lambert)."""
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    axs = axs.ravel()
    for ax, (m, d) in zip(axs, datos.items()):
        x = np.linspace(0, d["xmax"], 300)
        for E, mu in zip(energias, d["mu"]):
            ax.plot(x, intensidad(1, mu, x), label=f"{E:.0f} keV", linewidth=2)
        ax.set_title(f"{m} (ρ = {d['rho']} g/cm³)")
        ax.set_xlabel("Espesor x (cm)")
        ax.set_ylabel("I/I₀")
        ax.grid(alpha=0.3)
        ax.legend()
    axs[-1].axis("off")
    fig.suptitle("Fig. 1. Transmitancia en función del espesor (Beer-Lambert)", fontsize=14)
    fig.tight_layout()
    guardar(fig, carpeta, "figura_01")


def figura_02(datos, energias, e_fina, carpeta):
    """Coeficiente lineal de atenuación vs energía."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for m, d in datos.items():
        linea, = ax.plot(e_fina, mu_suave(energias, d["mu"], e_fina), linewidth=2, label=m)
        ax.plot(energias, d["mu"], "o", markersize=7, color=linea.get_color())
    ax.set_yscale("log")
    ax.set_xlabel("Energía (keV)")
    ax.set_ylabel("μ (cm⁻¹)")
    ax.set_title("Fig. 2. Coeficiente lineal de atenuación vs energía")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    guardar(fig, carpeta, "figura_02")


def figura_03(datos, energias, e_fina, carpeta):
    """Capa hemirreductora vs energía."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for m, d in datos.items():
        linea, = ax.plot(e_fina, hvl(mu_suave(energias, d["mu"], e_fina)), linewidth=2, label=m)
        ax.plot(energias, hvl(d["mu"]), "o", markersize=6, color=linea.get_color())
    ax.set_yscale("log")
    ax.set_xticks(energias)
    ax.set_xlabel("Energía del fotón (keV)")
    ax.set_ylabel("Capa hemirreductora HVL (cm)")
    ax.set_title("Fig. 3. Capa hemirreductora en función de la energía")
    ax.grid(alpha=0.3, which="both")
    ax.legend(ncol=3)
    fig.tight_layout()
    guardar(fig, carpeta, "figura_03")


def figura_04(val, E, carpeta):
    """Validación: Monte Carlo vs Beer-Lambert, con barras de error √N/N."""
    mats = val["Material"].tolist()
    xpos = np.arange(len(mats))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(xpos - w / 2, val["Transmitancia teórica"], w, label="Beer-Lambert", color="#1f5fa8")
    ax.bar(xpos + w / 2, val["Transmitancia Monte Carlo"], w, yerr=val["σ_T = √N/N_fotones"],
           capsize=4, label="Monte Carlo (± √N/N)", color="#e5a30f")
    ymax = max(val["Transmitancia teórica"].max(), val["Transmitancia Monte Carlo"].max())
    ax.set_ylim(0, ymax * 1.18)
    for i, desv in enumerate(val["Desviación (σ)"]):
        top = max(val["Transmitancia teórica"][i], val["Transmitancia Monte Carlo"][i])
        ax.text(xpos[i], top + ymax * 0.03, f"{desv:+.2f}σ", ha="center", fontsize=9)
    ax.set_xticks(xpos)
    ax.set_xticklabels(mats)
    ax.set_ylabel("Transmitancia I/I₀")
    ax.set_title(f"Fig. 4. Validación Monte Carlo vs modelo analítico ({E:.0f} keV)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    guardar(fig, carpeta, "figura_04")


def figura_05(val, E, carpeta):
    """Alcance medio de electrones secundarios."""
    colores = ["#1f77b4", "#d95f02", "#00a077", "#cc79a7", "#4d4d4d"]
    alcance = val["Alcance medio (mm)"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 6))
    barras = ax.bar(val["Material"], alcance, color=colores[:len(alcance)])
    for b, v in zip(barras, alcance):
        ax.text(b.get_x() + b.get_width() / 2, v + alcance.max() * 0.01,
                f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("Alcance medio (mm)")
    ax.set_title(f"Fig. 5. Alcance medio de electrones secundarios ({E:.0f} keV)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    guardar(fig, carpeta, "figura_05")


def figura_06(resultados, energia, carpeta):
    """Histogramas Monte Carlo. resultados: lista de (material, espesor, dict de monte_carlo)."""
    fig, axs = plt.subplots(2, len(resultados), figsize=(7 * len(resultados), 9))
    for j, (m, Lx, r) in enumerate(resultados):
        axs[0, j].hist(r["prof"], bins=50, color="tab:blue", alpha=0.8, edgecolor="black")
        axs[0, j].set_title(f"{m}: profundidad de interacción ({energia:.0f} keV)")
        axs[0, j].set_xlabel("Profundidad (cm)")
        axs[0, j].set_ylabel("Número de fotones")
        axs[0, j].grid(alpha=0.3)
        axs[1, j].hist(r["T_e"], bins=50, color="tab:red", alpha=0.8, edgecolor="black")
        axs[1, j].set_title(f"{m}: energía cinética de electrones")
        axs[1, j].set_xlabel("Energía cinética (keV)")
        axs[1, j].set_ylabel("Número de electrones")
        axs[1, j].grid(alpha=0.3)
    fig.suptitle("Fig. 6. Simulación Monte Carlo de fotones y electrones", fontsize=15)
    fig.tight_layout()
    guardar(fig, carpeta, "figura_06")


def figura_07(conv, material, Lx, E, carpeta):
    """Convergencia del error Monte Carlo al aumentar N (referencia: 1/√N)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    media = conv["Error medio |ΔT|"].to_numpy()
    std = conv["Desv. estándar del error"].to_numpy()
    inferior = np.minimum(std, 0.6 * media)  # evita barras que cruzan cero en escala log
    ax.errorbar(conv["N"], media, yerr=[inferior, std],
                fmt="o-", capsize=4, label="Error medio |T_MC − T_teo| (± desv. estándar)")
    ax.plot(conv["N"], conv["σ binomial esperada"], "--", color="k",
            label="σ binomial esperada ∝ 1/√N")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Número de fotones N")
    ax.set_ylabel("Error absoluto en la transmitancia")
    ax.set_title(f"Fig. 7. Convergencia Monte Carlo ({material}, {Lx:g} cm, {E:.0f} keV)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    guardar(fig, carpeta, "figura_07")
