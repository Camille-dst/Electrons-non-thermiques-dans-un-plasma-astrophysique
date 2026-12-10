from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from scripts.chemins import chemin_figure
from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite

"""Figure 19 : injection compacte avant, autour et après gamma_c + zoom sur l'injection.

Lancer depuis la racine du projet : python3 -m scripts.fig19_injections_compacts_comparaison
"""

base = ParametresPlasma()
gamma = np.logspace(0, 7, 1000)

# gamma_c vaut 2.32e3.
# On choisit une injection avant gamma_c, une autour de gamma_c, et une après gamma_c.
cas_injections = [
    (
        r"Avant $\gamma_c$ ($\gamma_{\mathrm{inj}} < \gamma_c$)",
        replace(base, gamma_min=2.0e1, gamma_max=2.2e1),
        "tab:blue",
    ),
    (
        r"Autour de $\gamma_c$ ($\gamma_{\mathrm{inj}} \approx \gamma_c$)",
        replace(base, gamma_min=2.0e3, gamma_max=2.2e3),
        "purple",
    ),
    (
        r"Après $\gamma_c$ ($\gamma_{\mathrm{inj}} > \gamma_c$)",
        replace(base, gamma_min=2.0e5, gamma_max=2.2e5),
        "tab:green",
    ),
]


if __name__ == "__main__":

    for nom, p, couleur in cas_injections:
        print(
            f"[{nom}] gamma_min = {p.gamma_min:.2e}, "
            f"gamma_max = {p.gamma_max:.2e}, gamma_c = {p.gamma_c:.2e}"
        )

        N = solve_euler_implicite(
            gamma,
            p.s,
            p.Q0,
            p.gamma_min,
            p.gamma_max,
            p.K,
            p.T_ad,
            dt_relatif=0.05,
            facteur_t_max=5.0,
        )
        N_theo = N_distribution_stationnaire(
            gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K
        )

        # Panneau gauche : spectre global N(gamma) * gamma^2
        plt.loglog(
            gamma,
            N * gamma**2,
            label=rf"{nom} : $[{p.gamma_min:.0e}, {p.gamma_max:.0e}]$",
            color=couleur,
            lw=2,
        )
        plt.loglog(
            gamma,
            N_theo * gamma**2,
            color=couleur,
            ls=":",
            lw=1.6,
            alpha=0.85,
        )


        plt.axvline(p.gamma_min, color=couleur, ls=":", alpha=0.6)
        plt.axvline(p.gamma_max, color=couleur, ls=":", alpha=0.6)

    # Repère vertical de gamma_c
    gc_ref = base.gamma_c
    print("gamma_c est", gc_ref)
    plt.axvline(
        gc_ref,
        color="red",
        linestyle="--",
        lw=1.5,
        label=rf"$\gamma_c = {gc_ref:.2e}$",
        )

    plt.ylim(1e-5, 1e10)
    plt.xlabel(r"Facteur de Lorentz $\gamma$", fontsize=12)
    plt.ylabel(r"$N(\gamma)\,\gamma^2$ [u.a.]", fontsize=12)
    plt.title(r"Injection compacte : comparaison avant, autour et après $\gamma_c$", fontsize=12)
    plt.grid(True, which="both", ls=":", alpha=0.4)
    plt.legend(fontsize=8.5, loc="best")

    plt.tight_layout()
    plt.savefig(chemin_figure("fig19_injection_compacte.png"), dpi=300)
    plt.show()