import matplotlib.pyplot as plt
import numpy as np

from scripts.chemins import chemin_figure
from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite

"""Comparaison des schémas d'Euler explicite et implicite avec la solution stationnaire.

Lancer depuis la racine du projet :
    python3 -m scripts.fig20_comparaison_euler_explicite_implicite
"""

p = ParametresPlasma()
gamma = np.logspace(0, 7, 4000)

if __name__ == "__main__":
    N_exp = solve_euler_explicite(
        gamma,
        p.s,
        p.Q0,
        p.gamma_min,
        p.gamma_max,
        p.K,
        p.T_ad,
        safety_factor=0.5,
        facteur_t_max=5.0,
        cooling=True,
        coupure_exp=False,
        test_CFL=False,
    )

    N_imp = solve_euler_implicite(
        gamma,
        p.s,
        p.Q0,
        p.gamma_min,
        p.gamma_max,
        p.K,
        p.T_ad,
        dt_relatif=0.05,
        facteur_t_max=5.0,
        coupure_exp=False,
    )

    N_theo = N_distribution_stationnaire(
        gamma,
        p.gamma_c,
        p.gamma_min,
        p.gamma_max,
        p.s,
        p.Q0,
        p.K,
    )

    # Écart relatif entre Euler implicite et Euler explicite
    # (avec masque pour éviter les divisions par zéro / valeurs nulles)
    masque_inj = (gamma >= p.gamma_min) & (gamma <= p.gamma_max) & (N_exp > 0)
    ecart_inj = np.abs(N_imp[masque_inj] - N_exp[masque_inj]) / N_exp[masque_inj]

    masque_glob = N_exp > 0
    ecart_glob = np.abs(N_imp[masque_glob] - N_exp[masque_glob]) / N_exp[masque_glob]

    print("=== Écart relatif |N_implicite - N_explicite| / N_explicite ===")
    print(f"Sur [gamma_min, gamma_max] -> moyen : {np.mean(ecart_inj):.3e} | max : {np.max(ecart_inj):.3e}")
    print(f"Sur toute la grille (N>0) -> moyen : {np.mean(ecart_glob):.3e} | max : {np.max(ecart_glob):.3e}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    # Panneau gauche : Euler explicite
    axes[0].loglog(gamma, N_exp * gamma**2, label="Numérique (Euler explicite)", color="navy", lw=2)
    axes[0].loglog(gamma, N_theo * gamma**2, label="Stationnaire (Théorie)", color="crimson", ls="--", lw=2)
    axes[0].set_title("Euler explicite")
    axes[0].set_xlabel(r"$\gamma$")
    axes[0].set_ylabel(r"$N(\gamma)\,\gamma^2$")
    axes[0].set_ylim(10, 1e7)
    #axes[0].grid(True, which="both", alpha=0.2)
    axes[0].legend()

    # Panneau droit : Euler implicite
    axes[1].loglog(gamma, N_imp * gamma**2, label="Numérique (Euler implicite)", color="navy", lw=2)
    axes[1].loglog(gamma, N_theo * gamma**2, label="Stationnaire (Théorie)", color="crimson", ls="--", lw=2)
    axes[1].set_title("Euler implicite")
    axes[1].set_xlabel(r"$\gamma$")
    #axes[1].grid(True, which="both", alpha=0.2)
    axes[1].legend()

    fig.suptitle("Comparaison des schémas d'Euler avec refroidissement", y=1.02)
    plt.tight_layout()
    plt.savefig(chemin_figure("comparaison_euler_explicite_implicite.png"), dpi=300, bbox_inches="tight")
    plt.show()