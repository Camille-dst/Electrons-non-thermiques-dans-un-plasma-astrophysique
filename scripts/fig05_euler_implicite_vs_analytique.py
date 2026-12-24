
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite
from scripts.chemins import chemin_figure

"""Figure 5 : validation du schéma d'Euler implicite avec refroidissement.

Lancer depuis la racine du projet :  python3 -m scripts.fig05_euler_implicite_vs_analytique
"""

p = ParametresPlasma()
gamma = np.logspace(0, 7, 4000)

if __name__ == "__main__":
    N = solve_euler_implicite(
        gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
        dt_relatif=0.05, facteur_t_max=5.0
    )
    N_theo = N_distribution_stationnaire(
        gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K
    )

    plt.figure(figsize=(8, 5))
    plt.ylim(10, 10e9)
    plt.loglog(gamma, N * gamma**2, label='Numérique (Euler implicite)', color='navy', lw=2)
    plt.loglog(gamma, N_theo * gamma**2, label='Stationnaire (Théorie)', color='crimson', ls='--', lw=2)

    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$')
    plt.title('Validation du modèle avec refroidissement (Euler implicite)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig05_euler_implicite_vs_analytique.png'), dpi=300)
    plt.show()