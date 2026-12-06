
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire_coupure_exp
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure


"""Figure 4 : validation du schéma d'Euler explicite avec refroidissement.

Injection avec coupure exponentielle, numérique et analytique cohérents.

Lancer depuis la racine du projet :  python3 -m scripts.fig04_euler_explicite_vs_analytique
"""

p = ParametresPlasma()
gamma = np.logspace(0, 7, 400)

if __name__ == "__main__":
    N = solve_euler_explicite(
        gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
        safety_factor=0.5, facteur_t_max=5.0, coupure_exp=True
    )
    N_theo = N_distribution_stationnaire_coupure_exp(
        gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K
    )

    plt.figure(figsize=(8, 5))
    plt.ylim(10, 10e9)
    plt.loglog(gamma, N * gamma**2, label='Numérique (Euler explicite)', color='navy', lw=2)
    plt.loglog(gamma, N_theo * gamma**2, label='Stationnaire (Théorie)', color='crimson', ls='--', lw=2)

    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$')
    plt.title('Validation du modèle avec refroidissement (Euler explicite)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig04_euler_explicite_vs_analytique.png'), dpi=300)
    plt.show()