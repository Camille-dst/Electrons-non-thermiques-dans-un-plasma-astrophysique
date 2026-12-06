
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 8 : dépendance de N(γ)·γ² vis-à-vis de la taille R de la région en Euler explicite.

R change le temps d'échappement T_ad = R/c et donc γ_c = 1/(K · T_ad).

Lancer depuis la racine du projet :  python3 -m scripts.fig08_electron_dependance_R
"""

p_defaut = ParametresPlasma()
R_values = np.array([1e14, 1e15, 1e16, 1e17])   # (cm)
gamma = np.logspace(0, 7, 400)

if __name__ == "__main__":
    for R in R_values:
        p = replace(p_defaut, R=R)          # T_ad et gamma_c sont recalculés automatiquement
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        print("le temps d'échappement est :", p.T_ad, "s")
        plt.loglog(gamma, N * gamma**2, label=f'Numérique (R = {R:.0e} cm)', lw=2)
        #plt.axvline(p.gamma_c, linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2e}$')

    plt.ylim(10e-5, 10e9)
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$')
    plt.title('Test du modèle pour différentes valeurs de R')
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig08_dependance_R.png'), dpi=300)
    plt.show()