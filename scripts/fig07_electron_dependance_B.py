
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 7 : dépendance de N(γ)·γ² vis-à-vis du champ magnétique B en Euler explicite.

B change le coefficient de pertes K (∝ B²) et donc γ_c = 1/(K · T_ad).

Lancer depuis la racine du projet :  python3 -m scripts.fig07_electron_dependance_B

"""

p_defaut = ParametresPlasma()
B_values = np.array([0.1, 0.3, 1, 3.0])   # (G)
gamma = np.logspace(0, 7, 400)

if __name__ == "__main__":
    for B in B_values:
        p = replace(p_defaut, B=B)          # K et gamma_c sont recalculés automatiquement
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        plt.loglog(gamma, N * gamma**2, label=f'Numérique (B = {B})', lw=2)
        #plt.axvline(p.gamma_c, linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2e}$')

    plt.ylim(10e-5, 10e9)
    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$')
    plt.title('Test du modèle pour différentes valeurs de B')
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig07_dependance_B.png'), dpi=300)
    plt.show()
