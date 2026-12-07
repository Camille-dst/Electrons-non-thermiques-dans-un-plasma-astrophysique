from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from src.electrons_non_thermiques.syncrotrons import j_v, L_v
from scripts.chemins import chemin_figure

"""Figure 16 : SED synchrotron ν·L_ν pour plusieurs valeurs de B (N en Euler explicite).

Lancer depuis la racine du projet :  python3 -m scripts.fig16_photons_dependance_B

"""


p_defaut = ParametresPlasma()
B_values = np.array([0.1, 0.3, 1, 3.0])  

# Grilles de calcul
gamma = np.logspace(0, 7, 400)  # (G)
nu = np.logspace(8, 20, 300)

if __name__ == "__main__":
    for B in B_values:
        p = replace(p_defaut, B=B)
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        j_nu = j_v(nu, gamma, N, p.B, p.gamma_min, p.gamma_max)  
        L_nu = L_v(j_nu, p.R)                           
        plt.loglog(nu, nu * L_nu, label=rf"$B = {B}$", lw=2)

    plt.xlabel(r'$\nu$ (Hz)')
    plt.ylabel(r'$\nu L_\nu$ (erg s$^{-1}$)')
    plt.title('SED synchrotron pour différentes valeurs de B')
    #plt.ylim(bottom=1e30)   # à ajuster pour couper le bruit numérique en bas
    plt.legend()
    plt.savefig(chemin_figure('fig16_photons_dependance_B.png'), dpi=300)
    plt.show()