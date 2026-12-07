"""Figure 16 : SED synchrotron ν·L_ν pour plusieurs valeurs de B (N en Euler explicite).

(ex-`test_B_photons.py` et `test_B_photons2.py` : on garde la version SED ν·L_ν)
"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from electrons_non_thermiques.parametres import ParametresPlasma
from electrons_non_thermiques.solveurs.euler_explicite import resoudre_euler_explicite
from electrons_non_thermiques.synchrotron import emissivite, luminosite_spectrale
from scripts.chemins import chemin_figure

p_defaut = ParametresPlasma()
B_values = np.array([0.1, 0.3, 1, 3.0])   # [G]

# Grilles de calcul
gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)

if __name__ == "__main__":
    for B in B_values:
        p = replace(p_defaut, B=B)
        N = resoudre_euler_explicite(
            gamma, p.s, p.q0, p.gamma_min, p.gamma_max, p.k_sync, p.t_ech,
            facteur_securite=0.5, facteur_t_max=5.0, verbose=False
        )
        j_nu = emissivite(nu, gamma, N, p.B, p.gamma_min, p.gamma_max)   # erg s^-1 cm^-3 Hz^-1 sr^-1
        L_nu = luminosite_spectrale(j_nu, p.R)                           # erg s^-1 Hz^-1
        plt.loglog(nu, nu * L_nu, label=rf"$B = {B}$", lw=2)

    plt.xlabel(r'$\nu$ (Hz)')
    plt.ylabel(r'$\nu L_\nu$ (erg s$^{-1}$)')
    plt.title('SED synchrotron pour différentes valeurs de B')
    plt.ylim(bottom=1e30)   # à ajuster pour couper le bruit numérique en bas
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig16_photons_dependance_B.png'), dpi=300)
    plt.show()