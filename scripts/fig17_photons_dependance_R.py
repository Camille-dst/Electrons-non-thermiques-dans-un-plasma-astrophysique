
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.photons import n_photons_nu
from src.electrons_non_thermiques.constantes import h_planck, c
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 17 : distribution de photons n_ν pour plusieurs tailles R (N en Euler explicite).

Lancer depuis la racine du projet :  python3 -m scripts.fig17_photons_dependance_R
"""

p_defaut = ParametresPlasma()
R_values = np.array([1e14, 1e15, 1e16, 1e17])   # [cm]

gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)

if __name__ == "__main__":
    for R in R_values:
        p = replace(p_defaut, R=R)       # T_ad et gamma_c sont recalculés automatiquement
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        N_photons_nu = n_photons_nu(nu, gamma, N, p.B, p.R, p.gamma_min, p.gamma_max, h_planck, c)
        plt.loglog(nu, N_photons_nu, label=rf"$R = {R:.0e}$ cm", lw=2)

    plt.xlabel(r'$\nu$ [Hz]')
    plt.ylabel(r'$n_\nu(\nu)$ [photons cm$^{-3}$ Hz$^{-1}$]')
    plt.title('Distribution de photons pour différentes valeurs de R')
    plt.legend()
    plt.tight_layout()
    plt.savefig(chemin_figure('fig17_photons_dependance_R.png'), dpi=300)
    plt.show()