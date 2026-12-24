
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.syncrotrons import j_v
from src.electrons_non_thermiques.constantes import h_planck, c
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite
from scripts.chemins import chemin_figure

"""Figure 15 : lien entre N(γ) et les photons synchrotron, numérique vs analytique.

  - le spectre de photons calculé à partir de N analytique et de N numérique 

Lancer depuis la racine du projet :  python3 -m scripts.fig15_photons_numerique_vs_analytique

"""

p = ParametresPlasma()

# Grilles de résolution
gamma = np.logspace(0, 7, 4000)
nu = np.logspace(8, 20, 300)

if __name__ == "__main__":
    N_ana = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)
    N_num = solve_euler_implicite(gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad)

    #n_phot_ana = n_photons_nu(nu, gamma, N_ana, p.B, p.R, p.gamma_min, p.gamma_max,  h_planck, c)
    #n_phot_num = n_photons_nu(nu, gamma, N_num, p.B, p.R, p.gamma_min, p.gamma_max, h_planck, c)
    I_nu_ana =  j_v(nu, gamma, N_ana, p.B, p.gamma_min, p.gamma_max)
    I_nu_num = j_v(nu, gamma, N_num, p.B, p.gamma_min, p.gamma_max)

    # --- Figure 1 : distribution de photons ---
    plt.figure(figsize=(9, 6))
    plt.loglog(nu, nu * I_nu_ana, label=r"Via $\nu_{\text{analytique}}$", lw=2)
    plt.loglog(nu, nu * I_nu_num, label=r"Via Euler implicite", ls="--", lw=2)
    plt.xlabel(r"Fréquence $\nu$ [Hz]")
    plt.ylabel(r"$\nu I_\nu(\nu)$ [u.a.]")
    plt.title("Comparaison de la distribution de photons")
    plt.legend()
    plt.savefig(chemin_figure("fig15_photons_numerique_vs_analytique.png"), dpi=300)
    plt.show()