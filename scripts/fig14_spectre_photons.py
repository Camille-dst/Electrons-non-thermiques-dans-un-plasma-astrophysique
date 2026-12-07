
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.constantes import h_planck, m_e, c
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.photons import n_photons_nu, n_photons_epsilon
from scripts.chemins import chemin_figure

"""Figure 14 : distribution spectrale de photons synchrotron (état stationnaire analytique).

Lancer depuis la racine du projet :  python3 -m scripts.fig14_spectre_photons
"""

p = ParametresPlasma()

# Grilles d'électrons et de photons
gamma = np.logspace(0, 7, 4000)
nu = np.logspace(8, 20, 300)                 # fréquences (Hz) (de la radio aux rayons X mous)
epsilon = (h_planck * nu) / (m_e * c**2)     # énergie adimensionnée ε = h·ν / (m_e c²)

if __name__ == "__main__":
    N = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)

    N_photons_nu = n_photons_nu(nu, gamma, N, p.B, p.R, p.gamma_min, p.gamma_max, h_planck, c)
    # exprimé en fonction de ε 
    #N_photons_epsilon = n_photons_epsilon(epsilon, gamma, N, p.B, p.R, p.gamma_min, p.gamma_max, h_planck, m_e,c)

    plt.figure(figsize=(9, 6))
    # ν² n_ν est proportionnel à la densité d'énergie spectrale ν·u_ν 
    plt.loglog(nu, (nu**2) * N_photons_nu, label=r"$\nu^2 n_\nu(\nu)$ (synchrotron, $Q \propto \gamma^{-s}$)",
               color="navy", lw=2)
    plt.xlabel(r"Fréquence $\nu$ [Hz]", fontsize=12)
    plt.ylabel(r"$\nu^2 n_\nu(\nu)$ [u.a.]", fontsize=12)
    plt.title("Distribution spectrale de photons synchrotron", fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(chemin_figure("fig14_spectre_photons.png"), dpi=300)
    plt.show()