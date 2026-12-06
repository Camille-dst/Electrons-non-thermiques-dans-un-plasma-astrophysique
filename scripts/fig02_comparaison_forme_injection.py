
import matplotlib.pyplot as plt
import numpy as np


from src.electrons_non_thermiques.analytique import (
    N_approx_stationnaire,
    N_distribution_stationnaire,
    N_distribution_stationnaire_coupure_exp,
)
from src.electrons_non_thermiques.parametres import ParametresPlasma
from scripts.chemins import chemin_figure

"""Figure 2 : comparaison des formes d'injection Q(γ) pour la solution stationnaire.
 
Trois courbes tracer en N(γ)·γ² : loi de puissance pure, coupure exponentielle,
approximation Éq. 2.28.


Lancer depuis la racine du projet :  python3 -m scripts.fig02_comparaison_forme_injection
"""

p = ParametresPlasma()
gamma = np.logspace(0, 7, 4000)

if __name__ == "__main__":
    N_pure = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)
    N_exp = N_distribution_stationnaire_coupure_exp(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)
    N_approx = N_approx_stationnaire(gamma, p.s, p.gamma_c, K_norm=p.Q0 * p.T_ad)

    plt.figure(figsize=(9, 6))
    plt.loglog(gamma, N_pure * gamma**2, label=r'$N_{\text{stat}}$ (loi de puissance pure $Q \propto \gamma^{-s}$)', color='navy', lw=2)
    plt.loglog(gamma, N_exp * gamma**2, label=r'$N_{\text{stat}}$ (coupure exp $Q \propto \gamma^{-s} e^{-\gamma/\gamma_{\max}}$)', color='black', lw=2, ls='--')
    plt.loglog(gamma, N_approx * gamma**2, label='Approximation Éq. 2.28', color='violet', linestyle=':')

    # Repères visuels
    plt.axvline(p.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p.gamma_min}$')
    plt.axvline(p.gamma_max, color='gray', linestyle=':', label=rf'$\gamma_{{\max}} = {p.gamma_max:.0e}$')
    plt.axvline(p.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2e}$')

    plt.ylim(10e0, 10e9)
    plt.xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    plt.title("Comparaison des formes d'injection $Q(\\gamma)$", fontsize=13)
    plt.legend(fontsize=9)

    plt.savefig(chemin_figure('fig02_comparaison_forme_injection.png'), dpi=300)
    plt.show()