

import matplotlib.pyplot as plt
import numpy as np



from electrons_non_thermiques.analytique import (
    approximation_stationnaire,
    distribution_stationnaire,
    distribution_stationnaire_coupure_exp,
)
from electrons_non_thermiques.parametres import ParametresPlasma
from scripts.chemins import chemin_figure

p = ParametresPlasma()
gamma = np.logspace(0, 7, 4000)

if __name__ == "__main__":
    N_pure = distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.q0, p.k_sync)
    N_exp = distribution_stationnaire_coupure_exp(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.q0, p.k_sync)
    N_approx = approximation_stationnaire(gamma, p.s, p.gamma_c, norme=p.q0 * p.t_ech)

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

    plt.savefig(chemin_figure('fig02_comparaison_formes_injection.png'), dpi=300)
    plt.show()