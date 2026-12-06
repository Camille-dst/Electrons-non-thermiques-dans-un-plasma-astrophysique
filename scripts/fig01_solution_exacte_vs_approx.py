

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import (
    N_approx_stationnaire,
    N_distribution_stationnaire,
    N_distribution_stationnaire_coupure_exp,
)
from src.electrons_non_thermiques.parametres import ParametresPlasma
from scripts.chemins import chemin_figure


"""Figure 1 : solution stationnaire exacte vs approximation (Éq. 2.28).

à gauche : injection en loi de puissance pure.
à droite : injection avec coupure exponentielle exp(-γ/γ_max).

Lancer depuis la racine du projet :  python3 -m scripts.fig01_solution_exacte_vs_approx
"""

p = ParametresPlasma()
gamma = np.logspace(0, 7, 400)


def reperes(ax):
    """Repères visuels γ_min, γ_max, γ_c."""
    ax.axvline(p.gamma_min, color='pink', linestyle=':', label=rf'$\gamma_{{\min}} = {p.gamma_min}$')
    ax.axvline(p.gamma_max, color='pink', linestyle=':', label=rf'$\gamma_{{\max}} = {p.gamma_max:.0e}$')
    ax.axvline(p.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2e}$')


if __name__ == "__main__":
    N_pure = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)
    N_exp = N_distribution_stationnaire_coupure_exp(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)
    N_approx = N_approx_stationnaire(gamma, p.s, p.gamma_c, K_norm=p.Q0 * p.T_ad)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6), sharey=True)

    # --- gauche : loi de puissance pure ---
    ax1.loglog(gamma, N_pure, label=r'$N_{\text{stat}}(\gamma)$ (intégrale exacte)', color='navy', lw=2)
    ax1.loglog(gamma, N_approx, label=r'Approximation Éq. 2.28 ($N \propto \gamma^{-s} (1 + \gamma/\gamma_c)^{-1}$)', color='violet', linestyle='--')
    reperes(ax1)
    ax1.set_ylim(10e-15, 10e6)
    ax1.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax1.set_ylabel(r'$N(\gamma)$ [u.a.]', fontsize=12)
    ax1.set_title('Solution stationnaire exacte ', fontsize=13)
    ax1.legend(fontsize=9)

    # --- droite : coupure exponentielle ---
    ax2.loglog(gamma, N_exp, label=r'$N_{\text{stat}}(\gamma)$ (coupure exponentielle)', color='black', lw=2)
    ax2.loglog(gamma, N_approx, label=r'Approximation Éq. 2.28 ($N \propto \gamma^{-s} (1 + \gamma/\gamma_c)^{-1}$)', color='violet', linestyle='--')
    reperes(ax2)
    ax2.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax2.set_title('Solution stationnaire avec coupure exponentielle', fontsize=13)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(chemin_figure('fig01_solution_exacte_vs_approximation.png'), dpi=300)
    plt.show()