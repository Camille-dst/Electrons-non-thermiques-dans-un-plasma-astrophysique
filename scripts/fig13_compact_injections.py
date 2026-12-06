
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite
from scripts.chemins import chemin_figure

"""Figure 13 : injection compacte (γ_min et γ_max très proches), Euler implicite.

Lancer depuis la racine du projet :  python3 -m scripts.fig13_compact_injections
"""

p = replace(ParametresPlasma(), gamma_min=2.0e3, gamma_max=2.2e3)
gamma = np.logspace(0, 7, 1000)

print(f"Valeurs de gamma_min = {p.gamma_min:.2f} proche de gamma_max = {p.gamma_max}")

if __name__ == "__main__":
    N = solve_euler_implicite(
        gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
        dt_relatif=0.05, facteur_t_max=5.0
    )
    N_theo = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)

    plt.figure(figsize=(9, 6))
    plt.ylim(10e-5, 10e9)
    plt.loglog(gamma, N * gamma**2, label='Numérique (Euler implicite)', color='purple', lw=2)
    plt.loglog(gamma, N_theo * gamma**2, label='Stationnaire (Théorie)', color='pink', ls=':', lw=2)

    #plt.axvline(p.gamma_min, color='gray', linestyle='--', label=rf'$\gamma_{{\min}} = {p.gamma_min:.0f}$')
    #plt.axvline(p.gamma_max, color='gray', linestyle=':', label=rf'$\gamma_{{\max}} = {p.gamma_max:.0f}$')
    plt.axvline(p.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2f}$')

    plt.xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    plt.title(r"Test d'injection compacte ($\gamma_{\max}$ proche de $\gamma_{\min}$)", fontsize=13)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(chemin_figure('fig13_injection_compacte.png'), dpi=300)
    plt.show()