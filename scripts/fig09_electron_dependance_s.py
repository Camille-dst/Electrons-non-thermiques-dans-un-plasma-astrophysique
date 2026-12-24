
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 9 : dépendance de N(γ)·γ² vis-à-vis de l'indice spectral s en Euler explicite.

Gauche : vue globale 
Droite : zoom sur la zone de pile-up (s = 1.0).

Lancer depuis la racine du projet :  python3 -m scripts.fig09_electron_dependance_s
"""

p_defaut = ParametresPlasma()
s_values = [1, 1.5, 2.0, 2.5]
gamma = np.logspace(0, 7, 4000)

if __name__ == "__main__":
    resultats = {}
    for s_val in s_values:
        p = replace(p_defaut, s=s_val)
        resultats[s_val] = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 1 graphique : toutes les valeurs de s
    for s_val in s_values:
        ax1.loglog(gamma, resultats[s_val] * gamma**2, label=f'$s = {s_val}$', lw=2)

    ax1.axvline(p_defaut.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p_defaut.gamma_min}$')
    ax1.axvline(p_defaut.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p_defaut.gamma_c:.1f}$')
    ax1.set_ylim(1e-5, 1e10)
    ax1.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax1.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax1.set_title('Test euler explicite pour différentes valeurs de $s$', fontsize=13)
    ax1.legend(fontsize=9, loc='lower right')

    # 2 graphique : zoom ciblé sur la zone du pile-up
    for s_val in s_values:
        alpha_val = 1.0 if s_val == 1.0 else 0.4
        lw_val = 2.5 if s_val == 1.0 else 1.5
        #lw_val = epaisseur du trait alpha_val = transparence du trait
        ax2.loglog(gamma, resultats[s_val] * gamma**2, label=f'$s = {s_val}$', lw=lw_val, alpha=alpha_val)

    ax2.axvline(p_defaut.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p_defaut.gamma_min}$')
    ax2.axvline(p_defaut.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p_defaut.gamma_c:.1f}$')
    ax2.set_xlim(10, 1e6)
    ax2.set_ylim(1e6, 1e10)
    ax2.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax2.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax2.set_title('Zoom sur la zone de Pile-up ($s = 1.0$)', fontsize=13)
    ax2.legend(fontsize=9, loc='upper left')

    plt.savefig(chemin_figure('fig09_dependance_s.png'), dpi=300)
    plt.show()