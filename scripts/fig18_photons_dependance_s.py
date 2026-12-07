
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.photons import n_photons_nu
from src.electrons_non_thermiques.constantes import h_planck, c
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 18 : distribution de photons n_ν pour plusieurs indices spectraux s.

Gauche : vue globale
Droite : zoom sur la zone de pile-up (s = 1.0)

Lancer depuis la racine du projet :  python3 -m scripts.fig18_photons_dependance_s

"""

p_defaut = ParametresPlasma()
s_values = [1, 1.5, 2.0, 2.5]

gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)

if __name__ == "__main__":
    resultats = {}
    for s_val in s_values:
        p = replace(p_defaut, s=s_val)
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0,test_CFL=False
        )
        resultats[s_val] = n_photons_nu(nu, gamma, N, p.B, p.R, p.gamma_min, p.gamma_max, h_planck, c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 1er graphique : toutes les valeurs de s
    for s_val in s_values:
        ax1.loglog(nu, resultats[s_val], label=f'Numérique ($s = {s_val}$)', lw=2)

    ax1.set_xlabel(r'Fréquence $\nu$ [Hz]', fontsize=12)
    ax1.set_ylabel(r'$n_\nu(\nu)$ [photons cm$^{-3}$ Hz$^{-1}$]', fontsize=12)
    ax1.set_title('Vue globale (toutes valeurs de $s$)', fontsize=13)
    ax1.legend(fontsize=9, loc='upper right')

    # 2nd graphique : zoom ciblé sur la zone du pile-up
    for s_val in s_values:
        alpha_val = 1.0 if s_val == 1.0 else 0.4
        lw_val = 2.5 if s_val == 1.0 else 1.5
        ax2.loglog(nu, resultats[s_val], label=f'Numérique ($s = {s_val}$)', lw=lw_val, alpha=alpha_val)

    ax2.set_xlim(1e8, 1e18)
    ax2.set_ylim(1e-3, 1e8)
    ax2.set_xlabel(r'Fréquence $\nu$ [Hz]', fontsize=12)
    ax2.set_ylabel(r'$n_\nu(\nu)$ [photons cm$^{-3}$ Hz$^{-1}$]', fontsize=12)
    ax2.set_title('Zoom sur la zone de Pile-up ($s = 1.0$)', fontsize=13)
    ax2.legend(fontsize=9, loc='upper right')

    plt.savefig(chemin_figure('fig18_photons_dependance_s.png'), dpi=300)
    plt.show()