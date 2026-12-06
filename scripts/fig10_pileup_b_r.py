
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure


"""Figure 10 : sensibilité du pile-up (s = 1.0) à B et à R en Euler explicite.

Gauche : B varie (donc K ∝ B²)
Droite : R varie (donc T_ad = R/c)

Lancer depuis la racine du projet :  python3 -m scripts.fig10_pileup_b_r
"""

s_pileup = 1.0
p_defaut = replace(ParametresPlasma(), s=s_pileup)
gamma = np.logspace(0, 7, 500)

# Facteurs multiplicatifs appliqués à B et à R
facteurs_B = [0.5, 1.0, 2.0]
facteurs_R = [0.5, 1.0, 2.0]


def tracer_B_et_R_pileup(gamma, p_defaut, facteurs_B, facteurs_R):
    """Effet d'une variation de B et de R à s = 1.0 sur N(γ)·γ²."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Gauche : variation de B (impact sur le refroidissement)
    for fB in facteurs_B:
        p = replace(p_defaut, B=p_defaut.B * fB)
        N_B = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        ax1.loglog(gamma, N_B * gamma**2, label=rf'$B / B_0 = {fB}$', lw=2)

    ax1.axvline(p_defaut.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p_defaut.gamma_min}$')
    ax1.axvline(p_defaut.gamma_c, color='red', linestyle='--', label=rf'$\gamma_{{c,0}} = {p_defaut.gamma_c:.1f}$')
    ax1.set_ylim(1e5, 1e12)
    ax1.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax1.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax1.set_title(rf'Influence de $B$ sur le pile-up ($s = {p_defaut.s}$)', fontsize=13)
    ax1.legend(fontsize=9, loc='upper right')

    # Droite: variation de R (impact sur l'échappement)
    for fR in facteurs_R:
        p = replace(p_defaut, R=p_defaut.R * fR)
        N_R = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        ax2.loglog(gamma, N_R * gamma**2, label=rf'$R / R_0 = {fR}$', lw=2)

    ax2.axvline(p_defaut.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p_defaut.gamma_min}$')
    ax2.axvline(p_defaut.gamma_c, color='red', linestyle='--', label=rf'$\gamma_{{c,0}} = {p_defaut.gamma_c:.1f}$')
    ax2.set_ylim(1e5, 1e12)
    ax2.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax2.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax2.set_title(rf'Influence de $R$ sur le pile-up ($s = {p_defaut.s}$)', fontsize=13)
    ax2.legend(fontsize=9, loc='upper right')

    plt.savefig(chemin_figure('fig10_pileup_B_et_R.png'), dpi=300)
    plt.show()


if __name__ == "__main__":
    tracer_B_et_R_pileup(gamma, p_defaut, facteurs_B, facteurs_R)