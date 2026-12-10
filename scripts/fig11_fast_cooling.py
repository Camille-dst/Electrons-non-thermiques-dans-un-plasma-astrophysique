from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.ajustements import ajuster_segments_loglog
from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 11 : régime de refroidissement rapide (fast cooling, γ_c < γ_min).

Gauche : courbe numérique, analytique et repères.
Droite : courbe numérique et droites d'ajustement log-log (mesure des pentes).

Lancer depuis la racine du projet :  python3 -m scripts.fig11_fast_cooling
"""


p = replace(ParametresPlasma(), gamma_min=1e5)   # on prend gamma_min > gamma_c
gamma = np.logspace(0, 7, 400)

print(f"Valeur de test -> gamma_c = {p.gamma_c:.2f} (inférieure à gamma_min = {p.gamma_min})")

if __name__ == "__main__":
    N = solve_euler_explicite(
        gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
        safety_factor=0.5, facteur_t_max=5.0
    )
    N_theo = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)

    y_num = N * gamma**2
    y_theo = N_theo * gamma**2

    ajustements = ajuster_segments_loglog(gamma, y_num, p.gamma_c, p.gamma_min, p.gamma_max)
    for nom, _, _, pente, _, err_pente, _ in ajustements:
        print(f"Ajustement [{nom}] : pente = {pente:.3f} +/- {err_pente:.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # --- Gauche : tracé total  ---
    ax1.set_ylim(10e-5, 10e9)
    ax1.loglog(gamma, y_num, label=rf'Numérique ($\gamma_c = {p.gamma_c:.1f} < \gamma_{{\min}}$)', color='purple', lw=2)
    ax1.loglog(gamma, y_theo, label='Analytique (Théorie)', color='pink', ls=':', lw=2)
    ax1.axvline(p.gamma_min, color='gray', linestyle='--', label=rf'$\gamma_{{\min}} = {p.gamma_min:.0e}$')
    ax1.axvline(p.gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {p.gamma_c:.2f}$')
    ax1.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax1.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax1.set_title(r'Test du régime de refroidissement rapide ($\gamma_c < \gamma_{\min}$)', fontsize=13)
    ax1.legend(fontsize=10)

    # --- Droite : ---
    ax2.set_ylim(10e-5, 10e9)
    ax2.loglog(gamma, y_num, color='purple', lw=2)

    couleurs_fit = ['tab:orange', 'tab:cyan']
    for idx, (nom, x_fit, y_fit, pente, _, err_pente, _) in enumerate(ajustements):
        c_fit = couleurs_fit[idx % len(couleurs_fit)]
        ax2.loglog(x_fit, y_fit, color=c_fit, lw=2.2, ls='--')

        # Milieu géométrique du segment pour placer l'annotation de pente
        mid_idx = len(x_fit) // 2
        ax2.text(x_fit[mid_idx], y_fit[mid_idx] * 1.8, rf'$\propto \gamma^{{{pente:.2f} \pm {err_pente:.2f}}}$',
                 color=c_fit, fontsize=10, ha='center', va='bottom', fontweight='bold')

    ax2.set_xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    ax2.set_ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    ax2.set_title('Ajustements linéaires des deux pentes (fast cooling)', fontsize=13)

    plt.tight_layout()
    plt.savefig(chemin_figure('fig11_refroidissement_rapide.png'), dpi=300)
    plt.show()