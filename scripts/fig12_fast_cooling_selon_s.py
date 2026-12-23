from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.ajustements import ajuster_segments_loglog
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 12 : pentes de N(γ)·γ² selon s en régime de fast cooling (γ_c < γ_min).

On utilise l'ajustement linéaire log-log de ajustements.py.

Lancer depuis la racine du projet :  python3 -m scripts.fig12_fast_cooling_selon_s
"""

p_defaut = replace(ParametresPlasma(), gamma_min=1e5)   # fast cooling : gamma_c < gamma_min
gamma = np.logspace(0, 7, 400)


def tracer_pentes_selon_s(gamma, p_defaut, s_values=(1.5, 2.0, 2.5)):
    """Compare N(γ)·γ² et les pentes des deux segments pour plusieurs valeurs de s."""
    plt.figure(figsize=(10, 6))
    plt.ylim(1e-4, 1e10)

    couleurs_courbes = ['navy', 'darkgreen', 'crimson']
    couleurs_pentes = ['tab:cyan', 'limegreen', 'salmon']

    for idx_s, s_val in enumerate(s_values):
        c_courbe = couleurs_courbes[idx_s % len(couleurs_courbes)]
        c_pente = couleurs_pentes[idx_s % len(couleurs_pentes)]

        p = replace(p_defaut, s=s_val)
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            safety_factor=0.5, facteur_t_max=5.0, test_CFL=False
        )
        y_num = N * gamma**2

        plt.loglog(gamma, y_num, label=rf'$s = {s_val}$', color=c_courbe, lw=2)

        ajustements = ajuster_segments_loglog(gamma, y_num, p.gamma_c, p.gamma_min, p.gamma_max)

        print(f"--- Valeur de s = {s_val} ---")
        for seg_idx, (nom, x_fit, y_fit, pente, _, err_pente, _) in enumerate(ajustements):
            print(f"  [{nom}] : pente = {pente:.3f} +/- {err_pente:.3f}")
            plt.loglog(x_fit, y_fit, color=c_pente, lw=1.8, ls='--')

            # Valeur de la pente au milieu du segment
            mid_idx = len(x_fit) // 2
            facteur_y = 1.6 * (1.8 ** idx_s) if seg_idx == 0 else 1.5 * (1.7 ** idx_s)
            plt.text(x_fit[mid_idx], y_fit[mid_idx] * facteur_y, rf'$s={s_val}: \gamma^{{{pente:.2f} \pm {err_pente:.2f}}}$',
                     color=c_courbe, fontsize=9, ha='center', va='bottom', fontweight='bold')

    plt.xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    plt.ylabel(r'$N(\gamma) \cdot \gamma^2$ [u.a.]', fontsize=12)
    plt.title(r'Évolution des pentes selon $s$ en régime de fast cooling ($\gamma_c < \gamma_{\min}$)', fontsize=13)
    plt.legend(fontsize=10, loc='upper left')
    plt.tight_layout()
    plt.xlim(1e2, 5*1e7)
    plt.savefig(chemin_figure('fig12_refroidissement_rapide_pentes_selon_s.png'), dpi=300)
    plt.show()


if __name__ == "__main__":
    tracer_pentes_selon_s(gamma, p_defaut, s_values=[1.5, 2.0, 2.5])