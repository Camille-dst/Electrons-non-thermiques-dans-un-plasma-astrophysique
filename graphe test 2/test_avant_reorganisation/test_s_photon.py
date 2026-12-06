import matplotlib.pyplot as plt
import numpy as np
from constant import gamma_c, sigma_t,B,R, gamma_min, gamma_max,h_planck, m_e, c, Q_0, K, T_ad
from res_num_Euler_explicite import solve_euler_explicit
from N_photons import n_photons_nu


"""
Script de test de l'indice spectral d'injection s avec le solveur Euler explicite :
trace d'abord la vue globale pour plusieurs valeurs de s, puis un zoom ciblé
sur la zone de pile-up (avec s = 1.0 mis en avant) afin d'analyser
l'accumulation de particules.
"""


s_values = [1,1.5, 2.0, 2.5]


gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)


if __name__ == "__main__":
    
    results = {}
    for s in s_values: 
        N = solve_euler_explicit(gamma, s, Q_0, gamma_min, gamma_max, K, T_ad, safety_factor=0.5, t_max_factor=5.0)
        N_photons_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)
        results[s] = N_photons_nu


    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    #  1er GRAPHIQUE :(toutes les valeurs de s) ---
    for s in s_values:
        ax1.loglog(nu, results[s], label=f'Numérique ($s = {s}$)', lw=2)

   # ax1.axvline(gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {gamma_min}$')
    #ax1.axvline(gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {gamma_c:.1f}$')
    ax1.set_xlabel(r'Facteur de Lorentz $\nu$', fontsize=12)
    ax1.set_ylabel(r'$n(\nu) $ [u.a.]', fontsize=12)
    ax1.set_title('Vue globale (toutes valeurs de $s$)', fontsize=13)
    ax1.legend(fontsize=9, loc='upper right')

    # 2nd GRAPHIQUE : Zoom ciblé sur la zone du pile-up 
    for s in s_values:

        alpha_val = 1.0 if s == 1.0 else 0.4
        lw_val = 2.5 if s == 1.0 else 1.5
        ax2.loglog(nu, results[s], label=f'Numérique ($s = {s}$)', lw=lw_val, alpha=alpha_val)
    
    #ax2.axvline(gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {gamma_min}$')
    #ax2.axvline(gamma_c, color='red', linestyle='--', label=rf'$\gamma_c = {gamma_c:.1f}$')
    
    ax2.set_xlim(1e8, 1e18)
    ax2.set_ylim(1e-3, 1e8)

    ax2.set_xlabel(r'Facteur de Lorentz $\nu$', fontsize=12)
    ax2.set_ylabel(r'$n(\nu) $ [u.a.]', fontsize=12)
    ax2.set_title('Zoom sur la zone de Pile-up ($s = 1.0$ en vedette)', fontsize=13)
    ax2.legend(fontsize=9, loc='upper right')

    plt.savefig('Test_photon_modele_global_diff_s_et_zoom_pileup.png', dpi=300)
    plt.show()