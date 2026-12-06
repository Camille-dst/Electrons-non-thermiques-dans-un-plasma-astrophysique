import matplotlib.pyplot as plt
import numpy as np
from constant import gamma_c, sigma_t, gamma_min, gamma_max,h_planck, m_e, c, R, s, Q_0, K, T_ad
from res_num_Euler_explicite import solve_euler_explicit
from N_photons import n_photons_nu
from photon_syncrotron import j_v, L_v

'''
test pour un grands nombres de valeurs de B comment evolue la represntation
de la distribution de photons (avec N pris en euler explicit et pas en N_analytical)
'''

B_values = np.array([0.1,0.3,1,3.0])

'''on redifinie les constantes qui ont un rapport avec B'''
u_b_values = B_values**2 / (8 * np.pi)                        # Densité d'énergie magnétique (erg/cm³)
K_values = (4 * u_b_values * sigma_t) / (3 * m_e * c)          # Coefficient de perte synchrotron (s⁻¹)
gamma_c_values = 1.0 / (K_values * T_ad)

# grille de calcul
gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)



if __name__ == "__main__":

    for K, gamma_c, B in zip(K_values, gamma_c_values, B_values):
        N = solve_euler_explicit(gamma,s,Q_0,gamma_min,gamma_max,K,T_ad,safety_factor=0.5,t_max_factor=5.0)
        N_photons_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)
        L_v_nu = L_v(j_v(nu, gamma, N, B, gamma_min, gamma_max), R)   # erg s^-1 cm^-3 Hz^-1 sr^-1
        plt.loglog(
            nu,
            L_v_nu*N_photons_nu,
            label=rf"$B = {B}$",
            lw=2,
        )

    plt.xlabel(r'$\nu$')
    plt.ylabel(r'$L_\nu * \nu$')
    plt.title('Test de distribution de photons pour différentes valeurs de B')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Test de distribution de photons pour diff B_values.png', dpi=300)
    plt.show()
    #