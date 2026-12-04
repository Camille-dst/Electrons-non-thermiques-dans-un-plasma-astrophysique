import matplotlib.pyplot as plt
import numpy as np
from constant import sigma_t, gamma_min, gamma_max, m_e, c, R, s, Q_0, T_ad
from res_num_Euler_explicite import solve_euler_explicit
from photon_syncrotron import j_v, L_v   # <- adapte le nom du fichier où est défini j_v

'''
test pour plusieurs valeurs de B : évolution de la SED synchrotron nu*L_nu
(avec N pris en Euler explicite)
'''

B_values = np.array([0.1, 0.3, 1, 3.0])

# constantes dépendant de B
u_b_values = B_values**2 / (8 * np.pi)
K_values = (4 * u_b_values * sigma_t) / (3 * m_e * c)

# grille de calcul
gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)



if __name__ == "__main__":

    for K, B in zip(K_values, B_values):
        N = solve_euler_explicit(gamma, s, Q_0, gamma_min, gamma_max, K, T_ad,
                                 safety_factor=0.5, t_max_factor=5.0)
        j_nu = j_v(nu, gamma, N, B, gamma_min, gamma_max)   # erg s^-1 cm^-3 Hz^-1 sr^-1
        L_nu = L_v(j_nu, R)                                # erg s^-1
        plt.loglog(nu, nu * L_nu, label=rf"$B = {B}$", lw=2)

    plt.xlabel(r'$\nu$ (Hz)')
    plt.ylabel(r'$\nu L_\nu$ (erg s$^{-1}$)')
    plt.title('SED synchrotron pour différentes valeurs de B')
    plt.ylim(bottom=1e30)   # à ajuster pour couper le bruit numérique en bas
    plt.legend()
    plt.tight_layout()
    plt.savefig('SED synchrotron pour diff B_values.png', dpi=300)
    plt.show()