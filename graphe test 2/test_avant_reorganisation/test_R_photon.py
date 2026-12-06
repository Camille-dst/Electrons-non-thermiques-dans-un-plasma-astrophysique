import matplotlib.pyplot as plt
import numpy as np
from constant import gamma_c, sigma_t,B, gamma_min, gamma_max,h_planck, m_e, c, s, Q_0, K, T_ad
from res_num_Euler_explicite import solve_euler_explicit
from N_photons import n_photons_nu

R_values = np.array([10e13 ,10e14 ,10e15 ,10e16])

'''on redifinie les constantes qui ont un rapport avec R 
car on veut tester pour différentes valeurs de R comment la distribution 
de photon évolue'''

T_ad_values = R_values / c  
gamma_c_values = 1.0 / (K * T_ad_values)

gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)



if __name__ == "__main__":

    for R, gamma_c, T_ad in zip(R_values, gamma_c_values, T_ad_values): 
        N = solve_euler_explicit(gamma,s,Q_0,gamma_min,gamma_max,K,T_ad,safety_factor=0.5,t_max_factor=5.0)
        N_photons_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)
        plt.loglog(
                    nu,
                    N_photons_nu,
                    label=rf"$R = {R}$",
                    lw=2,
                    )

    plt.xlabel(r'$\nu$')
    plt.ylabel(r'$n(\nu)$')
    plt.title('Test de distribution de photons pour différentes valeurs de R')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Test de distribution de photons pour diff R_values.png', dpi=300)
    plt.show()