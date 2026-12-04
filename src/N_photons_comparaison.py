import numpy as np
import matplotlib.pyplot as plt

from res_num_Euler_explicite import solve_euler_explicit
from N_analytical_comparaison import N_analytical_pure
from N_photons import n_photons_nu
from constant import (
    gamma_c, B, gamma_min, gamma_max,
    h_planck, m_e, c, R, s, Q_0, K, T_ad
)

'''
On veut vérifier le bon lien avec N(gamma) et la 
distribution de photons synchroton. On compare ainsipoue N_analytical et 
N_euler implicite
'''
#grille de résolution
gamma = np.logspace(0, 7, 400)
nu = np.logspace(8, 20, 300)


N_ana = N_analytical_pure(gamma, gamma_c, gamma_min, gamma_max, s, Q_0, K)


N_num = solve_euler_explicit(gamma, s, Q_0, gamma_min, gamma_max, K, T_ad, safety_factor=0.5, t_max_factor=5.0)


n_phot_ana = n_photons_nu(nu, gamma, N_ana, B, R, gamma_min, gamma_max, h_planck, c)
n_phot_num = n_photons_nu(nu, gamma, N_num, B, R, gamma_min, gamma_max, h_planck, c)

if __name__ == "__main__":

    plt.figure(figsize=(9, 6))
    plt.loglog(nu, (nu**2) * n_phot_ana, label=r"Via $N_{\text{analytique}}$", lw=2)
    plt.loglog(nu, (nu**2) * n_phot_num, label=r"Via Euler implicite", ls="--", lw=2)
    plt.xlabel(r"Fréquence $\nu$ [Hz]")
    plt.ylabel(r"$\nu^2 n_\nu(\nu)$ [u.a.]")
    plt.title("comparaison de la distribtution de photon")
    plt.legend()
    plt.tight_layout()
    plt.savefig("distribution_de_photons_comparaison.png", dpi=300)


    #figure 2 comparaison 
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.loglog(gamma, N_ana*gamma**2, label=r"$N_{\text{ana}}(\gamma)$", lw=2)
    ax1.loglog(gamma, N_num*gamma**2, label=r"$N_{\text{num}}(\gamma)$ (Euler implicite)", ls="--", lw=2)
    ax1.axvline(gamma_min, color="gray", ls=":", lw=1, label=r"$\gamma_{\min}$")
    ax1.axvline(gamma_max, color="gray", ls=":", lw=1, label=r"$\gamma_{\max}$")
    ax1.axvline(gamma_c, color="red", ls=":", lw=1, label=r"$\gamma_c$")
    ax1.set_ylabel(r"$N(\gamma)$ [u.a.]")
    ax1.set_title(r"Comparaison de $N(\gamma)$ : analytique vs numérique")
    ax1.set_ylim(1e2, 1e10)
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    # Écart relatif (là où N_ana est significatif, dans [gamma_min, gamma_max])
    mask = (N_ana > 1e-10 * np.nanmax(N_ana)) & (gamma >= gamma_min) & (gamma <= gamma_max)
    rel_err = np.full_like(gamma, np.nan)
    rel_err[mask] = np.abs(N_num[mask] - N_ana[mask]) / N_ana[mask]
    rel_err[~np.isfinite(rel_err)] = np.nan
    rel_err[rel_err <= 0] = np.nan      # le log n'aime pas les zéros

    ax2.loglog(gamma, rel_err, color="k", lw=1.5)
    ax2.set_ylim(1e-6, 1e1)             # évite l'autoscale sur des valeurs absurdes
    ax2.axvline(gamma_min, color="gray", ls=":", lw=1)
    ax2.axvline(gamma_max, color="gray", ls=":", lw=1)
    ax2.axvline(gamma_c, color="red", ls=":", lw=1)
    ax2.set_xlabel(r"$\gamma$")
    ax2.set_ylabel(r"$|N_{\rm num}-N_{\rm ana}|/N_{\rm ana}$")
    ax2.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig("N_gamma_comparaison.png", dpi=300)

    plt.show()
