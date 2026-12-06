import numpy as np
import matplotlib.pyplot as plt
from constant import (
    gamma_c, B, gamma_min, gamma_max,
    h_planck, m_e, c, R, s, Q_0, K
)
from photon_syncrotron import j_v
from N_analytical_comparaison import N_analytical_pure


def n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c):
    """
    Distribution spectrale de photons synchrotron n_nu(nu) [photons / cm^3 / Hz]
    dans la région d'émission (approximation t_esc ~ R / c, milieu optiquement mince).
    """
    nu = np.asarray(nu, dtype=float)
    j = j_v(nu, gamma, N, B, gamma_min, gamma_max)
    t_esc = R / c
    return (4.0 * np.pi * j / (h_planck * nu)) * t_esc


def n_photons_epsilon(epsilon, gamma, N, B, R, gamma_min, gamma_max, h_planck, m_e, c):
    """
    Distribution spectrale de photons synchrotron n(epsilon) [photons / cm^3 / d_epsilon]
    avec epsilon = h * nu / (m_e * c^2) (Éq. 2.7 d'Inoue & Takahara 1996).
    """
    epsilon = np.asarray(epsilon, dtype=float)
    facteur_eps_to_nu = (m_e * c**2) / h_planck
    nu = epsilon * facteur_eps_to_nu
    n_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)
    return n_nu * facteur_eps_to_nu


# Grilles d'électrons et de photons
gamma = np.logspace(0, 7, 4000)
N = N_analytical_pure(gamma, gamma_c, gamma_min, gamma_max, s, Q_0, K)

# Grille de fréquences [Hz] (de la radio aux rayons X mous)
nu = np.logspace(8, 20, 300)

# Grille d'énergie adimensionnée epsilon = h * nu / (m_e * c^2)
epsilon = (h_planck * nu) / (m_e * c**2)


if __name__ == "__main__":
    N_photons_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)
    N_photons_epsilon = n_photons_epsilon(
        epsilon, gamma, N, B, R, gamma_min, gamma_max, h_planck, m_e, c
    )

    plt.figure(figsize=(9, 6))
    # nu^2 * n_nu est proportionnel à la densité d'énergie spectrale nu * u_nu (analogue à nu * L_nu)
    plt.loglog(
        nu,
        (nu**2) * N_photons_nu,
        label=r"$\nu^2 n_\nu(\nu)$ (synchrotron, $Q \propto \gamma^{-s}$)",
        color="navy",
        lw=2,
    )
    plt.xlabel(r"Fréquence $\nu$ [Hz]", fontsize=12)
    plt.ylabel(r"$\nu^2 n_\nu(\nu)$ [u.a.]", fontsize=12)
    plt.title("Distribution spectrale de photons synchrotron", fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig("distribution_de_photons.png", dpi=300)
    plt.show()