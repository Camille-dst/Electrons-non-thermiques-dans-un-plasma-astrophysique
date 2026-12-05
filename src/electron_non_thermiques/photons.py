import numpy as np
import matplotlib.pyplot as plt
from constantes import (
    gamma_c, B, gamma_min, gamma_max,
    h_planck, m_e, c, R, s, Q_0, K
)
from syncrotrons import j_v


def n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c):
    """
    Distribution spectrale de photons synchrotron n_v(nu) (photons / cm^3 / Hz)
    dans la région d'émission

    n_ν = (4π · j_ν / (h · ν)) · T_ad
    """
    nu = np.asarray(nu, dtype=float)
    j = j_v(nu, gamma, N, B, gamma_min, gamma_max)
    T_ad = R / c
    return (4.0 * np.pi * j / (h_planck * nu)) * T_ad


def n_photons_epsilon(epsilon, gamma, N, B, R, gamma_min, gamma_max, h_planck, m_e, c):
    """
    Distribution spectrale de photons synchrotron n(ε) (photons / cm^3 / d_ε)
    avec ε = h·ν / (m_e c²) (Éq. 2.11 d'Inoue & Takahara 1996).
    """
    epsilon = np.asarray(epsilon, dtype=float)

    facteur_eps_to_nu = (m_e * c**2) / h_planck

    nu = epsilon * facteur_eps_to_nu
    n_nu = n_photons_nu(nu, gamma, N, B, R, gamma_min, gamma_max, h_planck, c)

    return n_nu * facteur_eps_to_nu