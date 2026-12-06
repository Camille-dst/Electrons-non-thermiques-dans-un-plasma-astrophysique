import numpy as np

from .injections import injection


"""Solution analytique de l'état stationnaire de N(γ).

Équation (Ghisellini 2013, Éq. 3.2) :
    ∂N/∂t = ∂/∂γ (K γ² N) + Q(γ) - N / T_ad

À l'état stationnaire :
    N(γ) = 1/(K γ²) ∫_γ^γmax Q(γ') exp[-γ_c (1/γ - 1/γ')] dγ'

"""


def integrer(gamma_p, g, gamma_c, gamma_min, gamma_max, s, Q0,
               coupure_exp=False):
    """Intégrande Q(γ') · exp(-γ_c (1/γ - 1/γ'))

    Paramètres
    ----------
    gamma_p : array_like
        Variable d'intégration γ'
    g : float
        Facteur de Lorentz γ où l'on évalue N
    """
    Q = injection(gamma_p, s, Q0, gamma_min, gamma_max, coupure_exp)
    exposant = -gamma_c * (1.0 / g - 1.0 / np.asarray(gamma_p, dtype=float))
    return Q * np.exp(exposant)


def N_distribution(gamma, gamma_c, gamma_min, gamma_max, s, Q0, K, coupure_exp):
    """Calcule N(γ) stationnaire par la méthode des trapèzes sur la grille."""

    gamma = np.asarray(gamma, dtype=float)
    N = np.zeros_like(gamma)
    for i, g in enumerate(gamma):
        gamma_p = gamma[gamma >= g]  # sous-grille (γ, γ_max_grille)

        if len(gamma_p) > 1:
            y = integrer(gamma_p, g, gamma_c, gamma_min, gamma_max,
                           s, Q0, coupure_exp)
            N[i] = np.trapezoid(y, gamma_p) / (K * g**2)
    return N


def N_distribution_stationnaire(gamma, gamma_c, gamma_min, gamma_max, s, Q0, K):
    """N(γ) stationnaire pour une injection en loi de puissance pure

    Paramètres
    ----------
    gamma : array
        Grille avec les facteurs de Lorentz
    gamma_c : float
        Facteur de Lorentz critique
    gamma_min, gamma_max : float
        Bornes de l'injection
    s : float
        Indice spectral
    Q0 : float
        Normalisation de l'injection
    K : float
        Coefficient de pertes synchrotron 
    """
    return N_distribution(gamma, gamma_c, gamma_min, gamma_max, s, Q0, K, 
                          coupure_exp=False)


def N_distribution_stationnaire_coupure_exp(gamma, gamma_c, gamma_min, gamma_max,
                                          s, Q0, K):
    
    """N(γ) stationnaire pour Q ∝ γ^(-s) · exp(-γ/γ_max)
     Mêmes paramètres que `N_distribution_stationnaire`."""
    
    return N_distribution(gamma, gamma_c, gamma_min, gamma_max, s, Q0, K,
                         coupure_exp=True)


def N_approx_stationnaire(gamma, s, gamma_c, K_norm):
    """Approximation analytique N ≈ K_norm · γ^(-s) / (1 + γ/γ_c) (Éq. 2.28)

    Paramètres
    ----------
    K_norm : float
        Constante de normalisation ( = Q0 * T_ad)
    """
    gamma = np.asarray(gamma, dtype=float)
    return K_norm * gamma**(-s) / (1.0 + gamma / gamma_c)