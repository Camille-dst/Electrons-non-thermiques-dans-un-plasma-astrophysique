import numpy as np

"""Injection continue d'électrons Q(γ) en loi de puissance."""


def injection(gamma, s, Q0, gamma_min, gamma_max, coupure_exp=False):
    """Terme source Q(γ) = Q0 · γ^(-s) pour γ_min ≤ γ ≤ γ_max.

    Paramètres
    ----------
    gamma : array_like
        Facteur de Lorentz des électrons.
    s : float
        Indice spectral de l'injection.
    Q0 : float
        Normalisation de l'injection.
    gamma_min, gamma_max : float
        Bornes de l'injection.
    coupure_exp : bool
        Si True, multiplie par exp(-γ/γ_max) (c'est la coupure exponentielle).

    Retunr
    ------
    ndarray
        Valeurs de Q(γ).
    """
    gamma = np.asarray(gamma, dtype=float)
    Q = Q0 * gamma**(-s)
    if coupure_exp:
        Q = Q * np.exp(-gamma / gamma_max)
    Q = np.where((gamma >= gamma_min) & (gamma <= gamma_max), Q, 0.0)
    return Q