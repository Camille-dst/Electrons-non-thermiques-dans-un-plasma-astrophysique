import numpy as np
from scipy.linalg import solve_banded
from ..injections import injection




""" Résolution de N(γ, t) par le schéma d'Euler implicite

À chaque pas, on résout A · N^(n+1) = N^n + dt · Q avec A bidiagonale supérieure :
    A[i, i]   = 1 + dt · K γ_i² / Δγ_i + 1 / T_ad)
    A[i, i+1] =   - dt ·  K γ_{i+1}² / Δγ_i
Le schéma est inconditionnellement stable : pas de condition CFL dans ce cas.

"""


def solve_euler_implicite(gamma, s, Q0, gamma_min, gamma_max, K, T_ad,
                             dt_relatif=0.05, facteur_t_max=5.0,
                             precision=1e-8, coupure_exp=False):
    
    """Résout l'évolution de N(γ) par Euler implicite jusqu'à l'état stationnaire.

    Paramètres
    ----------
    gamma : array
        Grille de facteurs de Lorentz
    s, Q0, gamma_min, gamma_max :
        Paramètres de l'injection 
    K : float
        Coefficient de pertes synchrotron  (s⁻¹).
    T_ad : float
        Temps d'échappement R/c (s).
    dt_relatif : float
        Pas de temps dt = dt_relatif · T_ad
    facteur_t_max : float
        Durée maximale : t_max = facteur_t_max · T_ad.
    precision : float
        Arrêt anticipé si max|N^(n+1) - N^n| / max(N) < tolerance
        (état stationnaire atteint).
    coupure_exp : bool
        True : injection avec coupure exponentielle exp(-γ/γ_max).

    Return
    ------
    N : array
        Distribution N(γ) à t = t_max (ou à l'état stationnaire si atteint avant).
    """
    gamma = np.asarray(gamma, dtype=float)
    n = len(gamma)
    N = np.zeros(n)                        # État initial vide

    Q = injection(gamma, s, Q0, gamma_min, gamma_max, coupure_exp)

    dt = dt_relatif * T_ad
    t_max = facteur_t_max * T_ad

    # Construction de la matrice A (constante car dt fixe), stockée en format
    # bandes pour scipy.linalg.solve_banded a la place de linalg.solve car matrice 
    # bidiagonale supérieure donc on épargne des calculs inutiles.:
    #   ab[1, i]   = A[i, i]       (diagonale)
    #   ab[0, i+1] = A[i, i+1]     (sur-diagonale)
    #O(n)

    dgamma = np.diff(gamma)
    coeff_perte = K * gamma**2

    ab = np.zeros((2, n))
    ab[1, :-1] = 1.0 + dt * (coeff_perte[:-1] / dgamma + 1.0 / T_ad)
    ab[0, 1:] = -dt * coeff_perte[1:] / dgamma
    # Condition au bord (dernier point) 
    ab[1, -1] = 1.0 + dt * (coeff_perte[-1] / dgamma[-1] + 1.0 / T_ad)

    # Boucle temporelle vers l'état stationnaire
    t = 0.0
    while t < t_max:
        b = N + dt * Q                     # Termes connus au temps n
        N_nouveau = solve_banded((0, 1), ab, b)

        # Arrêt si l'état stationnaire est atteint
        if np.max(np.abs(N_nouveau - N)) < precision * np.max(N_nouveau):
            N = N_nouveau
            break

        N = N_nouveau
        t += dt

    return N