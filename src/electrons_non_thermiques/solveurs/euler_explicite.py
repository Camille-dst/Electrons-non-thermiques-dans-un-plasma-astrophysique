
import numpy as np
from ..injections import injection

'''
Résolution de la ditribution d'électrons avec le terme de cooling 
selon l'équation résolue (Ghisellini 2013, Eq. 3.2) :
∂N/∂t = -∂/∂γ [γ̇ N] + Q(γ) - N / T_ad      avec γ̇ = -K γ²
 
Avec refroidissement=False, on résout seulement ∂N/∂t = Q(γ) - N / T_ad
(cas sans pertes synchrotron).
'''


def solve_euler_explicite(gamma, s, Q0, gamma_min, gamma_max, K, T_ad,
                             safety_factor=0.5, facteur_t_max=5.0,
                             cooling=True, coupure_exp=False,
                             test_CFL=True):

    """Résout l'évolution de N(γ) par le schéma Euler explicite.

    Paramètres
    ----------
    gamma : array
        Grille de facteurs de Lorentz
    s, Q0, gamma_min, gamma_max :
        Paramètres de l'injection 
    K : float
        Coefficient de pertes synchrotron (s⁻¹).
    T_ad : float
        Temps d'échappement R/c (s).
    security_factor : float
        dt = security_factor · dt_CFL. Doit être < 1 pour la stabilité de l'intégration
    facteur_t_max : float
        durée simulée : t_max = facteur_t_max · T_ad.
    cooling : bool
        False : on supprime le terme de pertes synchrotron (le terme de cooling).
    coupure_exp : bool
        True : injection avec coupure exponentielle exp(-γ/γ_max).
    test_CFL : bool
        Affiche le pas de temps, le nombre de pas et le test CFL.

    Retour
    ------
    N : array
        Distribution N(γ) à t = t_max.
    """
    gamma = np.asarray(gamma, dtype=float)
    Q = injection(gamma, s, Q0, gamma_min, gamma_max, coupure_exp)

    t_max = facteur_t_max * T_ad          # Temps de simulation total [s]
    dgamma = np.diff(gamma)

    if cooling:
        # Condition CFL : dt < min(dγ /K γ²) pour la stabilité
        gamma_perte = K * gamma[:-1]**2
        dt_cfl_max = np.min(dgamma / gamma_perte)
        dt = safety_factor * dt_cfl_max
        if test_CFL:
            print("le pas de temps CFL est :", dt_cfl_max, "s")
            print("le pas de temps choisi est :", dt, "s")
        if dt >= dt_cfl_max:
            print("WARNING : dt dépasse la limite CFL, le schéma est instable.")
            print("Réduire safety_factor (< 1), par ex. 0.5.")
        elif test_CFL:
            print("Condition CFL respectée : la simulation sera stable.")
    else:
        dt = 0.05 * T_ad                  # Pas de temps (s)

    n_steps = int(t_max / dt)

    if test_CFL:
        print("le nombre de steps est", n_steps)

    N = np.zeros_like(gamma)               # Initialisation du terme de cooling
    coeff_perte = K * gamma**2             # γ̇ en chaque point

    # Euler explicite
    for _ in range(n_steps):
        if cooling:
            F = -coeff_perte * N           # Flux de l'énergie F = γ̇ · N
            dF_dgamma = np.empty_like(gamma)
            # Gradient décentrée : (F[i+1] - F[i]) / (γ[i+1] - γ[i])
            dF_dgamma[:-1] = np.diff(F) / dgamma
            # Condition au bord : F = 0 
            dF_dgamma[-1] = (0.0 - F[-1]) / dgamma[-1]
            dN_dt = -dF_dgamma + Q - N / T_ad # equation diff
        else:
            dN_dt = Q - N / T_ad
        N += dN_dt * dt                    # Mise à jour de N

    return N