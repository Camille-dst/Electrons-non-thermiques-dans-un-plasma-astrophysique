
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma as fonction_gamma, kve
from constantes import e, c, m_e

"""Rayonnement synchrotron d'une distribution d'électrons N(γ).

Les constantes c1, c2, c3 sont dans la partie 2.2.1 (Synchrotron Radiation)
d'Inoue & Takahara (1996).

"""




c1 = 3 * e / (4 * np.pi * m_e * c)
c2 = (np.sqrt(3) * e**3) / (4 * np.pi * m_e * c**2)
c3 = (np.sqrt(3) * e**3) / (8 * np.pi * m_e**2 * c**2)   # (auto-absorption)


# Comportement asymptotique aux petits x : F(x) ≈ COEFF_PETIT_X · x^(1/3).
# (`quad` devient instable pour x < 1e-5 car K_{5/3}(u) diverge en u → 0.)
COEFF_PETIT_X = 4 * np.pi / (np.sqrt(3) * fonction_gamma(1 / 3)) / 2**(1 / 3)
_X_ASYMPTOTIQUE = 1e-5


def F(x):
    """
    Calcule la fonction synchrotron F(x)
    F(x) = x * int_x à inf de K_{5/3}(u) du (Éq. 2.5) pour x >= 0.
    x : array de forme quelconque

    on a que kve(mu,u) = K_mu(u) exp(u)
    donc K_5/3(u) = kve(5/3,u) exp(-u)
    et I = int_0^inf kve(5/3, x+t) * exp(-t) dt
    et F(x) = x *int_x^inf K(u) du = x * exp(-x) * I

    Paramètres
        ----------
        x : array_like (≥ 0)

    """

    x = np.asarray(x, dtype=float)
    if np.any(x < 0):
        raise ValueError("x doit être >= 0")

    resultat = np.zeros_like(x) 

    for i, x in np.ndenumerate(x):
        if x > 0 :
            I, _ = quad(lambda t: kve(5/3, x + t) * np.exp(-t), 0, np.inf)
            resultat[i] = x * np.exp(-x) * I

    return resultat


# --- Version rapide : F(x) tabulée une fois, puis interpolée ---------------
_X_MIN, _X_MAX = _X_ASYMPTOTIQUE, 700.0
_table = {}


def construire_table():
    x_tab = np.logspace(np.log10(_X_MIN), np.log10(_X_MAX), 2000)
    _table["log_x"] = np.log(x_tab)
    _table["log_F"] = np.log(F(x_tab))


def F_rapide(x):
    """F(x) par interpolation log-log d'une table (calculée au premier appel).

    Beaucoup plus rapide que F.
    Pour x < 1e-5 : F ≈ 2.15 · x^(1/3) ; pour x > 700 : F = 0 (exp(-x) < 1e-300).
    """
    if not _table:
        construire_table()
    x = np.asarray(x, dtype=float)
    resultat = np.zeros_like(x)

    petit = (x > 0) & (x < _X_MIN)
    resultat[petit] = COEFF_PETIT_X * x[petit]**(1 / 3)

    milieu = (x >= _X_MIN) & (x <= _X_MAX)
    resultat[milieu] = np.exp(np.interp(np.log(x[milieu]),
                                        _table["log_x"], _table["log_F"]))
    return resultat


def j_v(nu, gamma, N, B, gamma_min, gamma_max, rapide=True):
    """Émissivité synchrotron j_ν (erg/s/cm³/Hz/sr). 

        j_ν = c2 · B · ∫ N(γ) · F(ν / (c1 · B · γ²)) dγ

    Paramètres
    ----------
    nu : array
        Fréquences (Hz)
    gamma, N : array
        Grille et distribution d'électrons
    B : float
        Champ magnétique
    gamma_min, gamma_max : float
        On n'intègre que sur [γ_min, γ_max]
    rapide : bool
        True : F(x) interpolée (recommandé)
        False : F(x) exacte (plus lent).
    """
    F = F_rapide if rapide else F
    gamma = np.asarray(gamma, dtype=float)
    N = np.asarray(N, dtype=float)

    limite = (gamma >= gamma_min) & (gamma <= gamma_max)
    g = gamma[limite]
    N_g = N[limite]

    nu = np.asarray(nu, dtype=float)
    resultat = np.zeros_like(nu)
    for i, nu_i in enumerate(nu):
        x = nu_i / (c1 * B * g**2)         # argument de F pour chaque γ
        resultat[i] = np.trapezoid(N_g * F(x), g)

    return c2 * B * resultat


def L_v(j_nu, R):
    """Luminosité spectrale L_ν = 4π · V · j_ν
    avec V = 4/3 π R³ le volume de la sphère.

    """
    V = 4.0 / 3.0 * np.pi * R**3
    return 4.0 * np.pi * V * j_nu