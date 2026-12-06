import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kve    #on importe kve
from scipy.integrate import quad

from constant import e, c, m_e , h_planck, B 

'''
les valeurs des constantes c1,c2,c3 sont a retouvé dans la partie
2.2.1 synchrotron Radiation de susumu/takahara
'''

c1 = 3*e/(4*np.pi*m_e*c)
c2 = (np.sqrt(3)*e**3)/(4*np.pi*m_e*c**2)
c3 = (np.sqrt(3)*e**3)/(8*np.pi*m_e**2*c**2)

def F(x):
    """
    Calcule F(x) = x * int_x à inf de K_{5/3}(u) du (Éq. 2.5) pour x >= 0.
    x : array de forme quelconque

    on a que kve(mu,u) = K_mu(u) exp(u)
    donc K_5/3(u) = kve(5/3,u) exp(-u)
    et donc I = int_0^inf kve(5/3, x+t) * exp(-t) dt
    et F(x) = x *int_x^inf K(u) du = x * exp(-x) * I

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


def j_v(nu, gamma, N, B, gamma_min, gamma_max):

    '''
    emission synchotron de la forme: 
    j_nu = c2 * B * int N(gamma) * F(nu / (c1*B*gamma^2)) dgamma
    
    nu    : fréquence
    N : N_gamma calculer avec sois N_analytical_pure sois N_analytical_intégrale

    '''

    limite = (gamma >= gamma_min) & (gamma <= gamma_max) #on garde entre gamma_min et gamma_max
    g = gamma[limite]
    N = N[limite]

    resultat = np.zeros_like(nu, dtype = float)

    for i, nu in enumerate(nu):
        x = nu / (c1 * B * g**2)        # argument de F pour chaque gamma
        resultat[i] = np.trapezoid(N * F(x), g)

    return c2 * B * resultat

def L_v(j_v, R):
    """
    Calcule la luminosité spectrale L_v à partir de l'émissivité j_v.
    L_v = 4 * pi * R^2 * j_v
    """
    V = 4/3 * np.pi * R**3  # Volume de la sphère

    return 4 * np.pi *V * j_v