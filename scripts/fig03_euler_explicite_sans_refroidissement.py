
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.injections import injection
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_explicite import solve_euler_explicite
from scripts.chemins import chemin_figure

"""Figure 3 : distribution d'électrons en euler explicite sans refroidissement .

Équation : ∂N/∂t = Q(γ) - N/T_ad.  L'asymptote est N = Q · T_ad.

Lancer depuis la racine du projet :  python3 -m scripts.fig03_euler_explicite_sans_refroidissement

"""


p = ParametresPlasma()
gamma = np.logspace(0, 7, 400)

# Temps d'observation, en unités de T_ad
temps_a_tracer = [0.1, 0.5, 1.0, 3.0, 5.0]

if __name__ == "__main__":
    plt.figure(figsize=(8, 5))

    for facteur_t in temps_a_tracer:
        N = solve_euler_explicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            facteur_t_max=facteur_t, cooling=False, test_CFL=False
        )
        plt.loglog(gamma, N, label=rf'$t = {facteur_t:.1f} \ T_{{\text{{ad}}}}$')

    # N contient ici le dernier résultat : t = 5 T_ad
    t_max_facteur = temps_a_tracer[-1]
    Q = injection(gamma, p.s, p.Q0, p.gamma_min, p.gamma_max)
    N_asymptote = Q * p.T_ad * (1.0 - np.exp(-t_max_facteur))  # solution exacte pour comparaison

    plt.loglog(gamma, N, label='Euler explicite (numérique)', color='navy', lw=2)
    plt.loglog(gamma, N_asymptote, label=r'Asymptote $Q(\gamma) \cdot T_{{\text{ad}}}$', color='crimson', ls='--')

    plt.xlabel(r'$\gamma$')
    plt.ylabel(r'$N(\gamma)')
    plt.title('Résolution sans refroidissement (Euler explicite)')
    plt.legend()
    plt.savefig(chemin_figure('fig03_sans_refroidissement.png'), dpi=300)
    plt.show()