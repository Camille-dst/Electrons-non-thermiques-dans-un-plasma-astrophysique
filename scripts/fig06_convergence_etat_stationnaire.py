
import matplotlib.pyplot as plt
import numpy as np

from src.electrons_non_thermiques.analytique import N_distribution_stationnaire
from src.electrons_non_thermiques.parametres import ParametresPlasma
from src.electrons_non_thermiques.solveurs.euler_implicite import solve_euler_implicite
from scripts.chemins import chemin_figure

"""Figure 6 : convergence vers l'état stationnaire en Euler implicite.

On trace N(γ, t)·γ² à plusieurs instants pour vérifier qu'on ne s'arrête pas
trop tôt et que la distribution atteint bien la solution stationnaire.
(permet de repérer l'equilibre)

Lancer depuis la racine du projet :  python3 -m scripts.fig06_convergence_etat_stationnaire

"""


p = ParametresPlasma()
gamma = np.logspace(0, 7, 4000)


def calculer_snapshots(p, gamma):
    """Calcule N(γ) à plusieurs instants (de 0.05 à 5 * T_ad, espacés en log).

    Chaque snapshot repart de N = 0 et simule jusqu'à l'instant voulu.
    Retourne (snapshots, temps_snapshots) avec snapshots = {t (s): N(γ)}.
    """
    temps_snapshots = [0.0] + list(np.logspace(np.log10(0.05 * p.T_ad), np.log10(5.0 * p.T_ad), 5))
    print("Temps de snapshots choisis automatiquement :", [f"{t:.1e}" for t in temps_snapshots])

    snapshots = {0.0: np.zeros(len(gamma))}
    print("Génération des snapshots par appels successifs...")

    for t in temps_snapshots[1:]:
        snapshots[t] = solve_euler_implicite(
            gamma, p.s, p.Q0, p.gamma_min, p.gamma_max, p.K, p.T_ad,
            dt_relatif=0.01, facteur_t_max=t / p.T_ad
        )
        print(f"-> Snapshot capturé pour t = {t:.3e} s")

    return snapshots, temps_snapshots


if __name__ == "__main__":
    snapshots, temps_snapshots = calculer_snapshots(p, gamma)
    N_theo = N_distribution_stationnaire(gamma, p.gamma_c, p.gamma_min, p.gamma_max, p.s, p.Q0, p.K)

    plt.figure(figsize=(10, 6))

    # Dégradé de couleurs du clair (début) au foncé (équilibre)
    couleurs = plt.cm.viridis(np.linspace(0.2, 1.0, len(temps_snapshots)))

    for idx, (t_snap, N_t) in enumerate(snapshots.items()):
        plt.loglog(gamma, N_t * gamma**2, label=rf'Numérique ($t = {t_snap / p.T_ad:.2f}\ t_{{\mathrm{{ad}}}}$)',
                   color=couleurs[idx], lw=2)

    plt.loglog(gamma, N_theo * gamma**2, label='Analytique (Stationnaire)', color='red', ls='--', lw=2)

    plt.axvline(p.gamma_min, color='gray', linestyle=':', label=rf'$\gamma_{{\min}} = {p.gamma_min}$')
    plt.axvline(p.gamma_c, color='orange', linestyle=':', label=rf'$\gamma_c = {p.gamma_c:.2f}$')
    plt.ylim(10, 10e9)
    plt.xlabel(r'Facteur de Lorentz $\gamma$', fontsize=12)
    plt.ylabel(r'$N(\gamma, t) \cdot \gamma^2$ [u.a.]', fontsize=12)
    plt.title("Approche de l'équilibre et convergence vers l'état stationnaire", fontsize=13)
    plt.legend(fontsize=9, loc='upper left')
    plt.tight_layout()
    plt.savefig(chemin_figure('fig06_convergence_etat_stationnaire.png'), dpi=300)
    plt.show()