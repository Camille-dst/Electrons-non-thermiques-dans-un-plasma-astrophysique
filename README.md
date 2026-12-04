# Electrons-non-thermiques-dans-un-plasma-astrophysique

Projet de physique numérique (M1) — Université Paris Cité  
**Encadrant :** Matteo Cerruti  
Rapport complet : [docs/rapport.pdf](docs/rapport.pdf)

## Description du projet
Ce projet vise à résoudre numériquement l'équation d'évolution de la distribution en énergie $N(\gamma, t)$ d'électrons relativistes dans un plasma astrophysique soumis à un refroidissement synchrotron et un échappement depuis zone d'émission.


> Projet universitaire. Les paramètres et l'API peuvent évoluer.

## Équation résolue
$$\frac{\partial N(\gamma, t)}{\partial t} = - \frac{\partial}{\partial \gamma} \left[ \dot{\gamma}_{\text{cool}} N(\gamma, t) \right] + Q(\gamma) - \frac{N(\gamma, t)}{t_{\text{esc}}}$$

Sous l'hypothèse $u_{\text{soft}} = 0$, le terme de refroidissement est  donc seulement dû au rayonnement synchrotron :
$$\dot{\gamma}_{\text{cool}} = - \beta \gamma^2 = - \frac{4}{3} \frac{\sigma_T c}{m_e c^2} u_B \gamma^2$$


- `k = 4 σ_T u_B / (3 m_e c)` : coefficient de pertes synchrotron (`γ̇ = −k γ²`)
- `Q(γ) = Q₀ γ^−s` pour `γ_min ≤ γ ≤ γ_max` : injection
- `T_ad = R / c` : temps d'échappement
- `γ_c = 1 / (k T_ad)` : facteur de Lorentz critique (cassure du spectre)

Solution stationnaire :
N(γ) = 1/(kγ²) ∫_γ^γmax Q(γ') exp[−γ_c(1/γ − 1/γ')] dγ'

## Fonctionnalités

- Injection en loi de puissance (avec et sans coupure exponentielle)
- Schémas d'Euler explicite (upwind, condition CFL) et implicite
- Solution analytique stationnaire et approximation (Éq. 2.28) pour validation
- Etudes de l'évolution vers l'état stationnaire
- Études paramétriques : champ magnétique B, taille R, indice s
- Etude detaillé du pile-up
- Spectre de photons synchrotron

## Installation

    pip install -r requirements.txt

Dépendances : `numpy`, `scipy`, `matplotlib`, `pytest`.

## Démarrage rapide

    # Convergence vers l'état stationnaire
    python -m scripts.fig06_convergence_etat_stationnaire

    # Tests automatiques
    pytest

    from electrons_non_thermiques.parametres import ParametresPlasma
    from electrons_non_thermiques.solveurs.euler_implicite import resoudre_euler_implicite
    import numpy as np

    p = ParametresPlasma(B=1.0, R=1e16, s=2.0)
    gamma = np.logspace(0, 7, 400)
    N = resoudre_euler_implicite(gamma, p)

## Configuration

Tous les paramètres sont dans `ParametresPlasma`
(`src/electrons_non_thermiques/parametres.py`) :

| Paramètre | Signification | Défaut |
|---|---|---|
| `B` | champ magnétique [G] | 1 |
| `R` | taille de la région [cm] | 1e16 |
| `s` | indice spectral d'injection | 2 |
| `gamma_min`, `gamma_max` | bornes de l'injection | 10, 1e7 |

## Organisation du dépôt

```text
electrons-non-thermiques/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── rapport.pdf
├── src/
│   └── electrons_non_thermiques/
│       ├── __init__.py
│       ├── constantes.py        # constantes physiques (unités CGS)
│       ├── parametres.py        # classe ParametresPlasma (B, R, s, ...)
│       ├── injection.py         # Q(γ) : loi de puissance + coupure exponentielle
│       ├── analytique.py        # solution stationnaire + approximation (Éq. 2.28)
│       ├── solveurs/
│       │   ├── euler_explicite.py   # option refroidissement=False
│       │   └── euler_implicite.py
│       ├── synchrotron.py       # fonction F(x), émissivité
│       └── photons.py           # n_ν(ν), n(ε)
├── scripts/                     # un script = une figure du rapport
├── tests/                       # tests pytest
├── notebooks/
└── figures/

````markdown
## Reproduire les figures du rapport

| Figure du rapport | Script | Sortie |
|---|---|---|
| Fig. 1 | `scripts/fig01_...py` | `figures/fig01_....png` |
| ... | ... | ... |

## Résultats principaux

(2-3 figures clés avec une phrase d'interprétation chacune)

## Validation

- Comparaison numérique / analytique (erreur relative < 5 %)
- Respect de la condition CFL (schéma explicite)
- Conservation du nombre de particules

## Limites et pistes

Pas d'auto-absorption synchrotron, pas de Compton inverse, milieu homogène, échappement à taux constant.


## Références bibliographiques
1. **G. Ghisellini (2013)**, *Radiative Processes in High Energy Astrophysics*, Springer.  
   [Article arXiv (abs/1202.5949)](https://arxiv.org/abs/1202.5949)
2. **S. Inoue & F. Takahara (1996)**, *ApJ 463, 555*.  
   [PDF ADS Harvard](https://articles.adsabs.harvard.edu/pdf/1996ApJ...463..555I)
3. **Sari, Re'em. Piran, Tsvi.Narayan (1998)**, *
    [Article arXiv] (arXiv:astro-ph/9712005 )