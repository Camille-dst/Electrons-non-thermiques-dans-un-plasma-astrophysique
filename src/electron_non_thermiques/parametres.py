"""Paramètres du modèle astrophysique et grandeurs physiques qui en découlent."""

from dataclasses import dataclass

import numpy as np

from constantes import sigma_t, m_e, c


@dataclass(frozen=True)
class ParametresPlasma:
    """Paramètres du plasma (unités CGS).

    Pour une étude paramétrique, on crée une copie modifiée :
        from dataclasses import replace
        p = replace(ParametresPlasma(), B=10.0)
    """

    B: float = 1.0           # Champ magnétique [G]
    R: float = 1e16          # Taille de la zone d'émission [cm]
    s: float = 2.0           # Indice spectral de l'injection Q ∝ γ^(-s)
    gamma_min: float = 10.0  # Facteur de Lorentz minimal de l'injection
    gamma_max: float = 1e7   # Facteur de Lorentz maximal de l'injection
    Q0: float = 1.0          # Normalisation de l'injection

    @property
    def u_b(self) -> float:
        """Densité d'énergie magnétique B²/(8π) (erg/cm³)."""
        return self.B**2 / (8 * np.pi)

    @property
    def K(self) -> float:
        """Coefficient de pertes synchrotron : dγ/dt = -K · γ² (s⁻¹)."""
        return (4 * self.u_b * sigma_t) / (3 * m_e * c)

    @property
    def t_ech(self) -> float:
        """Temps d'échappement R/c [s] (ex-`T_ad`)."""
        return self.R / c

    @property
    def gamma_c(self) -> float:
        """Facteur de Lorentz critique γ_c = 1 / (K · t_ad)."""
        return 1.0 / (self.K * self.t_ad)