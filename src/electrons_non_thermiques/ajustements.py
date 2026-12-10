import numpy as np

"""
Ajustements linéaires log-log d'une distribution (mesure de pentes).

"""


def ajuster_segments_loglog(gamma, y_vals, gamma_c, gamma_min, gamma_max):
    """Ajustements linéaires dans l'espace (log10(γ), log10(y)) sur les
    intervalles entre γ_c, γ_min et γ_max (régime de fast cooling : γ_c < γ_min).

    Retour
    ------
    liste de tuples (nom, x_fit, y_fit, pente, ordonnee_origine, err_pente, err_ordonnee_origine)
    """
    intervalles = [
        ("gamma_c -> gamma_min", gamma_c * 1.2, gamma_min * 0.8),
        ("gamma_min -> gamma_max", gamma_min * 1.2, gamma_max * 0.3),
    ]

    ajustements = []
    log_x = np.log10(gamma)
    log_y = np.log10(np.maximum(y_vals, 1e-300))

    for nom, g_inf, g_sup in intervalles:
        if g_sup > g_inf:
            masque = ((gamma >= g_inf) & (gamma <= g_sup)
                      & np.isfinite(y_vals) & (y_vals > 0))
            n = np.sum(masque)
            if n >= 3:
                (m, b), cov = np.polyfit(log_x[masque], log_y[masque], 1, cov=True)
                err_m, err_b = np.sqrt(np.diag(cov))
                x_fit = np.geomspace(g_inf, g_sup, 100)
                y_fit = 10 ** (m * np.log10(x_fit) + b)
                ajustements.append((nom, x_fit, y_fit, m, b, err_m, err_b))

    return ajustements