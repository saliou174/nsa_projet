
import numpy as np
from scipy.optimize import linear_sum_assignment


def align_components(
    pi_est,
    beta_est,
    sigma2_est,
    pi_true,
    beta_true,
    sigma2_true,
    X_ref,
):
    """
    Aligne les composantes estimées sur les vraies composantes.

    Parameters
    ----------
    pi_est : array, shape (J,)
        Proportions estimées.
    beta_est : array, shape (J, p+1)
        Coefficients estimés.
    sigma2_est : array, shape (J,)
        Variances estimées.

    pi_true, beta_true, sigma2_true :
        Paramètres réels du modèle.

    X_ref : array, shape (n_ref, p+1)
        Matrice de référence pour comparer les fonctions de régression.
        Elle doit contenir une colonne de 1 pour l'intercept.

    Returns
    -------
    pi_aligned, beta_aligned, sigma2_aligned
        Paramètres estimés réordonnés selon les vraies composantes.
    """

    J = len(pi_true)

    # Moyennes prédites par chaque composante sur les mêmes observations
    mu_est = X_ref @ beta_est.T
    mu_true = X_ref @ beta_true.T

    # Échelle commune pour rendre les distances comparables
    y_scale = max(np.var(mu_true), 1e-8)

    # Matrice des coûts : ligne j = composante estimée,
    # colonne k = vraie composante
    cost = np.zeros((J, J))

    for j in range(J):
        for k in range(J):

            # Distance entre les fonctions de régression
            mean_cost = np.mean((mu_est[:, j] - mu_true[:, k]) ** 2)
            mean_cost /= y_scale

            # Distance entre les variances (échelle logarithmique)
            variance_cost = (
                np.log(sigma2_est[j]) - np.log(sigma2_true[k])
            ) ** 2

            # Distance entre les proportions
            proportion_cost = (pi_est[j] - pi_true[k]) ** 2

            cost[j, k] = (
                mean_cost
                + variance_cost
                + proportion_cost
            )

    # Recherche de la permutation optimale
    estimated_indices, true_indices = linear_sum_assignment(cost)

    # Réorganisation dans l'ordre des vraies composantes
    permutation = np.empty(J, dtype=int)
    permutation[true_indices] = estimated_indices

    pi_aligned = pi_est[permutation]
    beta_aligned = beta_est[permutation]
    sigma2_aligned = sigma2_est[permutation]

    return pi_aligned, beta_aligned, sigma2_aligned


def bias(estimates, true_values):
    """Biais empirique, après alignement des composantes."""
    return np.mean(estimates - true_values, axis=0)


def mse(estimates, true_values):
    """Erreur quadratique moyenne, après alignement."""
    return np.mean((estimates - true_values) ** 2, axis=0)


def rmsep(y_true, y_pred):
    """Root Mean Squared Error of Prediction."""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mrsep(rmsep_values):
    """Moyenne des RMSEP sur les réplications."""
    return np.mean(rmsep_values)


def mean_iterations(iterations):
    """Nombre moyen d'itérations."""
    return np.mean(iterations)
