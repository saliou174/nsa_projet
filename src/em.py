import numpy as np


def logsumexp(a, axis=1):
    """Numerically stable log(sum(exp(a)))."""
    a_max = np.max(a, axis=axis, keepdims=True)

    result = a_max + np.log(
        np.sum(np.exp(a - a_max), axis=axis, keepdims=True)
    )

    return np.squeeze(result, axis=axis)


def log_joint_density(X, y, pi, beta, sigma2):
    """Matrice (n, J) des log(pi_j * f(y_i | x_i; beta_j, sigma2_j))."""

    n = len(y)
    J = len(pi)

    log_joint = np.empty((n, J))

    with np.errstate(divide="ignore"):
        log_pi = np.log(pi)

    for j in range(J):
        residuals = y - X @ beta[j]

        log_density = -0.5 * (
            np.log(2 * np.pi * sigma2[j])
            + residuals**2 / sigma2[j]
        )

        log_joint[:, j] = log_pi[j] + log_density

    return log_joint


def e_step(X, y, pi, beta, sigma2):
    """
    Retourne (responsabilités, log-vraisemblance observée, log_joint).
    """

    log_joint = log_joint_density(X, y, pi, beta, sigma2)

    log_normalizer = logsumexp(log_joint, axis=1)

    responsibilities = np.exp(log_joint - log_normalizer[:, None])

    log_likelihood = float(np.sum(log_normalizer))

    return responsibilities, log_likelihood, log_joint


def classification_log_likelihood(log_joint):
    """
    Vraisemblance classifiante : chaque observation est affectée à sa
    composante la plus probable. C'est le critère maximisé par CEM.
    """
    return float(np.sum(np.max(log_joint, axis=1)))


def assign_labels(responsibilities, algo, rng):
    """
    Transform posterior probabilities according to the algorithm.

    EM  : keep posterior probabilities.
    CEM : assign each observation to its most likely component.
    SEM : sample a component for each observation (vectorisé).
    """

    n, J = responsibilities.shape

    if algo == "em":
        return responsibilities.copy()

    elif algo == "cem":
        labels = np.argmax(responsibilities, axis=1)

    elif algo == "sem":
        cumulative = np.cumsum(responsibilities, axis=1)
        u = rng.random(n)[:, None]
        labels = (u > cumulative).sum(axis=1)
        labels = np.minimum(labels, J - 1)  # garde-fou numérique

    else:
        raise ValueError("algo must be 'em', 'cem' or 'sem'")

    weights = np.zeros((n, J))
    weights[np.arange(n), labels] = 1

    return weights


def m_step(X, y, weights, beta_old, sigma2_old,
           min_variance=1e-8, min_proportion=None,
           empty_threshold=1e-10, min_effective=None):
    """
    M-step avec protection contre les composantes vides ou dégénérées.

    - Composante avec assez de poids effectif (>= min_effective, par défaut p) :
      mise à jour normale de beta et sigma2.
    - Sinon : beta et sigma2 sont conservés.
    - Les proportions sont plancher à min_proportion puis renormalisées
      (la proportion finale d'une composante vide est donc légèrement
      inférieure à min_proportion).
    """

    n, p = X.shape
    J = weights.shape[1]

    if min_proportion is None:
        min_proportion = 1.0 / n

    if min_proportion <= 0 or J * min_proportion >= 1:
        raise ValueError("Invalid min_proportion.")

    if min_effective is None:
        min_effective = p

    pi = np.zeros(J)
    beta = beta_old.copy()
    sigma2 = sigma2_old.copy()

    for j in range(J):

        w = weights[:, j]
        weight_sum = np.sum(w)

        pi[j] = max(weight_sum / n, min_proportion)

        if weight_sum <= empty_threshold or weight_sum < min_effective:
            # Composante vide / trop peu d'observations effectives
            continue

        # Moindres carrés pondérés
        sqrt_w = np.sqrt(w)

        beta[j], *_ = np.linalg.lstsq(
            X * sqrt_w[:, None],
            y * sqrt_w,
            rcond=None
        )

        residuals = y - X @ beta[j]

        sigma2[j] = max(
            np.sum(w * residuals**2) / weight_sum,
            min_variance
        )

    pi /= pi.sum()

    return pi, beta, sigma2


class MixtureRegression:
    """
    Mélange de régressions linéaires estimé par EM, CEM ou SEM.

    - EM  : arrêt sur la variation relative de la log-vraisemblance observée.
    - CEM : arrêt sur la variation relative de la vraisemblance classifiante.
    - SEM : exactement max_iter itérations (pas de critère d'arrêt) ;
            l'estimateur est la moyenne des itérés après burn-in
            (fraction `burn_in` des itérations).

    Attributs après fit :
        pi_, beta_, sigma2_   estimateurs
        log_likelihood_       log-vraisemblance observée aux estimateurs
        criterion_            critère de sélection des runs
                              (EM : vraisemblance observée,
                               CEM : vraisemblance classifiante,
                               SEM : vraisemblance observée aux paramètres moyennés)
        n_iter_, converged_   (converged_ = None pour SEM)
        n_monotone_violations_ (EM uniquement) : nb de baisses de vraisemblance
    """

    def __init__(
        self,
        algo="em",
        max_iter=1000,
        tol=1e-10,
        burn_in=0.5,
        random_state=None
    ):

        if algo not in ["em", "cem", "sem"]:
            raise ValueError("algo must be 'em', 'cem' or 'sem'")

        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")

        if not 0 <= burn_in < 1:
            raise ValueError("burn_in must be in [0, 1)")

        self.algo = algo
        self.max_iter = int(max_iter)
        self.tol = tol
        self.burn_in = burn_in
        self.random_state = random_state

    def fit(self, X, y, pi_init, beta_init, sigma2_init):

        # Le rng est recréé à chaque fit : résultat reproductible
        rng = np.random.default_rng(self.random_state)

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        pi = np.asarray(pi_init, dtype=float).copy()
        beta = np.asarray(beta_init, dtype=float).copy()
        sigma2 = np.asarray(sigma2_init, dtype=float).copy()

        n, p = X.shape
        J = len(pi)

        if y.shape != (n,):
            raise ValueError("y must have shape (n,)")
        if beta.shape != (J, p):
            raise ValueError(f"beta_init must have shape {(J, p)}")
        if sigma2.shape != (J,):
            raise ValueError("sigma2_init must have shape (J,)")
        if not np.all(pi > 0) or not np.isclose(pi.sum(), 1):
            raise ValueError("pi_init must be positive and sum to 1")
        if not np.all(sigma2 > 0):
            raise ValueError("sigma2_init must be positive")

        use_cll = self.algo == "cem"

        def criterion(ll, log_joint):
            return classification_log_likelihood(log_joint) if use_cll else ll

        responsibilities, ll, log_joint = e_step(X, y, pi, beta, sigma2)
        old_crit = criterion(ll, log_joint)

        self.log_likelihood_history_ = [ll]
        self.criterion_history_ = [old_crit]
        self.n_monotone_violations_ = 0

        converged = False
        iteration = 0

        chain = []
        n_burn = min(int(self.burn_in * self.max_iter), self.max_iter - 1)

        for iteration in range(1, self.max_iter + 1):

            weights = assign_labels(responsibilities, self.algo, rng)

            pi, beta, sigma2 = m_step(X, y, weights, beta, sigma2)

            responsibilities, ll, log_joint = e_step(X, y, pi, beta, sigma2)
            crit = criterion(ll, log_joint)

            self.log_likelihood_history_.append(ll)
            self.criterion_history_.append(crit)

            if self.algo == "sem":
                # Pas de convergence déterministe : on stocke la chaîne
                if iteration > n_burn:
                    chain.append((pi.copy(), beta.copy(), sigma2.copy()))
                continue

            if self.algo == "em" and crit < old_crit - 1e-8 * (1 + abs(old_crit)):
                self.n_monotone_violations_ += 1

            relative_change = abs(crit - old_crit) / (1 + abs(old_crit))

            if relative_change < self.tol:
                converged = True
                break

            old_crit = crit

        if self.algo == "sem":
            # Dernier itéré conservé pour information
            self.last_pi_ = pi
            self.last_beta_ = beta
            self.last_sigma2_ = sigma2

            # Estimateur = moyenne de la chaîne après burn-in
            pi = np.mean([c[0] for c in chain], axis=0)
            beta = np.mean([c[1] for c in chain], axis=0)
            sigma2 = np.mean([c[2] for c in chain], axis=0)

            responsibilities, ll, log_joint = e_step(X, y, pi, beta, sigma2)
            crit = ll
            converged = None  # non applicable

        self.pi_ = pi
        self.beta_ = beta
        self.sigma2_ = sigma2

        self.responsibilities_ = responsibilities
        self.log_likelihood_ = ll
        self.classification_log_likelihood_ = classification_log_likelihood(
            log_joint
        )
        self.criterion_ = crit
        self.n_iter_ = iteration
        self.converged_ = converged

        return self

    def predict_proba(self, X, y):
        """Probabilités a posteriori d'appartenance (dépendent de y)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        responsibilities, _, _ = e_step(
            X, y, self.pi_, self.beta_, self.sigma2_
        )
        return responsibilities

    def classify(self, X, y):
        """Composante la plus probable a posteriori (nécessite y)."""
        return np.argmax(self.predict_proba(X, y), axis=1)

    def predict_y(self, X):
        """Prédiction de l'espérance conditionnelle E[Y | X]."""
        X = np.asarray(X, dtype=float)

        predictions = X @ self.beta_.T

        return predictions @ self.pi_

    def predict_y_dominant_component(self, X):
        """Prédiction avec la régression de plus grande proportion."""
        X = np.asarray(X, dtype=float)
        j = np.argmax(self.pi_)

        return X @ self.beta_[j]