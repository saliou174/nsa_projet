import logging

import numpy as np

from src.data import generate_data
from src.em import MixtureRegression
from src.metrics import (
    align_components,
    bias,
    mse,
    rmsep,
    mrsep,
    mean_iterations,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
ALGORITHMS = ["em", "cem", "sem"]


def random_initialization(X, y, J, rng):
    """Construit une initialisation à partir d'une partition aléatoire."""

    n, p = X.shape

    # Chaque composante reçoit au moins p + 1 observations pour que
    # les moindres carrés soient identifiables (résidus non nuls).
    min_size = p + 1
    if n < J * min_size:
        raise ValueError("Pas assez d'observations pour initialiser J composantes")

    labels = np.empty(n, dtype=int)
    labels[: J * min_size] = np.tile(np.arange(J), min_size)
    labels[J * min_size:] = rng.integers(0, J, size=n - J * min_size)
    rng.shuffle(labels)

    beta = np.zeros((J, p))
    sigma2 = np.zeros(J)

    for j in range(J):
        mask = labels == j

        X_j = X[mask]
        y_j = y[mask]

        beta[j], *_ = np.linalg.lstsq(X_j, y_j, rcond=None)

        residuals = y_j - X_j @ beta[j]

        sigma2[j] = max(np.mean(residuals**2), 1e-4)

    pi = np.bincount(labels, minlength=J) / n

    return pi, beta, sigma2


def fit_model(algo, X, y, init_strategy,
              pi_true, beta_true, sigma2_true,
              n_random_init=5, max_iter=1000,
              tol=1e-10, random_state=None):
    """
    Ajuste un modèle. Avec init "random", garde le meilleur run selon
    model.criterion_ (vraisemblance observée pour EM/SEM,
    vraisemblance classifiante pour CEM).
    """

    rng = np.random.default_rng(random_state)

    best_model = None
    best_criterion = -np.inf

    if init_strategy == "true":
        n_runs = 1
    elif init_strategy == "random":
        n_runs = n_random_init
    else:
        raise ValueError("Unknown initialization strategy")

    for _ in range(n_runs):

        if init_strategy == "true":
            pi_init = np.array(pi_true, dtype=float)
            beta_init = np.array(beta_true, dtype=float)
            sigma2_init = np.array(sigma2_true, dtype=float)
        else:
            pi_init, beta_init, sigma2_init = random_initialization(
                X, y, len(pi_true), rng
            )

        model = MixtureRegression(
            algo=algo,
            max_iter=max_iter,
            tol=tol,
            random_state=rng.integers(0, 2**32)
        )

        try:
            model.fit(
                X, y,
                pi_init=pi_init,
                beta_init=beta_init,
                sigma2_init=sigma2_init
            )
        except np.linalg.LinAlgError:
            continue

        criterion = model.criterion_

        if np.isfinite(criterion) and criterion > best_criterion:
            best_criterion = criterion
            best_model = model

    if best_model is None:
        raise RuntimeError(f"Aucun run valide pour l'algorithme {algo}")

    return best_model


def make_folds(n, K, rng):
    """Partition aléatoire de {0..n-1} en K plis."""
    return np.array_split(rng.permutation(n), K)


def cross_validation(X, y, folds, fold_seeds, algo,
                     init_strategy, pi_true, beta_true, sigma2_true,
                     n_random_init=20, max_iter=1000, tol=1e-10,
                     sem_iters=None):
    """
    RMSEP par validation croisée sur des plis FOURNIS (identiques pour
    tous les algorithmes) avec des graines par pli communes.

    Pour SEM, sem_iters[k] est le nombre d'itérations d'EM sur le pli k
    (renvoyé par l'appel avec algo="em").

    Retourne (rmsep, liste des n_iter_ par pli).
    """

    n = len(y)
    K = len(folds)

    predictions = np.empty(n)
    n_iters = []

    for k in range(K):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[i] for i in range(K) if i != k])

        if algo == "sem":
            if sem_iters is None:
                raise ValueError("sem_iters requis pour algo='sem'")
            iters = max(1, int(sem_iters[k]))
        else:
            iters = max_iter

        model = fit_model(
            algo, X[train_idx], y[train_idx],
            init_strategy, pi_true, beta_true, sigma2_true,
            n_random_init=n_random_init,
            max_iter=iters,
            tol=tol,
            random_state=fold_seeds[k],
        )

        n_iters.append(model.n_iter_)
        predictions[test_idx] = model.predict_y(X[test_idx])

    return rmsep(y, predictions), n_iters


def run_trial(n, pi_true, beta_true, sigma2_true,
              init_strategy="true", n_random_init=20,
              K=5, max_iter=1000, tol=1e-10,
              random_state=None):
    """
    Exécute une réplication complète :
    génération, estimation et validation croisée.
    """

    rng = np.random.default_rng(random_state)

    X, y, _z = generate_data(
        n=n,
        pi=pi_true,
        beta=beta_true,
        sigma2=sigma2_true,
        p=beta_true.shape[1] - 1,
        x_min=-1,
        x_max=3,
        random_state=rng.integers(0, 2**32),
    )

    if X.shape[1] != beta_true.shape[1]:
        raise ValueError(
            f"X a {X.shape[1]} colonnes, beta_true en attend {beta_true.shape[1]}"
        )

    init_kw = dict(
        init_strategy=init_strategy,
        pi_true=pi_true,
        beta_true=beta_true,
        sigma2_true=sigma2_true,
    )

    # Même graine pour les trois algorithmes (mêmes initialisations)
    fit_seed = rng.integers(0, 2**32)

    # Étape 2 : ajustement sur toutes les données
    em_model = fit_model(
        "em", X, y, n_random_init=n_random_init,
        max_iter=max_iter, tol=tol, random_state=fit_seed, **init_kw
    )
    cem_model = fit_model(
        "cem", X, y, n_random_init=n_random_init,
        max_iter=max_iter, tol=tol, random_state=fit_seed, **init_kw
    )
    sem_model = fit_model(
        "sem", X, y, n_random_init=n_random_init,
        max_iter=max(1, em_model.n_iter_), tol=tol,
        random_state=fit_seed, **init_kw
    )

    models = {"em": em_model, "cem": cem_model, "sem": sem_model}

    estimates = {}
    iterations = {}

    for algo, model in models.items():
        logger.debug(
            "%s | pi=%s | iterations=%s | converged=%s",
            algo.upper(), model.pi_, model.n_iter_, model.converged_
        )

        pi_hat, beta_hat, sigma2_hat = align_components(
            model.pi_, model.beta_, model.sigma2_,
            pi_true, beta_true, sigma2_true,
            X,
        )

        estimates[algo] = {"pi": pi_hat, "beta": beta_hat, "sigma2": sigma2_hat}
        iterations[algo] = model.n_iter_

    # Étape 3 : validation croisée avec plis et graines COMMUNS
    folds = make_folds(n, K, rng)
    fold_seeds = rng.integers(0, 2**32, size=K)

    cv_kw = dict(
        n_random_init=n_random_init, max_iter=max_iter, tol=tol, **init_kw
    )

    prediction_errors = {}

    prediction_errors["em"], em_fold_iters = cross_validation(
        X, y, folds, fold_seeds, "em", **cv_kw
    )
    prediction_errors["cem"], _ = cross_validation(
        X, y, folds, fold_seeds, "cem", **cv_kw
    )
    prediction_errors["sem"], _ = cross_validation(
        X, y, folds, fold_seeds, "sem", sem_iters=em_fold_iters, **cv_kw
    )

    return {
        "estimates": estimates,
        "iterations": iterations,
        "prediction_errors": prediction_errors,
    }


def run_simulation(n, pi_true, beta_true, sigma2_true,
                   init_strategy="true", n_random_init=20,
                   n_trials=200, K=5, max_iter=1000,
                   tol=1e-10, random_state=42):
    """
    Répète les expériences n_trials fois et calcule
    les métriques finales pour chaque algorithme.
    """

    pi_true = np.asarray(pi_true, dtype=float)
    beta_true = np.asarray(beta_true, dtype=float)
    sigma2_true = np.asarray(sigma2_true, dtype=float)

    rng = np.random.default_rng(random_state)

    results = {
        algo: {"pi": [], "beta": [], "sigma2": [], "iterations": [], "rmsep": []}
        for algo in ALGORITHMS
    }

    for trial in range(n_trials):

        logger.info("Réplication %d/%d", trial + 1, n_trials)

        trial_result = run_trial(
            n=n,
            pi_true=pi_true,
            beta_true=beta_true,
            sigma2_true=sigma2_true,
            init_strategy=init_strategy,
            n_random_init=n_random_init,
            K=K,
            max_iter=max_iter,
            tol=tol,
            random_state=rng.integers(0, 2**32),
        )

        for algo in ALGORITHMS:
            estimates = trial_result["estimates"][algo]

            results[algo]["pi"].append(estimates["pi"])
            results[algo]["beta"].append(estimates["beta"])
            results[algo]["sigma2"].append(estimates["sigma2"])
            results[algo]["iterations"].append(trial_result["iterations"][algo])
            results[algo]["rmsep"].append(trial_result["prediction_errors"][algo])

    summary = {}

    for algo in ALGORITHMS:
        pi_est = np.asarray(results[algo]["pi"])
        beta_est = np.asarray(results[algo]["beta"])
        sigma2_est = np.asarray(results[algo]["sigma2"])

        summary[algo] = {
            "mean_iterations": mean_iterations(results[algo]["iterations"]),
            "bias_pi": bias(pi_est, pi_true),
            "mse_pi": mse(pi_est, pi_true),
            "bias_beta": bias(beta_est, beta_true),
            "mse_beta": mse(beta_est, beta_true),
            "bias_sigma2": bias(sigma2_est, sigma2_true),
            "mse_sigma2": mse(sigma2_est, sigma2_true),
            "mrsep": mrsep(results[algo]["rmsep"]),
        }

    return summary, results