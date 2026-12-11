
import numpy as np


def generate_data(n, pi, beta, sigma2, p=1,
                  x_min=-1, x_max=3, random_state=None):
    """
    Generate observations from a mixture of linear regressions.

    Parameters
    ----------
    n : int
        Number of observations.
    pi : ndarray, shape (J,)
        Mixture proportions.
    beta : ndarray, shape (J, p+1)
        Regression coefficients (intercept included).
    sigma2 : ndarray, shape (J,)
        Error variances.
    p : int
        Number of explanatory variables.
    x_min, x_max : float
        Uniform sampling interval for explanatory variables.
    random_state : int, optional
        Random seed.

    Returns
    -------
    X : ndarray, shape (n, p+1)
        Design matrix with intercept.
    y : ndarray, shape (n,)
        Response variable.
    z : ndarray, shape (n,)
        True component assignments.
    """

    rng = np.random.default_rng(random_state)

    J = len(pi)

    assert beta.shape == (J, p + 1)
    assert sigma2.shape == (J,)
    assert np.all(pi >= 0)
    assert np.isclose(pi.sum(), 1)
    assert np.all(sigma2 > 0)

    # 1. Draw component assignments
    c = rng.uniform(0, 1, n)
    z = np.searchsorted(np.cumsum(pi), c)
    z = np.minimum(z, J - 1)

    # 2. Generate explanatory variables
    x = rng.uniform(x_min, x_max, size=(n, p))

    # Add intercept
    X = np.column_stack((np.ones(n), x))

    # 3. Generate response variable
    y = np.empty(n)

    for j in range(J):
        mask = (z == j)

        mean = X[mask] @ beta[j]
        noise = rng.normal(
            loc=0,
            scale=np.sqrt(sigma2[j]),
            size=mask.sum()
        )

        y[mask] = mean + noise

    return X, y, z
