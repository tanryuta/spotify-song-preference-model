"""Validation helpers: repeated artist-grouped CV, paired comparisons, bootstrap intervals, ranking metrics."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, cross_validate


def make_splits(X, y, groups, n_splits: int = 5, repeats: int = 3):
    """Repeated stratified GROUP k-fold. Every model is scored on the SAME folds, so differences are paired."""
    splits = []
    for r in range(repeats):
        splits += list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=100 + r).split(X, y, groups))
    return splits


def score(model, X, y, splits, scoring=("accuracy", "roc_auc"), n_jobs=1):
    cv = cross_validate(model, X, y, cv=splits, scoring=list(scoring), n_jobs=n_jobs)
    return {s: cv["test_" + s] for s in scoring}


def corrected_diff(a, b, n_test_over_n_train: float = 0.25):
    """Mean paired difference (a - b) and its Nadeau-Bengio corrected standard error.

    Folds share training data, so a plain standard error would be too small; the correction
    term (1/k + n_test/n_train) accounts for that overlap.
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    return d.mean(), np.sqrt((1 / k + n_test_over_n_train) * d.var(ddof=1))


def cluster_bootstrap_ci(y, p, groups, metric, n_boot: int = 1000, seed: int = 0):
    """95% interval for a test metric, resampling whole ARTISTS (songs by one artist are not independent)."""
    rng = np.random.RandomState(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    members = {a: np.where(groups == a)[0] for a in np.unique(groups)}
    keys = list(members)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.choice(keys, len(keys))])
        if len(set(y[idx])) == 2:
            vals.append(metric(y[idx], p[idx]))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def precision_at_top(y, p, fraction: float):
    """Share of truly liked songs among the top `fraction` of songs ranked by predicted probability."""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(p))[: max(1, int(len(y) * fraction))]
    return y[top].mean()


def permutation_check(model, X, y, splits, n_permutations: int = 100, scoring: str = "roc_auc",
                      seed: int = 0, n_jobs=None):
    """Score the model on the real labels and on `n_permutations` shuffled copies of them.

    Uses the same (artist-grouped) folds for every run. With no leak, the shuffled scores sit near
    chance (0.5 AUC) and the real score sits far above them. A shuffled score well above chance means
    the folds or features carry information about the labels that is not taste (for example row order).
    The labels are shuffled across all songs, not within artists, so artist-level taste is destroyed too.

    Returns (real score, array of shuffled scores, p-value).
    """
    from sklearn.model_selection import permutation_test_score
    real, perm, p = permutation_test_score(model, X, y, cv=list(splits), n_permutations=n_permutations,
                                           scoring=scoring, random_state=seed, n_jobs=n_jobs)
    return real, perm, p
