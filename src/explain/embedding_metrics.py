"""Numbers for the embedding plots: separation, closest classes, confusions, linear probe (issue #17).

Every measure standardises the features with ``StandardScaler`` first (D-23); the probe does it
inside each fold. Settings and their reasons: ``embedding_analysis`` in ``configs/default.yaml``, D-25.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, silhouette_samples
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def silhouette(features: np.ndarray, labels: np.ndarray) -> tuple[float, dict[int, float]]:
    """Silhouette score of the classes in the standardised feature space (Euclidean, all dimensions).

    Args:
        features: Array ``(N, D)``.
        labels: Class id of each row, at least two classes.

    Returns:
        ``(overall, per_class)``: mean score over all rows, and the mean score of each class id
        present. A class with a single row gets ``nan``, because its score is undefined
        (scikit-learn sets it to 0, which still counts in ``overall``).
    """
    scores = silhouette_samples(StandardScaler().fit_transform(features), labels, metric="euclidean")
    per_class = {}
    for c in np.unique(labels):
        mask = labels == c
        per_class[int(c)] = float(scores[mask].mean()) if mask.sum() > 1 else float("nan")
    return float(scores.mean()), per_class


def closest_pairs(features: np.ndarray, labels: np.ndarray, k: int) -> list[tuple[int, int, float]]:
    """The ``k`` class pairs whose centroids are closest in the standardised feature space.

    Args:
        features: Array ``(N, D)``.
        labels: Class id of each row.
        k: Number of pairs to return.

    Returns:
        ``(class_a, class_b, distance)`` with ``class_a < class_b``, closest first; Euclidean
        distance between the class means.
    """
    scaled = StandardScaler().fit_transform(features)
    classes = np.unique(labels)
    centroids = {int(c): scaled[labels == c].mean(axis=0) for c in classes}
    pairs = [(a, b, float(np.linalg.norm(centroids[a] - centroids[b]))) for a, b in combinations(centroids, 2)]
    return sorted(pairs, key=lambda p: (p[2], p[0], p[1]))[:k]


def top_confusions(labels: np.ndarray, predictions: np.ndarray, k: int) -> list[tuple[int, int, float, int, int]]:
    """The ``k`` class pairs the model confuses most, counting both directions.

    A pair's score is the share of true ``a`` predicted as ``b`` plus the share of true ``b``
    predicted as ``a``, so large classes do not dominate.

    Args:
        labels: True class id of each row.
        predictions: Predicted class id of each row.
        k: Number of pairs to return.

    Returns:
        ``(class_a, class_b, score, count_a_as_b, count_b_as_a)`` with ``class_a < class_b``,
        highest score first, over the classes in ``labels``.
    """
    classes = np.unique(labels)
    cm = confusion_matrix(labels, predictions, labels=classes)
    support = cm.sum(axis=1)
    pairs = []
    for i, j in combinations(range(len(classes)), 2):
        score = cm[i, j] / support[i] + cm[j, i] / support[j]
        pairs.append((int(classes[i]), int(classes[j]), float(score), int(cm[i, j]), int(cm[j, i])))
    return sorted(pairs, key=lambda p: (-p[2], p[0], p[1]))[:k]


def probe_folds(labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds stratified by class and grouped by photo (D-12).

    Args:
        labels: Class id of each row.
        groups: Group of each row (``image_id``); a group never ends up in two folds.
        n_splits: Number of folds.
        seed: Shuffling seed.

    Returns:
        ``(train_idx, test_idx)`` index arrays, one pair per fold.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def probe_score(features: np.ndarray, labels: np.ndarray, groups: np.ndarray, cfg: dict, seed: int) -> tuple[float, float]:
    """Macro-F1 of a logistic-regression probe under grouped cross-validation.

    Scaling is fitted on each training fold only. Macro-F1 averages over every class in
    ``labels`` in every fold (``zero_division=0``), so folds that miss a small class stay comparable.

    Args:
        features: Array ``(N, D)``.
        labels: Class id of each row.
        groups: ``image_id`` of each row.
        cfg: The ``embedding_analysis`` config section (``cv_folds``, ``probe_max_iter``, ``probe_class_weight``).
        seed: Seed for the folds and the classifier.

    Returns:
        ``(mean, std)`` of macro-F1 over the folds.
    """
    classes = np.unique(labels)
    scores = []
    for train_idx, test_idx in probe_folds(labels, groups, cfg["cv_folds"], seed):
        probe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=cfg["probe_max_iter"], class_weight=cfg["probe_class_weight"], random_state=seed),
        )
        probe.fit(features[train_idx], labels[train_idx])
        predicted = probe.predict(features[test_idx])
        scores.append(f1_score(labels[test_idx], predicted, labels=classes, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))
