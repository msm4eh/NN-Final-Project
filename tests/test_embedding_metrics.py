"""Tests for src/explain/embedding_metrics.py and scripts/analyse_embeddings.py (issue #17).

Small synthetic data with known answers: no model, no real data.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.analyse_embeddings import main, without_tuwien
from src.explain.embedding_metrics import closest_pairs, probe_folds, probe_score, silhouette, top_confusions
from src.labels import CLASSES

CFG = {"cv_folds": 3, "top_k": 2, "probe_max_iter": 500, "probe_class_weight": "balanced"}


def clusters(centres: np.ndarray, n: int, spread: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` Gaussian points around each centre; returns ``(features, labels)``."""
    rng = np.random.default_rng(seed)
    features = np.concatenate([c + spread * rng.standard_normal((n, centres.shape[1])) for c in centres])
    return features, np.repeat(np.arange(len(centres)), n)


def test_separated_clusters_score_higher_than_mixed():
    centres = 10 * np.eye(3)  # every dimension informative; standardising scales noise-only dimensions up
    separated, labels = clusters(centres, 20, spread=0.5)
    mixed, _ = clusters(centres, 20, spread=20.0)
    sep_score, sep_per_class = silhouette(separated, labels)
    mix_score, _ = silhouette(mixed, labels)
    assert sep_score > 0.5 > mix_score
    assert set(sep_per_class) == {0, 1, 2}
    assert all(s > 0.5 for s in sep_per_class.values())


def test_single_row_class_is_nan():
    features, labels = clusters(10 * np.eye(3, 8), 10, spread=0.5)
    _, per_class = silhouette(np.vstack([features, np.ones((1, 8))]), np.append(labels, 5))
    assert np.isnan(per_class[5]) and not np.isnan(per_class[0])


def test_closest_pair_is_the_one_placed_closest():
    centres = np.array([[0.0, 0], [10, 0], [0, 10], [10.5, 1]])  # 1 and 3 are closest, then 0 and 1
    features, labels = clusters(centres, 15, spread=0.3)
    pairs = closest_pairs(features, labels, k=2)
    assert [p[:2] for p in pairs] == [(1, 3), (0, 1)]
    assert pairs[0][2] < pairs[1][2]


def test_known_confusion_pair_is_found():
    labels = np.repeat([0, 1, 2], 10)
    predictions = labels.copy()
    predictions[[0, 1, 2]] = 2   # three of class 0 predicted as 2
    predictions[[20, 21]] = 0    # two of class 2 predicted as 0
    predictions[10] = 2          # one of class 1 predicted as 2
    top = top_confusions(labels, predictions, k=2)
    assert top[0] == (0, 2, pytest.approx(0.5), 3, 2)
    assert top[1][:2] == (1, 2)


def test_confusion_score_uses_shares_not_counts():
    labels = np.array([0] * 100 + [1] * 10 + [2] * 10)
    predictions = labels.copy()
    predictions[:5] = 1      # 5 of 100 class-0 rows: share 0.05
    predictions[110:113] = 1  # 3 of 10 class-2 rows: share 0.3
    assert top_confusions(labels, predictions, k=1)[0][:2] == (1, 2)


def test_probe_folds_never_split_a_group():
    labels = np.repeat([0, 1, 2], 12)
    groups = np.repeat(np.arange(18), 2)  # two rows per photo, photos never mix classes
    folds = probe_folds(labels, groups, n_splits=3, seed=0)
    assert len(folds) == 3
    for train_idx, test_idx in folds:
        assert not set(groups[train_idx]) & set(groups[test_idx])
    assert sorted(np.concatenate([t for _, t in folds])) == list(range(len(labels)))


def test_probe_scores_separable_data_higher_and_is_reproducible():
    centres = 10 * np.eye(3, 8)
    separated, labels = clusters(centres, 12, spread=0.5)
    noise, _ = clusters(np.zeros((3, 8)), 12, spread=1.0)
    groups = np.repeat(np.arange(18), 2)
    good = probe_score(separated, labels, groups, CFG, seed=0)
    bad = probe_score(noise, labels, groups, CFG, seed=0)
    assert good[0] == pytest.approx(1.0)
    assert bad[0] < good[0]
    assert probe_score(noise, labels, groups, CFG, seed=0) == bad


def test_without_tuwien_drops_rows_and_class():
    data = {"labels": np.array([0, 0, 1, 2]), "source": np.array(["tuwien", "taco_official", "tuwien", "taco_official"])}
    assert list(without_tuwien(data)["labels"]) == [0, 2]
    assert list(without_tuwien(data, drop_class=CLASSES[0])["labels"]) == [2]


def fake_npz(path, features, labels, seed):
    """Write an embeddings_val.npz like scripts/plot_embeddings.py does, with mostly correct predictions."""
    rng = np.random.default_rng(seed)
    predictions = np.where(rng.random(len(labels)) < 0.8, labels, (labels + 1) % len(CLASSES))
    source = np.where(labels == CLASSES.index("madaffald"), "tuwien", "taco_official")
    source[np.flatnonzero(labels == CLASSES.index("madaffald"))[0]] = "taco_official"  # one TACO crop, as in the real val set
    image_id = np.array([f"img{i // 2}" for i in range(len(labels))])
    path.parent.mkdir(parents=True)
    np.savez(path, features=features, labels=labels, predictions=predictions, image_id=image_id, source=source)


def test_main_writes_the_three_csvs(tmp_path):
    n_classes = len(CLASSES)
    pre, labels = clusters(np.zeros((n_classes, 16)), 12, spread=1.0, seed=1)
    tuned, _ = clusters(6 * np.eye(n_classes, 16), 12, spread=1.0, seed=2)
    fake_npz(tmp_path / "imagenet_pretrained" / "embeddings" / "embeddings_val.npz", pre, labels, seed=1)
    fake_npz(tmp_path / "run" / "embeddings" / "embeddings_val.npz", tuned, labels, seed=1)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"train": {"output_dir": str(tmp_path)}, "embeddings": {"seed": 0},
                                      "embedding_analysis": CFG}))

    main(["--run", "run", "--config", str(config)])

    out = tmp_path / "run" / "embedding_analysis"
    summary = pd.read_csv(out / "summary.csv").set_index("model")
    assert summary.loc["run", "silhouette_all"] > summary.loc["imagenet_pretrained", "silhouette_all"]
    assert summary.loc["run", "n_rows_probe_no_tuwien"] == len(labels) - 12  # all madaffald rows dropped
    per_class = pd.read_csv(out / "per_class_silhouette.csv")
    assert list(per_class["class"]) == CLASSES
    assert np.isnan(per_class.set_index("class").loc["madaffald", "run_no_tuwien"])
    pairs = pd.read_csv(out / "pairs.csv")
    assert set(pairs["kind"]) == {"closest_centroids", "top_confusions"}
    assert set(pairs.loc[pairs["kind"] == "top_confusions", "model"]) == {"run"}
    assert len(pairs) == 3 * CFG["top_k"]
