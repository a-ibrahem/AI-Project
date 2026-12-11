import numpy as np
import pytest
from sklearn.datasets import make_classification

from source.algorithms.fitness_tuning import fitness as fitness_module
from source.algorithms.fitness_tuning.fitness import make_fitness


@pytest.fixture
def sample_xy():
    return make_classification(
        n_samples=120,
        n_features=11,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )


def test_all_zero_chromosome_returns_zero(sample_xy):
    X, y = sample_xy
    fit_fn = make_fitness(X, y, alpha=0.9, cv=3, random_state=42)
    assert fit_fn(np.zeros(X.shape[1], dtype=int)) == 0.0


def test_determinism_same_chromosome_same_score(sample_xy):
    X, y = sample_xy
    fit_fn = make_fitness(X, y, alpha=0.85, cv=3, random_state=42)
    chrom = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1], dtype=int)

    score_array = fit_fn(chrom)
    score_list = fit_fn(chrom.tolist())
    assert score_array == score_list
    assert 0.0 < score_array <= 1.0


def test_cache_avoids_retraining(sample_xy, monkeypatch):
    X, y = sample_xy
    calls = 0
    original_cvs = fitness_module.cross_val_score

    def counted_cvs(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_cvs(*args, **kwargs)

    monkeypatch.setattr(fitness_module, "cross_val_score", counted_cvs)

    fit_fn = make_fitness(X, y, alpha=0.9, cv=3, random_state=42)
    chrom = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0], dtype=int)

    first = fit_fn(chrom)
    second = fit_fn(chrom.copy())
    assert first == second
    assert calls == 1


def test_invalid_inputs_raise(sample_xy):
    X, y = sample_xy
    fit_fn = make_fitness(X, y, alpha=0.9, cv=3, random_state=42)
    with pytest.raises(ValueError):
        fit_fn(np.ones(X.shape[1] + 1, dtype=int))
    with pytest.raises(ValueError):
        make_fitness(X, y, alpha=1.5)
    with pytest.raises(ValueError):
        make_fitness(X, y, cv=1)