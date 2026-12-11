import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from source.algorithms.fitness_tuning.fitness import make_fitness
from source.algorithms.ga_core import run_ga
from source.algorithms.operators import CROSSOVER, MUTATION, SELECTION
from source.preprocessing.data import load_data


def _resolve_operator(registry, preferred_names=()):
    for name in preferred_names:
        if name in registry:
            return registry[name]
    return next(iter(registry.values()))


def test_heart_failure_pipeline_integration():
    X_train, X_test, y_train, y_test, feature_names = load_data()
    X_train_arr = np.asarray(X_train)
    X_test_arr = np.asarray(X_test)
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)

    n_features = X_train_arr.shape[1]
    assert n_features >= 1
    if feature_names is not None:
        assert len(feature_names) == n_features

    fit_fn = make_fitness(X_train_arr, y_train_arr, alpha=0.9, cv=3, random_state=42)
    sel_fn = _resolve_operator(SELECTION, ("tournament",))
    cx_fn = _resolve_operator(CROSSOVER, ("uniform", "two_point", "single_point"))
    mut_fn = _resolve_operator(MUTATION, ("bit_flip",))

    result = run_ga(
        fitness_fn=fit_fn,
        n_features=n_features,
        selection=sel_fn,
        crossover=cx_fn,
        mutation=mut_fn,
        pop_size=12,
        generations=6,
        seed=42,
    )
    best_chrom = result["best"]
    best_fitness = result["best_fitness"]
    history = result["history"]

    mask = np.asarray(best_chrom, dtype=bool)
    assert mask.shape == (n_features,)
    assert int(mask.sum()) >= 1
    assert 0.0 <= best_fitness <= 1.0
    assert len(history) >= 1

    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train_arr[:, mask], y_train_arr)
    test_acc = float(accuracy_score(y_test_arr, clf.predict(X_test_arr[:, mask])))
    assert 0.0 <= test_acc <= 1.0