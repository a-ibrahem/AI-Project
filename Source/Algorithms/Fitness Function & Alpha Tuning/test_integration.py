from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[2]
for _sub in (
    _SRC_DIR,
    _SRC_DIR / "Dataset & Cleaning",
    _SRC_DIR / "Algorithms",
    _SRC_DIR / "Algorithms" / "Fitness Function & Alpha Tuning",
):
    if _sub.exists() and str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

_ALG_DIR = _SRC_DIR / "Algorithms"
if _ALG_DIR.exists():
    for _p in _ALG_DIR.rglob("*.py"):
        if _p.name in {"ga_core.py", "operators.py"} and str(_p.parent) not in sys.path:
            sys.path.insert(0, str(_p.parent))

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from data import load_data
from fitness import make_fitness
from ga_core import run_ga
from operators import CROSSOVER, MUTATION, SELECTION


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

    best_chrom, best_fitness, history = run_ga(
        fitness_fn=fit_fn,
        n_features=n_features,
        selection=sel_fn,
        crossover=cx_fn,
        mutation=mut_fn,
        pop_size=12,
        n_gens=6,
        seed=42,
    )

    mask = np.asarray(best_chrom, dtype=bool)
    assert mask.shape == (n_features,)
    assert int(mask.sum()) >= 1
    assert 0.0 <= best_fitness <= 1.0
    assert len(history) >= 1

    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train_arr[:, mask], y_train_arr)
    test_acc = float(accuracy_score(y_test_arr, clf.predict(X_test_arr[:, mask])))
    assert 0.0 <= test_acc <= 1.0