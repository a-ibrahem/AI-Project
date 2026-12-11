import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def make_fitness(X_train, y_train, alpha=0.9, cv=5, random_state=42, max_depth=None):
    """Return a cached fitness function mapping a binary chromosome -> float."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if cv < 2:
        raise ValueError(f"cv must be >= 2, got {cv}")

    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train)
    if X_arr.ndim != 2:
        raise ValueError(f"X_train must be 2D, got shape {X_arr.shape}")

    n_features = X_arr.shape[1]
    cache = {}
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    def fitness(chromosome) -> float:
        mask = np.asarray(chromosome, dtype=bool)
        if mask.shape != (n_features,):
            raise ValueError(
                f"Expected chromosome of shape ({n_features},), got {mask.shape}"
            )

        selected = int(mask.sum())
        if selected == 0:
            return 0.0

        key = mask.tobytes()
        if key in cache:
            return cache[key]

        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
        cv_acc = float(
            cross_val_score(
                clf, X_arr[:, mask], y_arr, cv=cv_splitter, scoring="accuracy"
            ).mean()
        )
        parsimony = 1.0 - (selected / n_features)
        score = float(alpha * cv_acc + (1.0 - alpha) * parsimony)

        cache[key] = score
        return score

    fitness.cache = cache
    return fitness