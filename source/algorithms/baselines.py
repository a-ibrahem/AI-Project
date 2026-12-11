import numpy as np
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.tree import DecisionTreeClassifier


def _validate_inputs(X_train, y_train, k):
    X_arr = np.asarray(X_train)
    y_arr = np.asarray(y_train)
    if X_arr.ndim != 2:
        raise ValueError(f"X_train must be 2D, got shape {X_arr.shape}")
    n_features = X_arr.shape[1]
    if not (1 <= int(k) <= n_features):
        raise ValueError(f"k must be between 1 and {n_features}, got {k}")
    return X_arr, y_arr, int(k)


def select_k_best(X_train, y_train, k):
    """Select top-k features using ANOVA F-value (SelectKBest)."""
    X_arr, y_arr, k_int = _validate_inputs(X_train, y_train, k)
    selector = SelectKBest(score_func=f_classif, k=k_int)
    selector.fit(X_arr, y_arr)
    return np.asarray(selector.get_support(), dtype=bool)


def rfe(X_train, y_train, k, random_state=42, max_depth=None):
    """Select k features using Recursive Feature Elimination with a Decision Tree."""
    X_arr, y_arr, k_int = _validate_inputs(X_train, y_train, k)
    estimator = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    selector = RFE(estimator=estimator, n_features_to_select=k_int)
    selector.fit(X_arr, y_arr)
    return np.asarray(selector.get_support(), dtype=bool)
