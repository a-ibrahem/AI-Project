import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from source.algorithms.fitness_tuning.fitness import make_fitness
from source.algorithms.ga_core import run_ga
from source.algorithms.operators import CROSSOVER, MUTATION, SELECTION
from source.preprocessing.data import SEED, baseline_table, load_data


def main():
    print("Decision Tree baseline table")
    print(baseline_table().to_string(index=False))

    X_train, X_test, y_train, y_test, feature_names = load_data()
    fitness_fn = make_fitness(
        X_train,
        y_train,
        alpha=0.9,
        cv=5,
        random_state=SEED,
    )
    result = run_ga(
        fitness_fn=fitness_fn,
        n_features=X_train.shape[1],
        selection=SELECTION["tournament"],
        crossover=CROSSOVER["uniform"],
        mutation=MUTATION["bit_flip"],
        seed=SEED,
    )

    mask = np.asarray(result["best"], dtype=bool)
    selected_features = [
        name for name, selected in zip(feature_names, mask) if selected
    ]
    cv_accuracy = make_fitness(
        X_train,
        y_train,
        alpha=1.0,
        cv=5,
        random_state=SEED,
    )(mask)

    classifier = DecisionTreeClassifier(random_state=SEED)
    classifier.fit(X_train[:, mask], y_train)
    test_accuracy = accuracy_score(y_test, classifier.predict(X_test[:, mask]))
    reduction = 100.0 * (1.0 - len(selected_features) / len(feature_names))

    print(f"\nSelected features ({len(selected_features)}):")
    print(", ".join(selected_features))
    print(f"CV accuracy: {cv_accuracy:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Feature reduction: {reduction:.2f}%")


if __name__ == "__main__":
    main()
