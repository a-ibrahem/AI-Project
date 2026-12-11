
from pathlib import Path
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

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
        if _p.name in {"GA_Core.py", "operators.py"}:
            if str(_p.parent) not in sys.path:
                sys.path.insert(0, str(_p.parent))

from data import load_data
from fitness import make_fitness
from GA_Core import run_ga
from operators import CROSSOVER, MUTATION, SELECTION


def _resolve_operator(registry, preferred_names=()):
    for name in preferred_names:
        if name in registry:
            return registry[name]
    return next(iter(registry.values()))


def run_alpha_tuning(
    alphas=(0.7, 0.8, 0.9, 0.95),
    cvs=(3, 5),
    seed=42,
    max_depth=None,
    pop_size=30,
    generations=25,
    output_csv="alpha_results.csv",
    output_plot="alpha_tuning.png",
):
    X_train, X_test, y_train, y_test, _ = load_data()
    X_train_arr = np.asarray(X_train)
    X_test_arr = np.asarray(X_test)
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)
    n_features = X_train_arr.shape[1]

    sel_fn = _resolve_operator(SELECTION, ("tournament",))
    cx_fn = _resolve_operator(CROSSOVER, ("uniform", "two_point", "single_point"))
    mut_fn = _resolve_operator(MUTATION, ("bit_flip",))

    rows = []
    for cv in cvs:
        for alpha in alphas:
            t0 = time.perf_counter()
            fitness_fn = make_fitness(
                X_train_arr,
                y_train_arr,
                alpha=alpha,
                cv=cv,
                random_state=seed,
                max_depth=max_depth,
            )
            result = run_ga(
                fitness_fn=fitness_fn,
                n_features=n_features,
                selection=sel_fn,
                crossover=cx_fn,
                mutation=mut_fn,
                pop_size=pop_size,
                generations=generations,
                seed=seed,
            )
            best_chrom = result["best"]
            best_fit = result["best_fitness"]
            elapsed_s = time.perf_counter() - t0

            mask = np.asarray(best_chrom, dtype=bool)
            if int(mask.sum()) == 0:
                mask = np.ones(n_features, dtype=bool)

            selected_count = int(mask.sum())
            parsimony = 1.0 - (selected_count / n_features)

            if alpha > 0.0:
                cv_acc = (float(best_fit) - (1.0 - alpha) * parsimony) / alpha
            else:
                cv_acc = float(
                    make_fitness(
                        X_train_arr,
                        y_train_arr,
                        alpha=1.0,
                        cv=cv,
                        random_state=seed,
                        max_depth=max_depth,
                    )(mask)
                )
            cv_acc = float(np.clip(cv_acc, 0.0, 1.0))

            clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
            clf.fit(X_train_arr[:, mask], y_train_arr)
            test_acc = float(accuracy_score(y_test_arr, clf.predict(X_test_arr[:, mask])))

            rows.append(
                {
                    "cv": cv,
                    "alpha": alpha,
                    "best_fitness": round(float(best_fit), 4),
                    "cv_accuracy": round(cv_acc, 4),
                    "test_accuracy": round(test_acc, 4),
                    "selected_features": selected_count,
                    "total_features": n_features,
                    "unique_evals": len(fitness_fn.cache),
                    "elapsed_s": round(elapsed_s, 3),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for cv in cvs:
        sub = df[df["cv"] == cv]
        axes[0].plot(
            sub["alpha"], sub["cv_accuracy"], marker="o", label=f"CV Acc (cv={cv})"
        )
        axes[0].plot(
            sub["alpha"],
            sub["test_accuracy"],
            marker="s",
            linestyle="--",
            label=f"Test Acc (cv={cv})",
        )
        axes[1].plot(
            sub["alpha"],
            sub["selected_features"],
            marker="^",
            label=f"Selected (cv={cv})",
        )

    axes[0].set_title("Heart Failure Dataset: Accuracy vs. Alpha")
    axes[0].set_xlabel("Alpha")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Heart Failure Dataset: Selected Features vs. Alpha")
    axes[1].set_xlabel("Alpha")
    axes[1].set_ylabel("Number of Selected Features")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_plot, dpi=150)
    plt.close(fig)
    return df


if __name__ == "__main__":
    run_alpha_tuning()