import numpy as np

from source.algorithms.ga_core import random_population, repair, run_ga
from source.algorithms.operators import (
    bit_flip_mutation,
    single_point_crossover,
    tournament_selection,
)

N = 30


def onemax(c):
    return c.sum() / len(c)


def run(seed=0, **kw):
    return run_ga(onemax, N, tournament_selection, single_point_crossover,
                  bit_flip_mutation, pop_size=30, generations=40, seed=seed, **kw)


def test_converges_to_near_all_ones():
    res = run()
    assert res["best_fitness"] >= 0.9


def test_best_fitness_never_decreases_with_elitism():
    best = [h["best"] for h in run()["history"]]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best, best[1:]))


def test_same_seed_same_result():
    a, b = run(seed=3), run(seed=3)
    assert (a["best"] == b["best"]).all() and a["best_fitness"] == b["best_fitness"]


def test_repair_never_leaves_all_zeros():
    rng = np.random.default_rng(0)
    assert repair(np.zeros(N, dtype=int), rng).sum() == 1
    pop = random_population(50, N, rng)
    assert (pop.sum(axis=1) >= 1).all()


def test_result_is_binary_and_right_length():
    best = run()["best"]
    assert len(best) == N and set(np.unique(best)) <= {0, 1}


def test_early_stopping_stops_before_the_limit():
    res = run_ga(lambda c: 1.0, N, tournament_selection, single_point_crossover,
                 bit_flip_mutation, generations=100, patience=5, seed=0)
    assert len(res["history"]) < 100


def test_without_patience_runs_all_generations():
    assert len(run()["history"]) == 41  # 40 generations + final evaluation
