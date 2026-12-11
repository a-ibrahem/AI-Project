from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification

_ALG_DIR = Path(__file__).resolve().parent
_FITNESS_DIR = _ALG_DIR / "Fitness Function & Alpha Tuning"
for _p in (_ALG_DIR, _FITNESS_DIR):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from baselines import rfe, select_k_best
from fitness import make_fitness
from GA_Core import run_ga
from operators import CROSSOVER, MUTATION, SELECTION, flip_k_mutation


class TestOperators(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.n_features = 11
        self.pop = self.rng.integers(0, 2, size=(10, self.n_features))
        self.fitnesses = np.linspace(0.1, 1.0, len(self.pop))

    def test_selection_outputs_binary_and_does_not_mutate_pop(self):
        pop_before = self.pop.copy()
        fit_before = self.fitnesses.copy()

        for name, sel_fn in SELECTION.items():
            with self.subTest(selection=name):
                selected = sel_fn(self.pop, self.fitnesses, self.rng)
                self.assertEqual(selected.shape, (self.n_features,))
                self.assertTrue(set(np.unique(selected)) <= {0, 1})
                np.testing.assert_array_equal(self.pop, pop_before)
                np.testing.assert_array_equal(self.fitnesses, fit_before)

    def test_roulette_handles_zero_and_negative_fitness(self):
        zero_fit = np.zeros(len(self.pop))
        sel_zero = SELECTION["roulette"](self.pop, zero_fit, self.rng)
        self.assertEqual(sel_zero.shape, (self.n_features,))
        self.assertTrue(set(np.unique(sel_zero)) <= {0, 1})

        neg_fit = np.linspace(-2.0, -0.5, len(self.pop))
        sel_neg = SELECTION["roulette"](self.pop, neg_fit, self.rng)
        self.assertEqual(sel_neg.shape, (self.n_features,))
        self.assertTrue(set(np.unique(sel_neg)) <= {0, 1})

    def test_crossover_returns_two_children_without_modifying_parents(self):
        p1 = self.rng.integers(0, 2, size=self.n_features)
        p2 = self.rng.integers(0, 2, size=self.n_features)
        p1_before = p1.copy()
        p2_before = p2.copy()

        for name, cx_fn in CROSSOVER.items():
            with self.subTest(crossover=name):
                children = cx_fn(p1, p2, self.rng)
                self.assertEqual(len(children), 2)
                c1, c2 = children
                self.assertEqual(c1.shape, (self.n_features,))
                self.assertEqual(c2.shape, (self.n_features,))
                self.assertTrue(set(np.unique(c1)) <= {0, 1})
                self.assertTrue(set(np.unique(c2)) <= {0, 1})
                np.testing.assert_array_equal(p1, p1_before)
                np.testing.assert_array_equal(p2, p2_before)

    def test_mutation_outputs_binary_without_modifying_input(self):
        chrom = self.rng.integers(0, 2, size=self.n_features)
        chrom_before = chrom.copy()

        for name, mut_fn in MUTATION.items():
            with self.subTest(mutation=name):
                mutated = mut_fn(chrom, 0.2, self.rng)
                self.assertEqual(mutated.shape, (self.n_features,))
                self.assertTrue(set(np.unique(mutated)) <= {0, 1})
                np.testing.assert_array_equal(chrom, chrom_before)

    def test_flip_k_mutation_flips_exact_k_genes(self):
        chrom = np.zeros(10, dtype=int)
        mutated = flip_k_mutation(chrom, 0.3, self.rng)
        self.assertEqual(int(np.sum(mutated != chrom)), 3)


class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.X, self.y = make_classification(
            n_samples=80,
            n_features=11,
            n_informative=5,
            n_redundant=2,
            random_state=42,
        )

    def test_select_k_best_and_rfe_return_bool_mask(self):
        for fn in (select_k_best, rfe):
            with self.subTest(baseline=fn.__name__):
                mask = fn(self.X, self.y, k=5)
                self.assertEqual(mask.dtype, np.dtype(bool))
                self.assertEqual(mask.shape, (11,))
                self.assertEqual(int(mask.sum()), 5)

    def test_invalid_k_raises(self):
        for fn in (select_k_best, rfe):
            with self.assertRaises(ValueError):
                fn(self.X, self.y, k=0)
            with self.assertRaises(ValueError):
                fn(self.X, self.y, k=12)


class TestPart4IntegrationWithGAAndFitness(unittest.TestCase):
    def test_all_operators_work_in_real_ga_with_real_fitness(self):
        X, y = make_classification(
            n_samples=80,
            n_features=11,
            n_informative=5,
            n_redundant=2,
            random_state=42,
        )
        fit_fn = make_fitness(X, y, alpha=0.9, cv=3, random_state=42)

        for sel_name, sel_fn in SELECTION.items():
            for cx_name, cx_fn in CROSSOVER.items():
                for mut_name, mut_fn in MUTATION.items():
                    with self.subTest(sel=sel_name, cx=cx_name, mut=mut_name):
                        res = run_ga(
                            fitness_fn=fit_fn,
                            n_features=X.shape[1],
                            selection=sel_fn,
                            crossover=cx_fn,
                            mutation=mut_fn,
                            pop_size=8,
                            generations=3,
                            seed=42,
                        )
                        best = res["best"]
                        self.assertEqual(best.shape, (11,))
                        self.assertTrue(set(np.unique(best)) <= {0, 1})
                        self.assertGreaterEqual(int(best.sum()), 1)
                        self.assertGreaterEqual(res["best_fitness"], 0.0)
                        self.assertLessEqual(res["best_fitness"], 1.0)


if __name__ == "__main__":
    unittest.main()
