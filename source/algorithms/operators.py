import numpy as np


# ---------------------------------------------------------------------------
# Selection operators: (pop, fitnesses, rng) -> selected chromosome (1D array)
# ---------------------------------------------------------------------------

def tournament_selection(pop, fitnesses, rng, k=3):
    """Select one chromosome using k-way tournament selection."""
    pop_size = len(pop)
    k = min(k, pop_size)
    candidates = rng.choice(pop_size, size=k, replace=False)
    best_idx = candidates[int(np.argmax(fitnesses[candidates]))]
    return pop[best_idx].copy()


def roulette_selection(pop, fitnesses, rng):
    """Select one chromosome with probability proportional to fitness."""
    scores = np.asarray(fitnesses, dtype=float)
    min_score = float(np.min(scores))
    if min_score < 0.0:
        scores = scores - min_score
    total = float(np.sum(scores))
    if total <= 0.0:
        idx = int(rng.integers(len(pop)))
        return pop[idx].copy()
    probs = scores / total
    idx = int(rng.choice(len(pop), p=probs))
    return pop[idx].copy()


def rank_selection(pop, fitnesses, rng):
    """Select one chromosome with probability proportional to its rank."""
    pop_size = len(pop)
    order = np.argsort(fitnesses)  # worst (0) -> best (pop_size - 1)
    ranks = np.empty(pop_size, dtype=float)
    ranks[order] = np.arange(1, pop_size + 1, dtype=float)
    probs = ranks / np.sum(ranks)
    idx = int(rng.choice(pop_size, p=probs))
    return pop[idx].copy()


# ---------------------------------------------------------------------------
# Crossover operators: (parent1, parent2, rng) -> (child1, child2)
# ---------------------------------------------------------------------------

def single_point_crossover(parent1, parent2, rng):
    """Create two children using a single random crossover point."""
    p1 = np.asarray(parent1, dtype=int)
    p2 = np.asarray(parent2, dtype=int)
    n = len(p1)
    if n < 2:
        return p1.copy(), p2.copy()
    point = int(rng.integers(1, n))
    child1 = np.concatenate([p1[:point], p2[point:]]).astype(int, copy=False)
    child2 = np.concatenate([p2[:point], p1[point:]]).astype(int, copy=False)
    return child1, child2


def two_point_crossover(parent1, parent2, rng):
    """Create two children by swapping the segment between two random points."""
    p1 = np.asarray(parent1, dtype=int)
    p2 = np.asarray(parent2, dtype=int)
    n = len(p1)
    if n < 2:
        return p1.copy(), p2.copy()
    if n == 2:
        return single_point_crossover(p1, p2, rng)
    pt1, pt2 = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
    child1 = p1.copy()
    child2 = p2.copy()
    child1[pt1:pt2] = p2[pt1:pt2]
    child2[pt1:pt2] = p1[pt1:pt2]
    return child1, child2


def uniform_crossover(parent1, parent2, rng):
    """Create two children by swapping each gene independently with p=0.5."""
    p1 = np.asarray(parent1, dtype=int)
    p2 = np.asarray(parent2, dtype=int)
    mask = rng.random(len(p1)) < 0.5
    child1 = np.where(mask, p2, p1).astype(int, copy=False)
    child2 = np.where(mask, p1, p2).astype(int, copy=False)
    return child1, child2


# ---------------------------------------------------------------------------
# Mutation operators: (chromosome, mutation_rate, rng) -> mutated chromosome
# ---------------------------------------------------------------------------

def bit_flip_mutation(chromosome, mutation_rate, rng):
    """Flip each bit independently with probability mutation_rate."""
    mutated = np.asarray(chromosome, dtype=int).copy()
    flip_mask = rng.random(len(mutated)) < mutation_rate
    mutated[flip_mask] = 1 - mutated[flip_mask]
    return mutated


def flip_k_mutation(chromosome, mutation_rate, rng):
    """Flip exactly k randomly chosen genes, where k scales with mutation_rate."""
    mutated = np.asarray(chromosome, dtype=int).copy()
    n = len(mutated)
    if n == 0 or mutation_rate <= 0.0:
        return mutated
    k = max(1, min(n, int(round(mutation_rate * n))))
    indices = rng.choice(n, size=k, replace=False)
    mutated[indices] = 1 - mutated[indices]
    return mutated


# ---------------------------------------------------------------------------
# Operator registries
# ---------------------------------------------------------------------------

SELECTION = {
    "tournament": tournament_selection,
    "roulette": roulette_selection,
    "rank": rank_selection,
}

CROSSOVER = {
    "single_point": single_point_crossover,
    "two_point": two_point_crossover,
    "uniform": uniform_crossover,
}

MUTATION = {
    "bit_flip": bit_flip_mutation,
    "flip_k": flip_k_mutation,
}
