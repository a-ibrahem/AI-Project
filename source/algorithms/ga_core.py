import numpy as np


def repair(chromosome, rng):
    if np.sum(chromosome) == 0:
        # If all genes are 0, randomly set one gene to 1
        index = rng.integers(len(chromosome))
        chromosome[index] = 1
    return chromosome                                   # same array, not a list


def random_population(pop_size, n_features, rng):
    pop = rng.integers(0, 2, size=(pop_size, n_features))
    for i in pop:
        repair(i, rng)
    return pop


def run_ga(fitness_fn, n_features, selection, crossover, mutation,
           pop_size=30, generations=40, crossover_rate=0.8,
           mutation_rate=0.02, elitism=2, seed=0, patience=None):
    """Run the genetic algorithm and return ``best``, ``best_fitness``, and ``history``.

    The arguments provide a fitness function, feature count, operators, and GA
    configuration values.
    """
    rng = np.random.default_rng(seed)
    pop = random_population(pop_size, n_features, rng)
    history = []

    # Early stopping parameters
    best_so_far = float("-inf")
    generations_without_improvement = 0

    for gen in range(generations):

        # Fitness of the CURRENT population (new array every generation)
        fn_score = np.array([fitness_fn(c) for c in pop])
        order = np.argsort(fn_score)[::-1]               # best -> worst
        current_best_fitness = fn_score[order[0]]
        history.append({"gen": gen, "best": float(current_best_fitness),
                        "mean": float(fn_score.mean())})

        # Early stopping: compare with the best of the PREVIOUS generations
        if current_best_fitness > best_so_far:
            best_so_far = current_best_fitness
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1
        if patience is not None and generations_without_improvement >= patience:
            break

        # Elitism
        next_generation = [pop[i].copy() for i in order[:elitism]]

        # Fill the rest of the new population
        while len(next_generation) < pop_size:
            parent1 = selection(pop, fn_score, rng)
            parent2 = selection(pop, fn_score, rng)
            if rng.random() < crossover_rate:
                child1, child2 = crossover(parent1, parent2, rng)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            for child in (child1, child2):
                child = repair(mutation(child, mutation_rate, rng), rng)
                if len(next_generation) < pop_size:
                    next_generation.append(child)

        pop = np.array(next_generation)

    # Final evaluation of the last population
    fn_score = np.array([fitness_fn(c) for c in pop])
    best_index = int(np.argmax(fn_score))
    history.append({"gen": len(history), "best": float(fn_score[best_index]),
                    "mean": float(fn_score.mean())})
    return {"best": pop[best_index].copy(),
            "best_fitness": float(fn_score[best_index]),
            "history": history}