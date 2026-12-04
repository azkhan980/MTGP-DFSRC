import random
import numpy as np
from deap import base, creator, tools, gp
from src.dual_chromosome import create_primitives, init_dual_individual
from src.fitness import evaluate_mtgp
from src.operators import multifactorial_crossover, dual_mutation
from benchmarks.data_generator import generate_dynamic_tasks

if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create(
        "Individual",
        gp.PrimitiveTree,
        fitness=creator.FitnessMax,
        mask=list,
        skill_factor=int,
        factorial_ranks=dict,
    )


def run_experiment():
    num_features = 20
    pop_size = 100
    generations = 50
    rmp = 0.30

    dataset = generate_dynamic_tasks(num_features=num_features, num_samples=500)
    pset = create_primitives(num_features)

    toolbox = base.Toolbox()
    toolbox.register(
        "individual", init_dual_individual, creator.Individual, pset, num_features
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    population = toolbox.population(n=pop_size)
    for i, ind in enumerate(population):
        ind.skill_factor = i % 2

    print("=" * 70)
    print(" Starting MTGP-DFSRC Evolutionary Search Across Dynamic Tasks...")
    print("=" * 70)

    for gen in range(1, generations + 1):
        for ind in population:
            if not ind.fitness.valid:
                score, _, _ = evaluate_mtgp(ind, dataset, ind.skill_factor, pset)
                ind.fitness.values = (score,)

        offspring = tools.selTournament(population, len(population), tournsize=3)
        offspring = [toolbox.clone(ind) for ind in offspring]

        for i in range(0, len(offspring) - 1, 2):
            if random.random() < 0.8:
                offspring[i], offspring[i + 1] = multifactorial_crossover(
                    offspring[i], offspring[i + 1], rmp=rmp
                )
                del offspring[i].fitness.values
                del offspring[i + 1].fitness.values

        for ind in offspring:
            if random.random() < 0.3:
                dual_mutation(ind, pset)
                del ind.fitness.values

        population = offspring

        if gen % 10 == 0 or gen == 1:
            evaluated = [ind for ind in population if ind.fitness.valid]
            if not evaluated:
                for ind in population:
                    score, _, _ = evaluate_mtgp(ind, dataset, ind.skill_factor, pset)
                    ind.fitness.values = (score,)
                evaluated = population

            best_ind = max(evaluated, key=lambda ind: ind.fitness.values[0])
            score, f_beta, sparsity = evaluate_mtgp(
                best_ind, dataset, best_ind.skill_factor, pset
            )
            active_feats = sum(best_ind.mask)
            print(
                f"Gen {gen:02d} | Best Score: {score:.4f} | F-Beta: {f_beta:.4f} | "
                f"Active Feats: {active_feats}/{num_features} ({sparsity * 100:.1f}% Sparse)"
            )

    # Evaluate any remaining un-evaluated individuals in the final population
    for ind in population:
        if not ind.fitness.valid:
            score, _, _ = evaluate_mtgp(ind, dataset, ind.skill_factor, pset)
            ind.fitness.values = (score,)

    best_overall = max(population, key=lambda ind: ind.fitness.values[0])
    print("\n" + "=" * 70)
    print(" OPTIMAL EVOLVED SYMBOLIC RULE:")
    print("=" * 70)
    print(f"Rule Tree Expression: {best_overall}")
    print(f"Active Feature Mask: {best_overall.mask}")


if __name__ == "__main__":
    run_experiment()
    
