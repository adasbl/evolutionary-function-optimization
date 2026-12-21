from dataclasses import dataclass
import sys
import numpy as np
from benchmarks import BENCHMARKS, sphere


# Konfiguracja eksperymentu.
SELECTED_BENCHMARKS = ("f",)
LOWER, UPPER = BENCHMARKS["f"].bounds
DIMENSIONS = (30,)
RUN_COUNT = 30
RANDOM_SEED = 1000
SHOW_PLOTS = True
POPULATION_SIZE = 20
GENERATIONS = 933
TOURNAMENT_SIZE = 4
CROSSOVER_PROBABILITY = 0.1
MUTATION_PROBABILITY = None  
SIGMA_START, SIGMA_END = 40, 0.01
# Szansa szerokiego kroku pod warunkiem, że gen został wybrany do mutacji
# EXPLORATION_PROBABILITIES = {"c": 0.10, "f": 0.25} 
# EXPLORATION_PROBABILITIES = {"c": 0.25, "d": 0.12, "e": 0.12, "f": 0.45}
EXPLORATION_PROBABILITIES = {"b": 0.08, "c": 0.30, "d": 0.10, "e": 0.25, "f": 0.60}
EXPLORATION_SIGMA_FRACTION = 600/(UPPER - LOWER) 
SNAPSHOT_GENERATIONS = (0, 5, 25, GENERATIONS)

@dataclass
class TrialSummary:
    final_scores: np.ndarray
    best_point: np.ndarray
    mean_best_history: np.ndarray
    mean_population_history: np.ndarray
    representative_snapshots: dict[int, np.ndarray]
    representative_run: int


def select_parent(population, scores, rng):
    """Wylosuj uczestników turnieju i zwróć najlepszego z nich."""
    contestants = rng.integers(len(population), size=TOURNAMENT_SIZE)
    winner = contestants[np.argmin(scores[contestants])]
    return population[winner]


def run_ga(
    dimension, rng, *, objective=sphere, bounds=(LOWER, UPPER),
    sigma_start=SIGMA_START, sigma_end=SIGMA_END, exploration_probability=0.0,
    population_size=None, generations=None,
):
    """Minimize an objective that returns one score per population row."""
    lower, upper = bounds
    population_size = POPULATION_SIZE if population_size is None else population_size
    snapshot_generations = SNAPSHOT_GENERATIONS
    if generations is not None:
        snapshot_generations = (*snapshot_generations, generations)
    else:
        generations = GENERATIONS

    population = rng.uniform(lower, upper, size=(population_size, dimension))
    scores = np.asarray(objective(population), dtype=float)
    mutation_probability = 1 / dimension if MUTATION_PROBABILITY is None else MUTATION_PROBABILITY
    mutation_scales = np.geomspace(sigma_start, sigma_end, generations)
    wide_scales = np.broadcast_to(
        EXPLORATION_SIGMA_FRACTION * (np.asarray(upper) - lower), (dimension,)
    )

    best_history = [scores.min()]
    mean_history = [scores.mean()]
    snapshots = {0: population.copy()}

    for generation, sigma in enumerate(mutation_scales, start=1):
        # Elityzm: najlepszy osobnik przechodzi bez zmian.
        elite_index = np.argmin(scores)
        next_population = np.empty_like(population)
        next_population[0] = population[elite_index]

        for index in range(1, population_size):
            first = select_parent(population, scores, rng)
            second = select_parent(population, scores, rng)

            child = first.copy()
            if rng.random() < CROSSOVER_PROBABILITY:
                alpha = rng.random()
                child = alpha * first + (1 - alpha) * second

            # mutacja
            mutated = rng.random(dimension) < mutation_probability
            mutation_count = mutated.sum()
            scale = sigma
            # szeroki krok mutacji dla wybranych funkcji
            if exploration_probability > 0:
                wide_steps = rng.random(mutation_count) < exploration_probability
                scale = np.where(wide_steps, wide_scales[mutated], sigma)
            child[mutated] += rng.normal(0, scale, size=mutation_count)
            next_population[index] = child

        offspring = next_population[1:]
        np.clip(offspring, lower, upper, out=offspring)
        next_scores = np.empty_like(scores)
        next_scores[0] = scores[elite_index]
        next_scores[1:] = objective(offspring)
        population, scores = next_population, next_scores

        best_history.append(scores.min())
        mean_history.append(scores.mean())
        if generation in snapshot_generations:
            snapshots[generation] = population.copy()

    best_point = population[np.argmin(scores)].copy()
    return best_point, best_history, mean_history, snapshots


def run_trials(
    dimension, *, benchmark_key="a", sigma_end=SIGMA_END,
    population_size=None, generations=None, run_count=None,
):
    """Run the algorithm with a separate random stream for each trial."""
    benchmark = BENCHMARKS[benchmark_key]
    lower, upper = benchmark.bounds
    domain_scale = (upper - lower) / (UPPER - LOWER)
    spawn_key = (ord(benchmark_key),)
    seeds = np.random.SeedSequence([RANDOM_SEED, dimension], spawn_key=spawn_key)
    return [
        run_ga(
            dimension, np.random.default_rng(seed),
            objective=benchmark.objective, bounds=benchmark.bounds,
            sigma_start=SIGMA_START * domain_scale, sigma_end=sigma_end * domain_scale,
            exploration_probability=EXPLORATION_PROBABILITIES.get(benchmark_key, 0.0),
            population_size=population_size, generations=generations,
        )
        for seed in seeds.spawn(RUN_COUNT if run_count is None else run_count)
    ]


def summarize_trials(trials):
    """Zbierz końcowe oceny i uśrednij historie osobno dla każdego pokolenia."""
    points, best_histories, mean_histories, snapshots = zip(*trials)
    best_histories = np.asarray(best_histories)
    final_scores = best_histories[:, -1]
    winner = final_scores.argmin()
    representative = np.abs(final_scores - np.median(final_scores)).argmin()
    # Warstwice dla n=2 są rysowane dla przebiegu najbliższego mediany
    return TrialSummary(
        final_scores=final_scores,
        best_point=points[winner],
        mean_best_history=best_histories.mean(axis=0),
        mean_population_history=np.mean(mean_histories, axis=0),
        representative_snapshots=snapshots[representative],
        representative_run=representative + 1,
    )


def print_summary(summary, optimum_coordinate=0.0):
    scores = summary.final_scores
    point = np.array2string(summary.best_point, formatter={"float_kind": "{:.6e}".format})
    print(f"Najlepszy wynik f(x):           {scores.min():.6e}")
    print(f"Średni wynik f(x):              {scores.mean():.6e}")
    print(f"Najgorszy wynik f(x):           {scores.max():.6e}")
    print(f"Odchylenie standardowe próby:   {scores.std(ddof=1):.6e}")
    print(f"Mediana wyniku f(x):            {np.median(scores):.6e}")
    print(f"Najlepszy punkt (przebieg {scores.argmin() + 1}):\n{point}")
    distance = np.linalg.norm(summary.best_point - optimum_coordinate)
    print(f"Odległość najlepszego punktu od x*: {distance:.6e}")


def run_benchmark(benchmark_key, *, plots=None):
    benchmark = BENCHMARKS[benchmark_key]
    lower, upper = benchmark.bounds
    domain_scale = (upper - lower) / (UPPER - LOWER)
    print(f"\n3{benchmark_key}) {benchmark.name}, dziedzina [{lower:g}, {upper:g}]^n")
    print(f"Minimum f* = 0, każda współrzędna x* ≈ {benchmark.optimum_coordinate:.10g}")
    print(f"Skala mutacji σ: {SIGMA_START * domain_scale:g} → {SIGMA_END * domain_scale:g}")
    exploration_probability = EXPLORATION_PROBABILITIES.get(benchmark_key, 0.0)
    if exploration_probability > 0:
        wide_sigma = EXPLORATION_SIGMA_FRACTION * (upper - lower)
        print(f"Dodatkowa skala σ = {wide_sigma:g} w {exploration_probability:.0%} mutacji genów.")
    histories = {}
    for dimension in DIMENSIONS:
        print(f"\nn = {dimension}, liczba uruchomień = {RUN_COUNT}", flush=True)
        summary = summarize_trials(run_trials(dimension, benchmark_key=benchmark_key))
        print_summary(summary, benchmark.optimum_coordinate)
        if plots is not None:
            histories[dimension] = summary.mean_best_history, summary.mean_population_history
            if dimension == 2:
                plots.plot_populations(
                    summary.representative_snapshots, benchmark,
                    run_number=summary.representative_run,
                )
    if plots is not None:
        plots.plot_convergence(histories, benchmark_name=benchmark.name, run_count=RUN_COUNT)


def main():
    if not SELECTED_BENCHMARKS or set(SELECTED_BENCHMARKS).difference(BENCHMARKS):
        raise ValueError("SELECTED_BENCHMARKS musi zawierać podpunkty z zakresu a–f.")
    if RUN_COUNT < 2:
        raise ValueError("RUN_COUNT musi wynosić co najmniej 2 do obliczenia odchylenia próby.")

    plots = None
    if SHOW_PLOTS:
        import visualization as plots

    print(f"Ziarno: {RANDOM_SEED}, populacja: {POPULATION_SIZE}, pokolenia: {GENERATIONS}.")
    print("Dla wszystkich funkcji końcowe f(x) jest błędem względem minimum f* = 0.")
    for benchmark_key in SELECTED_BENCHMARKS:
        run_benchmark(benchmark_key, plots=plots)
    if plots is not None:
        plots.show_plots()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("Wybierz benchmarki, wymiary i parametry na początku main.py.")
    main()
