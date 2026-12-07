"""Eksperyment z algorytmem genetycznym dla podpunktów 3a–f."""

from dataclasses import dataclass
import sys

import numpy as np

from benchmarks import BENCHMARKS, sphere


# Konfiguracja eksperymentu. Jedna funkcja: np. ("b",). Jeden wymiar: np. (2,).
SELECTED_BENCHMARKS = ("a", "b", "c", "d", "e", "f")
DIMENSIONS = (2, 10, 30)
RUN_COUNT = 30
RANDOM_SEED = 42
SHOW_PLOTS = True
COMPARE_SPHERE_MUTATION = True  # Dodatkowa seria dla Sphere przy n = 30.

POPULATION_SIZE = 60
GENERATIONS = 300
TOURNAMENT_SIZE = 3
CROSSOVER_PROBABILITY = 0.9
MUTATION_PROBABILITY = None  # None daje 1/n, liczba ustala szansę na gen.
# Skale referencyjne dla Sphere, przeliczane względem szerokości dziedziny.
SIGMA_START, SIGMA_END = 0.5, 0.001
# Szansa szerokiego kroku pod warunkiem, że gen został wybrany do mutacji.
EXPLORATION_PROBABILITIES = {"c": 0.10, "f": 0.25}
EXPLORATION_SIGMA_FRACTION = 0.5
SNAPSHOT_GENERATIONS = (0, 5, 25, GENERATIONS)

LOWER, UPPER = BENCHMARKS["a"].bounds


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
):
    """Minimalizuj funkcję, która zwraca jedną ocenę dla każdego wiersza populacji."""
    lower, upper = bounds
    population = rng.uniform(lower, upper, size=(POPULATION_SIZE, dimension))
    scores = np.asarray(objective(population), dtype=float)
    mutation_probability = 1 / dimension if MUTATION_PROBABILITY is None else MUTATION_PROBABILITY
    mutation_scales = np.geomspace(sigma_start, sigma_end, GENERATIONS)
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

        for index in range(1, POPULATION_SIZE):
            first = select_parent(population, scores, rng)
            second = select_parent(population, scores, rng)

            # Kopia chroni rodzica przed zmianą podczas mutacji.
            child = first.copy()
            if rng.random() < CROSSOVER_PROBABILITY:
                alpha = rng.random()
                child = alpha * first + (1 - alpha) * second

            # Każdy gen ma własne losowanie decyzji o mutacji.
            mutated = rng.random(dimension) < mutation_probability
            mutation_count = mutated.sum()
            scale = sigma
            if exploration_probability > 0:
                # Szeroki krok ułatwia przejście między odległymi minimami lokalnymi.
                wide_steps = rng.random(mutation_count) < exploration_probability
                scale = np.where(wide_steps, wide_scales[mutated], sigma)
            child[mutated] += rng.normal(0, scale, size=mutation_count)
            next_population[index] = child

        # Ocena elity jest już znana. Obliczamy f tylko dla potomków.
        offspring = next_population[1:]
        np.clip(offspring, lower, upper, out=offspring)
        next_scores = np.empty_like(scores)
        next_scores[0] = scores[elite_index]
        next_scores[1:] = objective(offspring)
        population, scores = next_population, next_scores

        best_history.append(scores.min())
        mean_history.append(scores.mean())
        if generation in SNAPSHOT_GENERATIONS:
            snapshots[generation] = population.copy()

    best_point = population[np.argmin(scores)].copy()
    return best_point, best_history, mean_history, snapshots


def run_trials(dimension, *, benchmark_key="a", sigma_end=SIGMA_END):
    """Uruchom algorytm z osobnym strumieniem losowym dla każdego przebiegu."""
    benchmark = BENCHMARKS[benchmark_key]
    lower, upper = benchmark.bounds
    domain_scale = (upper - lower) / (UPPER - LOWER)
    # Podpunkt a zachowuje sekwencje użyte w sprawozdaniu o Sphere.
    spawn_key = () if benchmark_key == "a" else (ord(benchmark_key),)
    seeds = np.random.SeedSequence([RANDOM_SEED, dimension], spawn_key=spawn_key)
    return [
        run_ga(
            dimension, np.random.default_rng(seed),
            objective=benchmark.objective, bounds=benchmark.bounds,
            sigma_start=SIGMA_START * domain_scale, sigma_end=sigma_end * domain_scale,
            exploration_probability=EXPLORATION_PROBABILITIES.get(benchmark_key, 0.0),
        )
        for seed in seeds.spawn(RUN_COUNT)
    ]


def summarize_trials(trials):
    """Zbierz końcowe oceny i uśrednij historie osobno dla każdego pokolenia."""
    points, best_histories, mean_histories, snapshots = zip(*trials)
    best_histories = np.asarray(best_histories)
    final_scores = best_histories[:, -1]
    winner = final_scores.argmin()
    representative = np.abs(final_scores - np.median(final_scores)).argmin()
    # Warstwice korzystają z jednej rzeczywistej populacji z typowego przebiegu.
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
        if benchmark_key == "a" and dimension == 30 and COMPARE_SPHERE_MUTATION:
            print(f"\nn = 30, stała skala mutacji σ = {SIGMA_START:g}", flush=True)
            comparison = summarize_trials(run_trials(dimension, sigma_end=SIGMA_START))
            print_summary(comparison)
            wins = np.count_nonzero(summary.final_scores < comparison.final_scores)
            print(f"Wynik lepszy przy malejącej skali mutacji: {wins}/{RUN_COUNT} par.")
            if plots is not None:
                plots.plot_mutation_comparison(
                    summary.mean_best_history, comparison.mean_best_history,
                    sigma_start=SIGMA_START, sigma_end=SIGMA_END, run_count=RUN_COUNT,
                )
    if plots is not None:
        plots.plot_convergence(histories, benchmark_name=benchmark.name, run_count=RUN_COUNT)


def main():
    if not SELECTED_BENCHMARKS or set(SELECTED_BENCHMARKS).difference(BENCHMARKS):
        raise ValueError("SELECTED_BENCHMARKS musi zawierać podpunkty z zakresu a–f.")
    if not DIMENSIONS or min(DIMENSIONS) < 2:
        raise ValueError("DIMENSIONS musi zawierać wymiary co najmniej 2.")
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
