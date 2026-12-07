"""Funkcje celu, dziedziny i minima dla zadania 3a–f."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Benchmark:
    name: str
    objective: Callable[[np.ndarray], np.ndarray]
    bounds: tuple[float, float]
    optimum_coordinate: float


def sphere(points):
    return np.sum(np.square(points), axis=-1)


def rosenbrock(points):
    points = np.asarray(points, dtype=float)
    current = points[..., :-1]
    following = points[..., 1:]
    terms = 100 * np.square(following - np.square(current)) + np.square(current - 1)
    return np.sum(terms, axis=-1)


def rastrigin(points):
    points = np.asarray(points, dtype=float)
    # 10 * (1 - cos(2πx)) = 20 * sin²(πx), także dokładnie w zerze.
    terms = np.square(points) + 20 * np.square(np.sin(np.pi * points))
    return np.sum(terms, axis=-1)


def ackley(points):
    points = np.asarray(points, dtype=float)
    root_mean_square = np.sqrt(np.mean(np.square(points), axis=-1))
    mean_cosine_minus_one = -2 * np.mean(np.square(np.sin(np.pi * points)), axis=-1)
    # expm1 zachowuje dokładność, gdy wykładnik jest bliski zeru.
    return -20 * np.expm1(-0.2 * root_mean_square) - np.e * np.expm1(mean_cosine_minus_one)


def griewank(points):
    points = np.asarray(points, dtype=float)
    coordinate_indices = np.arange(1, points.shape[-1] + 1)
    cosine_product = np.prod(np.cos(points / np.sqrt(coordinate_indices)), axis=-1)
    return np.sum(np.square(points), axis=-1) / 4000 + (1 - cosine_product)


SCHWEFEL_OPTIMUM = 420.968746359982
# Pełna precyzja przesunięcia zamiast 418.9829 daje f(x*) = 0 zgodnie z poleceniem.
SCHWEFEL_OFFSET = SCHWEFEL_OPTIMUM * np.sin(np.sqrt(SCHWEFEL_OPTIMUM))


def schwefel(points):
    points = np.asarray(points, dtype=float)
    terms = SCHWEFEL_OFFSET - points * np.sin(np.sqrt(np.abs(points)))
    # W dziedzinie zadania ujemne reszty przy minimum to błędy zaokrąglenia.
    return np.sum(np.maximum(terms, 0.0), axis=-1)


BENCHMARKS = {
    "a": Benchmark("Sphere", sphere, (-5.12, 5.12), 0.0),
    "b": Benchmark("Rosenbrock", rosenbrock, (-5.0, 10.0), 1.0),
    "c": Benchmark("Rastrigin", rastrigin, (-5.12, 5.12), 0.0),
    "d": Benchmark("Ackley", ackley, (-32.768, 32.768), 0.0),
    "e": Benchmark("Griewank", griewank, (-600.0, 600.0), 0.0),
    "f": Benchmark("Schwefel", schwefel, (-500.0, 500.0), SCHWEFEL_OPTIMUM),
}
