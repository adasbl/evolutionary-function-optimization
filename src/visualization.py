"""Wykresy zbieżności i populacji dla funkcji testowych."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_convergence(histories, *, benchmark_name, run_count):
    fig, axes = plt.subplots(
        len(histories), 1, figsize=(8, max(4, 3 * len(histories))),
        sharex=True, squeeze=False, layout="constrained",
    )
    fig.suptitle(f"{benchmark_name}: zbieżność (średnia z {run_count} przebiegów)")
    for ax, (dimension, (best_history, mean_history)) in zip(axes.flat, histories.items()):
        ax.plot(best_history, label="Najlepszy osobnik w populacji")
        ax.plot(mean_history, label="Średnia populacji")
        if min(best_history) > 0:
            ax.set_yscale("log")
        ax.set(ylabel="Wartość f(x)", title=f"n = {dimension}")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("Pokolenie")
    return fig


def plot_mutation_comparison(decreasing, constant, *, sigma_start, sigma_end, run_count):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(decreasing, label=f"Malejąca σ: {sigma_start:g} → {sigma_end:g}")
    ax.plot(constant, label=f"Stała σ: {sigma_start:g}")
    if min(decreasing.min(), constant.min()) > 0:
        ax.set_yscale("log")
    ax.set(
        xlabel="Pokolenie",
        ylabel="Średnia najlepsza wartość f(x)",
        title=f"Wpływ skali mutacji dla n=30 (średnia z {run_count} przebiegów)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def contour_grid(objective, lower, upper):
    axis_values = np.linspace(lower, upper, 501)
    x, y = np.meshgrid(axis_values, axis_values)
    values = objective(np.stack((x, y), axis=-1))
    low, high = values.min(), values.max()
    levels = low + (high - low) * np.geomspace(0.001, 0.9, 12)
    return x, y, values, levels


def plot_populations(snapshots, benchmark, *, run_number):
    columns = min(2, len(snapshots))
    rows = (len(snapshots) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(9, 3.5 * rows), layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    fig.suptitle(f"{benchmark.name}: populacja dla n=2 (przebieg {run_number}, blisko mediany)")
    lower, upper = benchmark.bounds
    optimum = benchmark.optimum_coordinate
    full_grid = contour_grid(benchmark.objective, lower, upper)
    last_generation = max(snapshots)
    for ax, (generation, population) in zip(axes, snapshots.items()):
        left, right = lower, upper
        grid = full_grid
        title = f"Pokolenie {generation}"
        if generation == last_generation:
            # Zbliżenie obejmuje populację i znane optimum, także poza początkiem układu.
            radius = max((upper - lower) * 1e-6, 1.15 * np.max(np.abs(population - optimum)))
            left, right = max(lower, optimum - radius), min(upper, optimum + radius)
            if left > lower or right < upper:
                grid = contour_grid(benchmark.objective, left, right)
                title += " (zbliżenie)"

        x, y, values, levels = grid
        ax.contour(x, y, values, levels=levels, colors="#9ca8b4")
        ax.scatter(population[:, 0], population[:, 1], s=18, alpha=0.65,
                   label="Populacja")
        ax.scatter(optimum, optimum, marker="x", color="darkred", s=55, label="Optimum")
        ax.set(xlim=(left, right), ylim=(left, right),
               xlabel="$x_1$", ylabel="$x_2$", title=title)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for ax in axes[len(snapshots):]:
        ax.set_visible(False)
    axes[0].legend(loc="upper right")
    return fig


def show_plots():
    """Wyświetl wszystkie przygotowane wykresy."""
    plt.show(block=True)
