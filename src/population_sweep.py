"""Compare genetic algorithm population sizes under an evaluation budget."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import NullLocator
import numpy as np

from benchmarks import BENCHMARKS
from main import GENERATIONS, POPULATION_SIZE, run_trials


DEFAULT_BUDGET = POPULATION_SIZE + GENERATIONS * (POPULATION_SIZE - 1)
DEFAULT_SIZES = (10, 15, 20, 30, 40, POPULATION_SIZE, 90, 120, 180, 240)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "population-sweep.png"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="Population sizes to compare (default: %(default)s)")
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=tuple(BENCHMARKS),
                        help="Benchmark keys to include (default: all)")
    parser.add_argument("--dimensions", type=int, nargs="+", default=(30,),
                        help="Dimensions to test (default: %(default)s)")
    parser.add_argument("--runs", type=int, default=8,
                        help="Independent runs per configuration (default: %(default)s)")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET,
                        help="Maximum objective evaluations per run (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Plot file (default: %(default)s)")
    parser.add_argument("--no-rank-panel", action="store_true",
                        help="Leave the mean rank panel out of the plot")
    args = parser.parse_args()

    args.sizes = tuple(sorted(set(args.sizes)))
    args.dimensions = tuple(sorted(set(args.dimensions)))
    args.benchmarks = tuple(dict.fromkeys(args.benchmarks))
    if len(args.sizes) < 2 or args.sizes[0] < 2:
        parser.error("--sizes requires at least two distinct sizes of 2 or more")
    if args.dimensions[0] < 2:
        parser.error("--dimensions must be at least 2")
    if args.runs < 2:
        parser.error("--runs must be at least 2")
    if args.budget < 2 * args.sizes[-1] - 1:
        parser.error("--budget must cover the largest initial population and one generation")
    if not args.output.suffix:
        args.output = args.output.with_suffix(".png")
    return args


def run_sweep(args):
    results = {}
    for benchmark_key in args.benchmarks:
        name = BENCHMARKS[benchmark_key].name
        for dimension in args.dimensions:
            print(f"\n{name}, n={dimension}", flush=True)
            final_scores = []
            for size in args.sizes:
                # The initial population is evaluated once. One elite is reused per generation.
                generations = (args.budget - size) // (size - 1)
                evaluations = size + generations * (size - 1)
                trials = run_trials(
                    dimension, benchmark_key=benchmark_key, population_size=size,
                    generations=generations, run_count=args.runs,
                )
                scores = [best_history[-1] for _, best_history, _, _ in trials]
                final_scores.append(scores)
                print(
                    f"  Size {size:>4} | {generations:>4} generations | "
                    f"{evaluations:>6} evaluations | median f(x) = {np.median(scores):.6g}",
                    flush=True,
                )

            quartiles = np.percentile(final_scores, [25, 50, 75], axis=1)
            results[benchmark_key, dimension] = quartiles
            print(f"  Lowest median at population size {args.sizes[quartiles[1].argmin()]}.",
                  flush=True)
    return results


def mean_ranks(results):
    """Rank sizes within each benchmark and dimension, giving ties the same rank."""
    medians = np.array([quartiles[1] for quartiles in results.values()])
    better_counts = np.sum(medians[:, None, :] < medians[:, :, None], axis=2)
    return 1 + better_counts.mean(axis=0)


def plot_sweep(args, results, ranks):
    panel_count = len(results) + (ranks is not None)
    columns = min(3, panel_count)
    rows = (panel_count + columns - 1) // columns
    figure = Figure(figsize=(5 * columns, 3.4 * rows + 0.6), layout="constrained")
    axes = list(figure.subplots(rows, columns, squeeze=False).flat)
    figure.suptitle(
        f"Population size comparison\n"
        f"{args.runs} runs per size, up to {args.budget:,} evaluations per run"
    )

    if ranks is not None:
        axis = axes.pop(0)
        axis.plot(args.sizes, ranks, "o-", color="tab:purple")
        axis.set(title="All benchmark and dimension pairs", ylabel="Mean rank (lower is better)")
        axis.axvline(args.sizes[ranks.argmin()], color="0.5", linestyle=":", zorder=0)

    for axis, ((benchmark_key, dimension), (lower, median, upper)) in zip(axes, results.items()):
        axis.plot(args.sizes, median, "o-", label="Median")
        axis.fill_between(args.sizes, lower, upper, alpha=0.2, label="Middle 50%")
        if lower.min() > 0:
            axis.set_yscale("log")
        axis.set(title=f"{BENCHMARKS[benchmark_key].name}, n={dimension}",
                 ylabel="Final best objective value")
        axis.legend(loc="best")

    for axis in axes[len(results):]:
        figure.delaxes(axis)
    for axis in figure.axes:
        axis.set_xscale("log")
        axis.set(xlabel="Population size", xticks=args.sizes, xticklabels=args.sizes)
        axis.xaxis.set_minor_locator(NullLocator())
        axis.grid(axis="y", alpha=0.25)
    return figure


def main():
    args = parse_args()
    results = run_sweep(args)
    ranks = None
    if len(results) > 1:
        ranks = mean_ranks(results)
        best_index = ranks.argmin()
        print(f"\nLowest mean rank at population size {args.sizes[best_index]} "
              f"(rank {ranks[best_index]:.2f}).")

    figure = plot_sweep(args, results, None if args.no_rank_panel else ranks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    print(f"Plot saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
