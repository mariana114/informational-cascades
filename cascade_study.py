from __future__ import annotations

import argparse
import csv
import platform
import random
import statistics
import time
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean, stdev


Graph = list[set[int]]


def add_edge(graph: Graph, u: int, v: int) -> None:
    if u != v:
        graph[u].add(v)
        graph[v].add(u)


def erdos_renyi(n: int, mean_degree: float, rng: random.Random) -> Graph:
    """Generate G(n, p), choosing p for the requested expected degree."""
    graph: Graph = [set() for _ in range(n)]
    p = min(1.0, mean_degree / max(1, n - 1))
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                add_edge(graph, u, v)
    return graph


def watts_strogatz(n: int, k: int, beta: float, rng: random.Random) -> Graph:
    """Generate a Watts-Strogatz graph with even ring degree k."""
    if k < 2 or k >= n or k % 2:
        raise ValueError("Watts-Strogatz k must be even and satisfy 2 <= k < n")
    graph: Graph = [set() for _ in range(n)]
    half = k // 2
    for u in range(n):
        for offset in range(1, half + 1):
            add_edge(graph, u, (u + offset) % n)

    # Visit each clockwise ring edge once and optionally rewire its endpoint.
    for u in range(n):
        for offset in range(1, half + 1):
            old_v = (u + offset) % n
            if rng.random() < beta:
                graph[u].remove(old_v)
                graph[old_v].remove(u)
                candidates = [v for v in range(n) if v != u and v != old_v and v not in graph[u]]
                if candidates:
                    add_edge(graph, u, rng.choice(candidates))
                else:
                    add_edge(graph, u, old_v)
    return graph


def barabasi_albert(n: int, m: int, rng: random.Random) -> Graph:
    """Generate a preferential-attachment graph with m edges per new node."""
    if m < 1 or m >= n:
        raise ValueError("Barabasi-Albert m must satisfy 1 <= m < n")
    graph: Graph = [set() for _ in range(n)]
    initial = m + 1
    for u in range(initial):
        for v in range(u + 1, initial):
            add_edge(graph, u, v)

    for new_node in range(initial, n):
        chosen: set[int] = set()
        while len(chosen) < m:
            pool = [v for v in range(new_node) if v not in chosen]
            weights = [len(graph[v]) for v in pool]
            chosen.add(rng.choices(pool, weights=weights, k=1)[0])
        for v in chosen:
            add_edge(graph, new_node, v)
    return graph


def independent_cascade(
    graph: Graph, seeds: set[int], probability: float, rng: random.Random
) -> tuple[set[int], int, list[int]]:
    """Run IC; each newly active node gets one attempt per inactive neighbor."""
    active = set(seeds)
    frontier = set(seeds)
    curve = [len(active)]
    rounds = 0
    while frontier:
        newly_active: set[int] = set()
        for u in frontier:
            for v in graph[u]:
                if v not in active and v not in newly_active and rng.random() < probability:
                    newly_active.add(v)
        if not newly_active:
            break
        active.update(newly_active)
        frontier = newly_active
        rounds += 1
        curve.append(len(newly_active))
    return active, rounds, curve


def linear_threshold(
    graph: Graph, seeds: set[int], rng: random.Random
) -> tuple[set[int], int, list[int]]:
    """Run LT using w(u,v)=1/degree(v) and random thresholds in (0, 1)."""
    n = len(graph)
    thresholds = [rng.random() for _ in range(n)]
    influence = [0.0] * n
    active = set(seeds)
    activation_round = [-1] * n
    queue: deque[int] = deque()
    for u in seeds:
        activation_round[u] = 0
        queue.append(u)

    curve_counts: defaultdict[int, int] = defaultdict(int)
    curve_counts[0] = len(seeds)
    while queue:
        u = queue.popleft()
        next_round = activation_round[u] + 1
        for v in graph[u]:
            if v in active:
                continue
            degree = len(graph[v])
            if degree == 0:
                continue
            influence[v] += 1.0 / degree
            if influence[v] >= thresholds[v]:
                active.add(v)
                activation_round[v] = next_round
                curve_counts[next_round] += 1
                queue.append(v)

    rounds = max(activation_round, default=0)
    curve = [curve_counts[t] for t in range(rounds + 1)]
    return active, rounds, curve


def build_graph(topology: str, n: int, mean_degree: int, rng: random.Random) -> Graph:
    if topology == "erdos_renyi":
        return erdos_renyi(n, mean_degree, rng)
    if topology == "watts_strogatz":
        return watts_strogatz(n, mean_degree, beta=0.1, rng=rng)
    if topology == "barabasi_albert":
        return barabasi_albert(n, m=max(1, mean_degree // 2), rng=rng)
    raise ValueError(f"Unknown topology: {topology}")


def run_experiments(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    topologies = ("erdos_renyi", "watts_strogatz", "barabasi_albert")
    models = ("IC", "LT")
    raw: list[dict] = []

    for n in args.sizes:
        for topology_index, topology in enumerate(topologies):
            for graph_run in range(args.graph_repeats):
                graph_seed = args.seed + n * 100_000 + topology_index * 10_000 + graph_run
                graph = build_graph(topology, n, args.mean_degree, random.Random(graph_seed))
                seed_rng = random.Random(graph_seed + 1)
                seed_vertex = seed_rng.randrange(n)
                seeds = {seed_vertex}
                edge_count = sum(map(len, graph)) // 2

                for model_index, model in enumerate(models):
                    probabilities = args.ic_probabilities if model == "IC" else [None]
                    for probability_index, probability in enumerate(probabilities):
                        for simulation_run in range(args.simulation_repeats):
                            sim_seed = (
                                graph_seed
                                + model_index * 100_000
                                + probability_index * 10_000
                                + simulation_run
                            )
                            rng = random.Random(sim_seed)
                            if model == "IC":
                                active, rounds, curve = independent_cascade(
                                    graph, seeds, probability, rng
                                )
                            else:
                                active, rounds, curve = linear_threshold(graph, seeds, rng)
                            raw.append({
                                "topology": topology,
                                "model": model,
                                "vertices": n,
                                "edges": edge_count,
                                "mean_degree": 2 * edge_count / n,
                                "graph_run": graph_run,
                                "simulation_run": simulation_run,
                                "seed_vertex": seed_vertex,
                                "ic_probability": probability if model == "IC" else "",
                                "active_count": len(active),
                                "active_fraction": len(active) / n,
                                "rounds": rounds,
                                "new_active_by_round": ";".join(map(str, curve)),
                            })

    groups: defaultdict[tuple, list[dict]] = defaultdict(list)
    for row in raw:
        groups[(row["topology"], row["model"], row["vertices"], row["ic_probability"])].append(row)
    summary: list[dict] = []
    for (topology, model, n, probability), rows in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        summary.append({
            "topology": topology,
            "model": model,
            "vertices": n,
            "ic_probability": probability,
            "runs": len(rows),
            "mean_edges": mean(row["edges"] for row in rows),
            "mean_degree": mean(row["mean_degree"] for row in rows),
            "mean_active_count": mean(row["active_count"] for row in rows),
            "mean_active_fraction": mean(row["active_fraction"] for row in rows),
            "mean_rounds": mean(row["rounds"] for row in rows),
            "std_rounds": stdev(row["rounds"] for row in rows) if len(rows) > 1 else 0.0,
        })
    return raw, summary


def run_runtime_benchmark(args: argparse.Namespace) -> list[dict]:
    """Measure diffusion calls separately from graph generation and CSV output."""
    topologies = ("erdos_renyi", "watts_strogatz", "barabasi_albert")
    models = ("IC", "LT")
    graph_times: defaultdict[tuple, list[float]] = defaultdict(list)

    for n in args.sizes:
        for topology_index, topology in enumerate(topologies):
            for graph_run in range(args.graph_repeats):
                graph_seed = args.seed + n * 100_000 + topology_index * 10_000 + graph_run
                graph = build_graph(topology, n, args.mean_degree, random.Random(graph_seed))
                seed_vertex = random.Random(graph_seed + 1).randrange(n)
                seeds = {seed_vertex}

                for model_index, model in enumerate(models):
                    probabilities = args.ic_probabilities if model == "IC" else [None]
                    for probability_index, probability in enumerate(probabilities):
                        key = (model, topology, n, probability)

                        def make_rngs(count: int) -> list[random.Random]:
                            return [
                                random.Random(
                                    graph_seed
                                    + 5_000_000
                                    + model_index * 100_000
                                    + probability_index * 10_000
                                    + repeat
                                )
                                for repeat in range(count)
                            ]

                        for rng in make_rngs(args.warmup_runs):
                            if model == "IC":
                                independent_cascade(graph, seeds, probability, rng)
                            else:
                                linear_threshold(graph, seeds, rng)

                        # Prepare RNGs before timing so RNG construction is excluded.
                        rngs = make_rngs(args.batch_repetitions)
                        start = time.perf_counter()
                        for rng in rngs:
                            if model == "IC":
                                independent_cascade(graph, seeds, probability, rng)
                            else:
                                linear_threshold(graph, seeds, rng)
                        elapsed = time.perf_counter() - start
                        graph_times[key].append(1000.0 * elapsed / args.batch_repetitions)

    summary: list[dict] = []
    for (model, topology, n, probability), measurements in sorted(
        graph_times.items(), key=lambda item: tuple(map(str, item[0]))
    ):
        summary.append({
            "model": model,
            "topology": topology,
            "vertices": n,
            "ic_probability": probability if model == "IC" else "",
            "graph_repeats": len(measurements),
            "repetitions_per_graph": args.batch_repetitions,
            "mean_ms": statistics.mean(measurements),
            "std_ms_across_graphs": statistics.stdev(measurements) if len(measurements) > 1 else 0.0,
            "min_graph_mean_ms": min(measurements),
            "max_graph_mean_ms": max(measurements),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "timed_operation": "diffusion only; graph generation and file output excluded",
        })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 300, 600])
    parser.add_argument("--mean-degree", type=int, default=6)
    parser.add_argument("--graph-repeats", type=int, default=5)
    parser.add_argument("--simulation-repeats", type=int, default=10)
    parser.add_argument("--ic-probabilities", nargs="+", type=float, default=[0.10, 0.20, 0.30])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--runtime-benchmark",
        action="store_true",
        help="measure IC/LT runtime and write results/runtime_benchmark.csv",
    )
    parser.add_argument("--runtime-output", type=Path, default=Path("results/runtime_benchmark.csv"))
    parser.add_argument("--batch-repetitions", type=int, default=2000)
    parser.add_argument("--warmup-runs", type=int, default=10)
    args = parser.parse_args()
    if any(n <= args.mean_degree for n in args.sizes):
        parser.error("Each network size must be greater than --mean-degree")
    if args.graph_repeats < 1 or args.simulation_repeats < 1:
        parser.error("Repeat counts must be positive")
    if args.batch_repetitions < 1 or args.warmup_runs < 0:
        parser.error("Runtime repetitions must be positive (warmup runs may be zero)")
    if any(not 0.0 <= p <= 1.0 for p in args.ic_probabilities):
        parser.error("Each --ic-probabilities value must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    if args.runtime_benchmark:
        rows = run_runtime_benchmark(args)
        write_csv(args.runtime_output, rows)
        print(f"Saved {len(rows)} runtime groups to {args.runtime_output.resolve()}")
        return

    raw, summary = run_experiments(args)
    write_csv(args.output_dir / "cascade_raw.csv", raw)
    write_csv(args.output_dir / "cascade_summary.csv", summary)
    print(f"Saved {len(raw)} runs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
