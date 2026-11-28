import csv
import random
import unittest
import uuid
from argparse import Namespace
from pathlib import Path

import cascade_study as study


class FixedRandom:
    """Provide a fixed sequence of threshold values for LT tests."""

    def __init__(self, values):
        self._values = iter(values)

    def random(self):
        return next(self._values)


class GraphTests(unittest.TestCase):
    def assert_simple_undirected(self, graph):
        for u, neighbors in enumerate(graph):
            self.assertNotIn(u, neighbors)
            for v in neighbors:
                self.assertIn(u, graph[v])

    def test_add_edge_is_undirected_and_ignores_self_loops(self):
        graph = [set() for _ in range(3)]
        study.add_edge(graph, 0, 1)
        study.add_edge(graph, 0, 0)

        self.assertEqual(graph, [{1}, {0}, set()])

    def test_generators_return_simple_undirected_graphs(self):
        generators = (
            lambda rng: study.erdos_renyi(20, 6, rng),
            lambda rng: study.watts_strogatz(20, 6, 0.1, rng),
            lambda rng: study.barabasi_albert(20, 3, rng),
        )
        for make_graph in generators:
            with self.subTest(generator=make_graph):
                graph = make_graph(random.Random(2026))
                self.assertEqual(len(graph), 20)
                self.assert_simple_undirected(graph)

    def test_watts_strogatz_preserves_edge_count(self):
        graph = study.watts_strogatz(30, 6, 0.4, random.Random(4))
        self.assertEqual(sum(map(len, graph)) // 2, 30 * 6 // 2)

    def test_generators_reject_invalid_parameters(self):
        with self.assertRaises(ValueError):
            study.watts_strogatz(10, 5, 0.1, random.Random(1))
        with self.assertRaises(ValueError):
            study.barabasi_albert(5, 5, random.Random(1))


class CascadeTests(unittest.TestCase):
    def test_ic_on_isolated_seed_and_zero_probability(self):
        isolated = [set(), set()]
        self.assertEqual(
            study.independent_cascade(isolated, {0}, 1.0, random.Random(1)),
            ({0}, 0, [1]),
        )

        edge = [{1}, {0}]
        self.assertEqual(
            study.independent_cascade(edge, {0}, 0.0, random.Random(1)),
            ({0}, 0, [1]),
        )

    def test_ic_probability_one_activates_reachable_component(self):
        graph = [{1}, {0, 2}, {1}, set()]
        active, rounds, curve = study.independent_cascade(
            graph, {0}, 1.0, random.Random(1)
        )
        self.assertEqual(active, {0, 1, 2})
        self.assertEqual(rounds, 2)
        self.assertEqual(curve, [1, 1, 1])

    def test_ic_star_depends_on_seed_location(self):
        graph = [{1, 2, 3, 4}, {0}, {0}, {0}, {0}]
        from_center = study.independent_cascade(graph, {0}, 1.0, random.Random(1))
        from_leaf = study.independent_cascade(graph, {1}, 1.0, random.Random(1))

        self.assertEqual(len(from_center[0]), 5)
        self.assertEqual(from_center[1], 1)
        self.assertEqual(len(from_leaf[0]), 5)
        self.assertEqual(from_leaf[1], 2)

    def test_lt_activates_when_threshold_is_below_incoming_influence(self):
        graph = [{1}, {0, 2}, {1}]
        active, rounds, curve = study.linear_threshold(
            graph, {0}, FixedRandom([0.9, 0.4, 0.9])
        )
        self.assertEqual(active, {0, 1, 2})
        self.assertEqual(rounds, 2)
        self.assertEqual(curve, [1, 1, 1])

    def test_lt_does_not_activate_when_threshold_exceeds_influence(self):
        graph = [{1}, {0, 2}, {1}]
        active, rounds, curve = study.linear_threshold(
            graph, {0}, FixedRandom([0.9, 0.75, 0.9])
        )
        self.assertEqual(active, {0})
        self.assertEqual(rounds, 0)
        self.assertEqual(curve, [1])

    def test_experiment_is_reproducible_and_has_expected_group_counts(self):
        args = Namespace(
            sizes=[10],
            mean_degree=4,
            graph_repeats=1,
            simulation_repeats=2,
            ic_probabilities=[0.0, 1.0],
            seed=42,
            output_dir=Path("unused"),
        )
        raw_first, summary_first = study.run_experiments(args)
        raw_second, summary_second = study.run_experiments(args)

        self.assertEqual(raw_first, raw_second)
        self.assertEqual(summary_first, summary_second)
        self.assertEqual(len(raw_first), 3 * (2 + 1) * 2)
        self.assertEqual(len(summary_first), 3 * (2 + 1))

    def test_csv_is_written_with_utf8_bom(self):
        rows = [{"model": "IC", "active_count": 1}]
        output = Path(__file__).resolve().parents[1] / f".test-runs-{uuid.uuid4().hex}.csv"
        try:
            study.write_csv(output, rows)
            data = output.read_bytes()
            self.assertTrue(data.startswith(b"\xef\xbb\xbf"))
            with output.open(encoding="utf-8-sig", newline="") as csv_file:
                self.assertEqual(list(csv.DictReader(csv_file)), [
                    {"model": "IC", "active_count": "1"}
                ])
        finally:
            output.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
