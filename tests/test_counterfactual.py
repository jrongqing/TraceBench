import unittest

from tracebench.counterfactual import DAGValidationError, closed_loop, fixed_continuation


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.events = [
            {"event_id": "evidence", "dependencies": [], "value": 2},
            {"event_id": "proposal", "dependencies": ["evidence"], "value": 3},
            {"event_id": "verification", "dependencies": ["proposal"], "value": 4},
            {"event_id": "unrelated", "dependencies": [], "value": 9},
        ]
        self.change = {"evidence": {"event_id": "evidence", "dependencies": [], "value": 20}}

    def test_fixed_continuation_retains_all_descendants(self):
        result = fixed_continuation(self.events, self.change)
        self.assertEqual(result.changed_event_ids, ("evidence",))
        self.assertEqual(result.recomputed_event_ids, ())
        self.assertEqual(set(result.retained_event_ids), {"proposal", "verification", "unrelated"})

    def test_closed_loop_recomputes_only_descendants(self):
        seen = []

        def recompute(event, dependencies):
            seen.append(event["event_id"])
            return {**event, "value": sum(item["value"] for item in dependencies.values())}

        result = closed_loop(self.events, self.change, recompute)
        self.assertEqual(result.changed_event_ids, ("evidence",))
        self.assertEqual(result.recomputed_event_ids, ("proposal", "verification"))
        self.assertEqual(result.retained_event_ids, ("unrelated",))
        self.assertEqual(seen, ["proposal", "verification"])

    def test_invalid_graphs_are_rejected(self):
        with self.assertRaises(DAGValidationError):
            fixed_continuation([{"event_id": "a", "dependencies": ["missing"]}], {})
        with self.assertRaises(DAGValidationError):
            fixed_continuation([
                {"event_id": "a", "dependencies": ["b"]},
                {"event_id": "b", "dependencies": ["a"]},
            ], {})


if __name__ == "__main__":
    unittest.main()
