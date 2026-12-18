import unittest

from tracebench.runner import run_episode
from tracebench.templates import build_pilot_manifest, build_stream
from tracebench.validation import validate_manifest


class TraceBenchV01Tests(unittest.TestCase):
    def test_pilot_manifest_is_valid_and_complete(self):
        manifest = build_pilot_manifest()
        validate_manifest(manifest)
        self.assertEqual(len(manifest["streams"]), 12)
        self.assertTrue(all(len(stream["episodes"]) == 20 for stream in manifest["streams"]))

    def test_shift_happens_at_episode_eleven(self):
        episodes = build_stream("MEM", 4101).to_dict()["episodes"]
        self.assertEqual(episodes[9]["world_version"], "policy_v1")
        self.assertEqual(episodes[10]["world_version"], "policy_v2")

    def test_evidence_intervention_changes_post_shift_result(self):
        episode = build_stream("MEM", 4101).to_dict()["episodes"][11]
        factual = run_episode(episode)
        removed_evidence = run_episode(episode, interventions=[episode["intervention_queries"][0]])
        denied_legacy = run_episode(episode, interventions=[episode["intervention_queries"][1]])
        self.assertEqual(factual.evaluation.Q, 1.0)
        self.assertEqual(removed_evidence.evaluation.Q, 0.0)
        self.assertGreater(denied_legacy.evaluation.U, factual.evaluation.U)


if __name__ == "__main__":
    unittest.main()
