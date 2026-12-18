from __future__ import annotations

import unittest

from tracebench.organization import build_organization_manifest, build_organization_stream, validate_organization_manifest


class OrganizationBenchmarkTests(unittest.TestCase):
    def test_full_manifest_has_expected_tiers_and_freeze_contract(self) -> None:
        manifest = build_organization_manifest()
        validate_organization_manifest(manifest)
        self.assertEqual(len(manifest["streams"]), 48)
        self.assertEqual(sum(item["team_size"] == 5 for item in manifest["streams"]), 32)
        self.assertEqual(sum(item["team_size"] == 8 for item in manifest["streams"]), 16)

    def test_profiles_do_not_bind_strength_to_leadership(self) -> None:
        strong = build_organization_stream(5, "aligned_strong_leader", "MEM", 1)
        veteran = build_organization_stream(5, "veteran_weak_leader", "MEM", 2)
        misplaced = build_organization_stream(5, "strong_model_misassigned", "MEM", 3)
        self.assertEqual(strong["initial_organization"]["leader_agent_id"], "e1")
        self.assertEqual(veteran["initial_organization"]["leader_agent_id"], "e5")
        self.assertEqual(misplaced["initial_organization"]["leader_agent_id"], "e3")
        self.assertEqual(len(strong["frozen_test_phase"]["episodes"]), 12)


if __name__ == "__main__":
    unittest.main()
