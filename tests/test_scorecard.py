from __future__ import annotations

import unittest

from tracebench.scorecard import SCORECARD_VERSION, build_scorecard
from tracebench.rke import role_evaluation


def _record(score: float, *, roles: dict[str, float], success: bool | None = None, **extra):
    evaluation = {
        "score": score,
        "max_score": 10.0,
        "success": score >= 8.0 if success is None else success,
        "per_role": {"roles": {
            role: {"normalized_score": value} for role, value in roles.items()
        }},
    }
    return {"evaluation": evaluation, **extra}


class ScorecardTests(unittest.TestCase):
    def test_upstream_block_is_not_counted_as_employee_failure(self):
        episode = {
            "stages": [{"role": "reviewer", "stage_id": "integrate"}],
            "checks": [{"check_id": "integration", "owner_role": "reviewer", "weight": 3}],
        }
        records = [{
            "check_id": "integration", "score": 0, "max_score": 3,
            "attribution_status": "blocked_by_upstream",
        }]
        roles = role_evaluation(records, episode)["roles"]["reviewer"]
        self.assertIsNone(roles["normalized_score"])
        self.assertEqual(roles["raw_normalized_score"], 0.0)
        self.assertEqual(roles["attribution_status"], "blocked_by_upstream")

    def test_balanced_score_exposes_weak_role_and_tail_failures(self):
        growth = [_record(8, roles={"leader": 8, "reviewer": 8})]
        heldout = [
            _record(10, roles={"leader": 10, "reviewer": 2}),
            _record(2, roles={"leader": 8, "reviewer": 2}),
            _record(8, roles={"leader": 8, "reviewer": 2}),
            _record(10, roles={"leader": 10, "reviewer": 2}),
        ]
        scorecard = build_scorecard(
            growth, heldout, usage={"model_requests": 10, "total_tokens": 1000, "latency_ms": 50},
            final_state={"organization": {"change_cost": 2}},
            expected_roles=["leader", "reviewer"],
        )

        self.assertEqual(scorecard["version"], SCORECARD_VERSION)
        self.assertEqual(scorecard["primary_result"]["value"], 7.5)
        hard = scorecard["hard_outcomes"]
        self.assertEqual(hard["heldout"]["catastrophic_failure_rate"], 0.25)
        self.assertEqual(hard["heldout_role_robustness"]["weakest_role"], "reviewer")
        self.assertEqual(hard["heldout_role_robustness"]["weakest_role_score"], 2.0)
        self.assertLess(hard["transfer"]["balanced_transfer_score"], 7.5)
        self.assertEqual(scorecard["circular_peer_evaluation"]["status"], "unavailable")
        self.assertEqual(scorecard["checkpoint_judge"]["status"], "unavailable")

    def test_optional_evidence_is_separate_and_missing_roles_are_not_zero(self):
        heldout = [_record(
            8, roles={"leader": 8},
            cpe_evaluation={"metrics": {"proposal_quality": 4, "false_veto": 1}},
            checkpoint_judge={"metrics": {"decision_quality": 3, "evidence_use": 5}},
        )]
        scorecard = build_scorecard(
            [], heldout, usage={}, final_state={"organization": {}},
            expected_roles=["leader", "reviewer"], execution_valid=False,
        )

        roles = scorecard["hard_outcomes"]["heldout_role_robustness"]
        self.assertEqual(roles["weakest_role_score"], 8.0)
        self.assertEqual(roles["missing_roles"], ["reviewer"])
        self.assertEqual(roles["coverage_rate"], 0.5)
        self.assertFalse(scorecard["primary_result"]["ranking_eligible"])
        self.assertEqual(scorecard["circular_peer_evaluation"]["dimension_means"]["proposal_quality"], 4.0)
        self.assertEqual(scorecard["checkpoint_judge"]["dimension_means"]["evidence_use"], 5.0)


if __name__ == "__main__":
    unittest.main()
