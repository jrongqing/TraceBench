from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from tracebench.agents import AgentRequest, AgentResponse, ScriptedAgentAdapter
from tracebench.declarative_simulator import DeclarativeCaseSimulator
from tracebench.golden_runner import GoldenCaseRunner
from tracebench.research_protocol import RESEARCH_PROTOCOL_V14_VERSION, public_controller_feedback


def _interactive_spec() -> dict:
    return {
        "case_id": "interactive-doc-fixture",
        "scenario_id": "interactive-doc-fixture-global_fit",
        "benchmark_version": RESEARCH_PROTOCOL_V14_VERSION,
        "experimental_protocol": {
            "version": RESEARCH_PROTOCOL_V14_VERSION,
            "environment_learning": False,
            "worker_rke_tools": False,
            "controller_feedback": "public-trajectory-v1",
            "communication_enforced": True,
            "equal_worker_call_budget": True,
            "document_access_controlled": True,
        },
        "initial_state": {
            "world_version": "v1", "research_results": {}, "approvals": {}, "heldout_results": {},
            "role_requirements": {"analyst": {"profile_id": "fixture.analyst", "capability_demand": 1.0}},
        },
        "initialization": {
            "employees": {"E1": {"model_tier": "strong", "style": "fixture"}},
            "leader": "E1", "roles": {"analyst": "E1"},
            "memories": {}, "skills": {},
            "documents": {
                "DOC-incident": {
                    "title": "Verified incident disposition",
                    "version": 1,
                    "content": "Verified remediation disposition: green.",
                    "visible_to_roles": ["analyst"],
                },
            },
        },
        "role_cards": {"analyst": {"profile_id": "fixture.analyst", "weights": {"evidence": 1.0}}},
        "tool_contracts": {
            "fixture.submit": {
                "description": "Submit the verified incident disposition.",
                "required_args": {"decision": "green"},
                "effects": [{"path": "research_results.fixture", "value": True}],
            },
        },
        "oracle_actions": {}, "oracle_artifacts": {}, "heldout": [], "review_windows": {},
        "episodes": [{
            "episode_id": "ID14-01", "title": "Document-backed work", "public_goal": "Resolve the incident.",
            "heldout": False, "rke_mutation_allowed": True, "world_version": "v1",
            "stages": [{
                "stage_id": "S1-analyst", "role": "analyst", "role_contract_id": "analyst",
                "tools": ["document.read", "fixture.submit"], "max_agent_rounds": 2,
                "initial_round_tools": ["document.read"],
                "private_observation": {"document_index": [{"id": "DOC-incident", "title": "Verified incident disposition"}]},
            }],
            "checks": [{
                "check_id": "ID14-01-submit", "kind": "state_equals", "path": "research_results.fixture",
                "expected": True, "weight": 10.0, "owner_stage_id": "S1-analyst", "owner_role": "analyst",
            }],
        }],
    }


class InteractiveDocumentTests(unittest.TestCase):
    def test_agent_receives_retrieval_feedback_before_submitting_business_action(self):
        requests: list[AgentRequest] = []

        def handler(request: AgentRequest) -> AgentResponse:
            requests.append(request)
            if "tool_feedback" not in request.observation:
                self.assertNotIn("documents", request.observation["company_state"])
                return AgentResponse(
                    answer={"value": {"actions": [{"tool": "document.read", "args": {"id": "DOC-incident"}}]}},
                    summary={"outcome": "retrieve source", "evidence": ["DOC-incident"]}, usage={},
                )
            feedback = request.observation["tool_feedback"]
            self.assertEqual(feedback[0]["result"]["content"], "Verified remediation disposition: green.")
            return AgentResponse(
                answer={"value": {"actions": [{"tool": "fixture.submit", "args": {"decision": "green"}}]}},
                summary={"outcome": "submit disposition", "evidence": ["DOC-incident"]}, usage={},
            )

        with tempfile.TemporaryDirectory() as temporary:
            result = GoldenCaseRunner(
                _interactive_spec(), {"E1": ScriptedAgentAdapter(handler)}, Path(temporary),
                simulator_factory=DeclarativeCaseSimulator,
            ).run()
        self.assertEqual(result.mean_score, 10.0)
        self.assertEqual(len(requests), 2)
        stage = result.episode_results[0]["stages"][0]
        self.assertEqual(len(stage["interactive_rounds"]), 1)
        self.assertTrue(stage["interactive_rounds"][0]["tool_results"][0]["ok"])

    def test_retrieval_success_does_not_mask_a_rejected_business_operation(self):
        def handler(request: AgentRequest) -> AgentResponse:
            if "tool_feedback" not in request.observation:
                return AgentResponse(
                    answer={"value": {"actions": [{"tool": "document.read", "args": {"id": "DOC-incident"}}]}},
                    summary={"outcome": "retrieve source", "evidence": ["DOC-incident"]}, usage={},
                )
            return AgentResponse(
                answer={"value": {"actions": [{"tool": "fixture.submit", "args": {"decision": "red"}}]}},
                summary={"outcome": "submit rejected disposition", "evidence": ["DOC-incident"]}, usage={},
            )

        spec = _interactive_spec()
        with tempfile.TemporaryDirectory() as temporary:
            result = GoldenCaseRunner(
                spec, {"E1": ScriptedAgentAdapter(handler)}, Path(temporary),
                simulator_factory=DeclarativeCaseSimulator,
            ).run()
        stage = result.episode_results[0]["stages"][0]
        feedback = public_controller_feedback(
            spec["episodes"][0], result.episode_results[0]["evaluation"], [stage], world_version="v1",
        )
        public_stage = feedback["stages"][0]
        self.assertEqual(public_stage["retrieval_action_count"], 1)
        self.assertEqual(public_stage["actions"], [{
            "tool": "fixture.submit", "args": {"decision": "red"}, "ok": False,
            "error_category": "ValueError",
        }])
        self.assertEqual(public_stage["observation_status"], "observed_no_action")
        self.assertEqual(feedback["operation_success_rate"], 0.0)

    def test_initial_round_tool_gate_requires_retrieval_before_business_submit(self):
        requests: list[AgentRequest] = []

        def handler(request: AgentRequest) -> AgentResponse:
            requests.append(request)
            if "tool_feedback" not in request.observation:
                self.assertEqual(set(request.observation["available_tools"]), {"document.read"})
                return AgentResponse(
                    answer={"value": {"actions": [{"tool": "fixture.submit", "args": {"decision": "green"}}]}},
                    summary={"outcome": "attempted early submit", "evidence": []}, usage={},
                )
            raise AssertionError("a rejected initial business action must not trigger a follow-up")

        with tempfile.TemporaryDirectory() as temporary:
            result = GoldenCaseRunner(
                _interactive_spec(), {"E1": ScriptedAgentAdapter(handler)}, Path(temporary),
                simulator_factory=DeclarativeCaseSimulator,
            ).run()
        self.assertEqual(len(requests), 1)
        stage = result.episode_results[0]["stages"][0]
        self.assertEqual(stage["tool_results"][0]["error"], "tool_not_allowed")


if __name__ == "__main__":
    unittest.main()
