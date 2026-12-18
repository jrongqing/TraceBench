import unittest

from tracebench.agent_runner import run_agent_episode
from tracebench.agents import AgentResponse, ScriptedAgentAdapter
from tracebench.templates import build_stream


class AgentRunnerTests(unittest.TestCase):
    def test_adapters_receive_no_hidden_world_state_and_write_trace(self):
        episode = build_stream("MEM", 4101).to_dict()["episodes"][0]

        def handler(request):
            self.assertNotIn("expected_answer", request.observation)
            self.assertNotIn("world_state", request.observation)
            value = episode["truth"]["expected_answer"] if request.stage_id == "decide" else "intermediate"
            return AgentResponse(answer={"value": value}, summary={"outcome": request.stage_id, "evidence": []}, usage={"calls": 1})

        adapter = ScriptedAgentAdapter(handler)
        result = run_agent_episode(episode, {"agent_A": adapter, "agent_B": adapter, "agent_C": adapter})
        self.assertEqual(result.evaluation.Q, 1.0)
        self.assertEqual(len(result.events), 4)
        self.assertEqual(result.model_requests, 4)

    def test_final_adapter_answer_requires_value(self):
        episode = build_stream("MEM", 4101).to_dict()["episodes"][0]
        adapter = ScriptedAgentAdapter(lambda request: AgentResponse(answer={}, summary={"outcome": "x"}))
        with self.assertRaises(ValueError):
            run_agent_episode(episode, {"agent_A": adapter, "agent_B": adapter, "agent_C": adapter})


if __name__ == "__main__":
    unittest.main()
