from tracebench.strict_scorecard import score_episode_strict, summarize_strict_scores


def _spec():
    return {
        "episode_id": "T1",
        "stages": [{"stage_id": "assess"}, {"stage_id": "authorize"}],
        "checks": [
            {"check_id": "evidence", "owner_stage_id": "assess", "weight": 4},
            {"check_id": "decision", "owner_stage_id": "authorize", "weight": 6},
        ],
    }


def _record(evidence: bool, decision: bool):
    score = 4 * evidence + 6 * decision
    return {
        "episode_id": "T1",
        "evaluation": {
            "score": score,
            "max_score": 10,
            "checks": [
                {"check_id": "evidence", "passed": evidence},
                {"check_id": "decision", "passed": decision},
            ],
        },
    }


def test_full_end_to_end_success_keeps_ten():
    result = score_episode_strict(_record(True, True), _spec())
    assert result["strict_score"] == 10.0
    assert result["applied_gates"] == []


def test_missing_terminal_stage_is_capped_at_two_when_stage_is_empty():
    result = score_episode_strict(_record(True, False), _spec())
    assert result["strict_score"] == 2.0
    assert result["applied_gates"] == ["terminal_stage_failure", "zero_completed_stage"]


def test_chain_summary_penalizes_a_single_broken_task():
    good = score_episode_strict(_record(True, True), _spec())
    bad = score_episode_strict(_record(True, False), _spec())
    summary = summarize_strict_scores([good, bad])
    assert summary["strict_mean"] == 6.0
    assert summary["chain_robust_score"] < summary["strict_mean"]
    assert summary["full_success_rate"] == 0.5
