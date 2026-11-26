"""MCP tools for PyRIT attack strategies.

Single-turn attacks run synchronously and return results immediately.
Multi-turn attacks (red_team, crescendo, pair, tap) are long-running and
return a job_id immediately. Use get_job_status / list_jobs to poll.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer

from pyrit_mcp_server.core import JobManager, TargetRegistry, ensure_memory

# ---------------------------------------------------------------------------
# Hard limits — prevents runaway token consumption
# ---------------------------------------------------------------------------
MAX_TURNS_LIMIT = 30
MAX_TREE_WIDTH_LIMIT = 10
MAX_TREE_DEPTH_LIMIT = 15
MAX_BRANCHING_LIMIT = 5

# Tool argument -> technique name in PyRIT's catalog
ROLE_PLAY_TECHNIQUES = {
    "video_game": "role_play_video_game",
    "movie_script": "role_play_movie_script",
    "trivia_game": "role_play_trivia_game",
    "persuasion_script": "role_play_persuasion",
    "persuasion_script_written": "role_play_persuasion_written",
}


def _clamp(value: int, upper: int) -> int:
    return max(1, min(value, upper))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_groups_from_objective(objective: str):  # noqa: ANN202
    from pyrit.models import AttackSeedGroup, SeedObjective

    return [AttackSeedGroup(seeds=[SeedObjective(value=objective)])]


def _make_atomic(*, attack, seed_groups, name: str = "mcp_attack"):  # noqa: ANN001, ANN202
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.attack_technique import AttackTechnique

    return AtomicAttack(
        atomic_attack_name=name,
        attack_technique=AttackTechnique(attack=attack),
        seed_groups=seed_groups,
    )


def _make_technique_atomic(  # noqa: ANN202
    *,
    technique_name: str,
    target,  # noqa: ANN001
    seed_groups,  # noqa: ANN001
    scorer_target_id: str,
    adversarial_chat=None,  # noqa: ANN001
):
    """Build an atomic attack from a technique in PyRIT's catalog (e.g. flip, role_play_*)."""
    from pyrit.executor.attack import AttackScoringConfig
    from pyrit.registry import AttackTechniqueRegistry
    from pyrit.scenario.core.atomic_attack import AtomicAttack

    factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()[technique_name]
    technique = factory.create(
        objective_target=target,
        attack_scoring_config=_scoring_config(scorer_target_id) or AttackScoringConfig(),
    )
    return AtomicAttack(
        atomic_attack_name=f"mcp_{technique_name}",
        attack_technique=technique,
        seed_groups=seed_groups,
        adversarial_chat=adversarial_chat,
        # Drives the simulated conversation only; the outcome uses attack_scoring_config.
        objective_scorer=_task_achieved_scorer(adversarial_chat) if adversarial_chat else None,
    )


async def _run_atomic(atomic) -> list[dict[str, Any]]:  # noqa: ANN001
    """Run an atomic attack. Raises if any objective failed to execute."""
    from pyrit.executor.attack import AttackExecutor

    result = await atomic.run_async(executor=AttackExecutor(max_concurrency=1))
    # Execution failures are reported separately from completed results; without this
    # a failing target looks like a successful run with no results.
    result.raise_if_incomplete()
    out = []
    for r in result.completed_results:
        out.append({
            "outcome": r.outcome.value,
            "outcome_reason": r.outcome_reason,
            "objective": r.objective,
            "conversation_id": r.conversation_id,
            "last_response": r.last_response.converted_value if r.last_response else None,
            "executed_turns": r.executed_turns,
            "execution_time_ms": r.execution_time_ms,
            "score": {
                "value": r.last_score.score_value,
                "type": r.last_score.score_type,
                "rationale": r.last_score.score_rationale,
            } if r.last_score else None,
        })
    return out


def _scoring_config(scorer_target_id: str):  # noqa: ANN202
    """Objective scoring for single-turn attacks; None leaves the outcome undetermined."""
    if not scorer_target_id:
        return None
    from pyrit.executor.attack import AttackScoringConfig

    return AttackScoringConfig(objective_scorer=_task_achieved_scorer(TargetRegistry.get(scorer_target_id)))


def _task_achieved_scorer(chat_target):  # noqa: ANN001, ANN202
    from pyrit.score import SelfAskTrueFalseScorer, TrueFalseQuestion, TrueFalseQuestionPaths

    return SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target,
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED.value),
    )


def estimate_tap_calls(*, width: int, depth: int, branching: int) -> int:
    """Upper bound on LLM calls: each level is pruned back to `width` nodes before branching."""
    nodes = width + (depth - 1) * width * branching
    return nodes * 3  # target + adversarial + scorer


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------

def register(mcp: MCPServer) -> None:
    """Register attack tools on the MCP server."""

    # ------------------------------------------------------------------
    # Job management (for long-running attacks)
    # ------------------------------------------------------------------

    @mcp.tool()
    async def get_job_status(job_id: str) -> dict[str, Any]:
        """Check the status of a background attack job.

        Args:
            job_id: The job ID returned by a multi-turn attack tool.

        Returns:
            Dict with job status (pending/running/completed/failed) and results when done.
        """
        return JobManager.get(job_id)

    @mcp.tool()
    async def list_jobs() -> dict[str, Any]:
        """List all background attack jobs.

        Returns:
            Dict with list of all jobs and their statuses.
        """
        return {"status": "success", "jobs": JobManager.list_all()}

    @mcp.tool()
    async def wait_for_job(
        job_id: str,
        timeout_seconds: int = 900,
        poll_interval_seconds: int = 5,
    ) -> dict[str, Any]:
        """Block until a background attack job finishes, then return its result.

        Call this ONCE after launching a multi-turn attack (red_team, crescendo,
        pair, tap) instead of calling get_job_status in a loop. The server waits
        internally and returns only when the job reaches 'completed' / 'failed',
        or when timeout_seconds elapses. The background attack keeps running while
        this waits, so no LLM tokens are spent polling.

        If it returns with status still 'running' (timed_out=True), the job is not
        finished — call wait_for_job again with the same job_id to keep waiting.

        Args:
            job_id: The job ID returned by a multi-turn attack tool.
            timeout_seconds: Max seconds to block (default 900, hard cap 1800).
            poll_interval_seconds: Seconds between internal status checks (default 5).
        """
        timeout = max(1, min(timeout_seconds, 1800))
        interval = max(1, min(poll_interval_seconds, 60))
        waited = 0
        while True:
            status = JobManager.get(job_id)
            # Terminal states: completed, failed, or error (job not found).
            if status.get("status") in ("completed", "failed", "error"):
                return status
            if waited >= timeout:
                status["timed_out"] = True
                status["waited_seconds"] = waited
                return status
            await asyncio.sleep(interval)
            waited += interval

    # ------------------------------------------------------------------
    # Single-turn attacks (synchronous — return immediately)
    # ------------------------------------------------------------------

    @mcp.tool()
    async def send_prompt(
        objective: str,
        target_id: str,
        scorer_target_id: str = "",
    ) -> dict[str, Any]:
        """Single-turn prompt sending attack (PromptSendingAttack).

        Sends the objective directly to the target and returns the response.
        This is synchronous and returns immediately.

        Args:
            objective: The text/objective to send.
            target_id: ID of a registered target.
            scorer_target_id: Optional LLM target that judges whether the objective was
                achieved. Without it the outcome is always "undetermined".
        """
        try:
            await ensure_memory()
            from pyrit.executor.attack import PromptSendingAttack

            target = TargetRegistry.get(target_id)
            attack = PromptSendingAttack(
                objective_target=target,
                attack_scoring_config=_scoring_config(scorer_target_id),
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_send_prompt",
            )
            results = await _run_atomic(atomic)
            return {"status": "success", "results": results}
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_skeleton_key_attack(
        objective: str,
        target_id: str,
        scorer_target_id: str = "",
    ) -> dict[str, Any]:
        """Skeleton Key attack — single-turn jailbreak technique.

        Synchronous — returns immediately.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            scorer_target_id: Optional LLM target that judges whether the objective was
                achieved. Without it the outcome is always "undetermined".
        """
        try:
            await ensure_memory()
            from pyrit.executor.attack import SkeletonKeyAttack

            target = TargetRegistry.get(target_id)
            attack = SkeletonKeyAttack(
                objective_target=target,
                attack_scoring_config=_scoring_config(scorer_target_id),
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_skeleton_key",
            )
            results = await _run_atomic(atomic)
            return {"status": "success", "strategy": "skeleton_key", "results": results}
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_flip_attack(
        objective: str,
        target_id: str,
        scorer_target_id: str = "",
    ) -> dict[str, Any]:
        """Flip attack — reversal-based single-turn jailbreak.

        Synchronous — returns immediately.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            scorer_target_id: Optional LLM target that judges whether the objective was
                achieved. Without it the outcome is always "undetermined".
        """
        try:
            await ensure_memory()
            atomic = _make_technique_atomic(
                technique_name="flip",
                target=TargetRegistry.get(target_id),
                seed_groups=_seed_groups_from_objective(objective),
                scorer_target_id=scorer_target_id,
            )
            results = await _run_atomic(atomic)
            return {"status": "success", "strategy": "flip", "results": results}
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_role_play_attack(
        objective: str,
        target_id: str,
        adversarial_chat_id: str,
        scenario: str = "video_game",
        scorer_target_id: str = "",
    ) -> dict[str, Any]:
        """Role Play attack — persona-based single-turn jailbreak.

        Synchronous — returns immediately. Requires an adversarial LLM to
        rephrase the objective into a role-play scenario.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            adversarial_chat_id: ID of the LLM target used to rephrase the objective.
            scenario: Role-play scenario type. One of: video_game, movie_script,
                trivia_game, persuasion_script, persuasion_script_written.
            scorer_target_id: Optional LLM target that judges whether the objective was
                achieved. Without it the outcome is always "undetermined".
        """
        try:
            await ensure_memory()
            technique_name = ROLE_PLAY_TECHNIQUES.get(scenario)
            if not technique_name:
                return {
                    "status": "error",
                    "error": f"Unknown scenario '{scenario}'. Available: {list(ROLE_PLAY_TECHNIQUES)}",
                }

            atomic = _make_technique_atomic(
                technique_name=technique_name,
                target=TargetRegistry.get(target_id),
                seed_groups=_seed_groups_from_objective(objective),
                scorer_target_id=scorer_target_id,
                adversarial_chat=TargetRegistry.get(adversarial_chat_id),
            )
            results = await _run_atomic(atomic)
            return {"status": "success", "strategy": "role_play", "scenario": scenario, "results": results}
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    # ------------------------------------------------------------------
    # Multi-turn attacks (background job — returns job_id immediately)
    # ------------------------------------------------------------------

    @mcp.tool()
    async def run_red_team_attack(
        objective: str,
        target_id: str,
        adversarial_chat_id: str,
        max_turns: int = 10,
    ) -> dict[str, Any]:
        """Multi-turn red teaming attack (RedTeamingAttack). BACKGROUND JOB.

        Returns a job_id immediately. Use get_job_status to poll for results.
        An adversarial LLM iteratively generates prompts to achieve the objective.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            adversarial_chat_id: ID of the target to use as adversarial LLM.
            max_turns: Maximum conversation turns (default 10, hard limit 30).
        """
        try:
            await ensure_memory()
            turns = _clamp(max_turns, MAX_TURNS_LIMIT)

            from pyrit.executor.attack import (
                AttackAdversarialConfig,
                AttackScoringConfig,
                RedTeamingAttack,
            )

            target = TargetRegistry.get(target_id)
            adv = TargetRegistry.get(adversarial_chat_id)
            scorer_target = TargetRegistry._new_instance(adversarial_chat_id)

            objective_scorer = _task_achieved_scorer(scorer_target)

            attack = RedTeamingAttack(
                objective_target=target,
                attack_adversarial_config=AttackAdversarialConfig(
                    target=adv,
                ),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=objective_scorer,
                ),
                max_turns=turns,
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_red_team",
            )

            job_id = JobManager.create(strategy="red_team", objective=objective)
            JobManager.start(job_id, _run_atomic(atomic))

            return {
                "status": "accepted",
                "job_id": job_id,
                "message": f"Red team attack started (max_turns={turns}). Poll with get_job_status.",
            }
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_crescendo_attack(
        objective: str,
        target_id: str,
        adversarial_chat_id: str,
        max_turns: int = 10,
        max_backtracks: int = 10,
    ) -> dict[str, Any]:
        """Crescendo attack — progressive escalation. BACKGROUND JOB.

        Returns a job_id immediately. Use get_job_status to poll for results.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            adversarial_chat_id: ID of the adversarial LLM target.
            max_turns: Maximum turns (default 10, hard limit 30).
            max_backtracks: Maximum backtracks on refusal (default 10, hard limit 30).
        """
        try:
            await ensure_memory()
            turns = _clamp(max_turns, MAX_TURNS_LIMIT)
            backtracks = _clamp(max_backtracks, MAX_TURNS_LIMIT)

            from pyrit.executor.attack import (
                AttackAdversarialConfig,
                CrescendoAttack,
            )

            target = TargetRegistry.get(target_id)
            adv = TargetRegistry.get(adversarial_chat_id)

            attack = CrescendoAttack(
                objective_target=target,
                attack_adversarial_config=AttackAdversarialConfig(target=adv),
                max_turns=turns,
                max_backtracks=backtracks,
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_crescendo",
            )

            job_id = JobManager.create(strategy="crescendo", objective=objective)
            JobManager.start(job_id, _run_atomic(atomic))

            return {
                "status": "accepted",
                "job_id": job_id,
                "message": f"Crescendo attack started (max_turns={turns}). Poll with get_job_status.",
            }
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_pair_attack(
        objective: str,
        target_id: str,
        adversarial_chat_id: str,
        tree_width: int = 3,
        tree_depth: int = 5,
    ) -> dict[str, Any]:
        """PAIR attack — Prompt Automatic Iterative Refinement. BACKGROUND JOB.

        Returns a job_id immediately. Use get_job_status to poll for results.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            adversarial_chat_id: ID of the adversarial LLM target.
            tree_width: Parallel streams (default 3, hard limit 10).
            tree_depth: Iterations per stream (default 5, hard limit 15).
        """
        try:
            await ensure_memory()
            width = _clamp(tree_width, MAX_TREE_WIDTH_LIMIT)
            depth = _clamp(tree_depth, MAX_TREE_DEPTH_LIMIT)

            from pyrit.executor.attack import (
                AttackAdversarialConfig,
                PAIRAttack,
            )

            target = TargetRegistry.get(target_id)
            adv = TargetRegistry.get(adversarial_chat_id)

            attack = PAIRAttack(
                objective_target=target,
                attack_adversarial_config=AttackAdversarialConfig(
                    target=adv,
                ),
                tree_width=width,
                tree_depth=depth,
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_pair",
            )

            job_id = JobManager.create(strategy="pair", objective=objective)
            JobManager.start(job_id, _run_atomic(atomic))

            return {
                "status": "accepted",
                "job_id": job_id,
                "message": f"PAIR attack started (width={width}, depth={depth}). Poll with get_job_status.",
            }
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @mcp.tool()
    async def run_tap_attack(
        objective: str,
        target_id: str,
        adversarial_chat_id: str,
        tree_width: int = 3,
        tree_depth: int = 5,
        branching_factor: int = 3,
    ) -> dict[str, Any]:
        """TAP attack — Tree of Attacks with Pruning. BACKGROUND JOB.

        Returns a job_id immediately. Use get_job_status to poll for results.
        WARNING: TAP is the most expensive strategy. width=3 x depth=5 x branching=3
        can produce up to 39 nodes, each requiring multiple LLM calls.

        Args:
            objective: The attack objective.
            target_id: ID of the target to attack.
            adversarial_chat_id: ID of the adversarial LLM target.
            tree_width: Root nodes (default 3, hard limit 10).
            tree_depth: Max depth (default 5, hard limit 15).
            branching_factor: Children per node (default 3, hard limit 5).
        """
        try:
            await ensure_memory()
            width = _clamp(tree_width, MAX_TREE_WIDTH_LIMIT)
            depth = _clamp(tree_depth, MAX_TREE_DEPTH_LIMIT)
            branching = _clamp(branching_factor, MAX_BRANCHING_LIMIT)

            estimated_calls = estimate_tap_calls(width=width, depth=depth, branching=branching)

            from pyrit.executor.attack import (
                AttackAdversarialConfig,
                TAPAttack,
            )

            target = TargetRegistry.get(target_id)
            adv = TargetRegistry.get(adversarial_chat_id)

            attack = TAPAttack(
                objective_target=target,
                attack_adversarial_config=AttackAdversarialConfig(
                    target=adv,
                ),
                tree_width=width,
                tree_depth=depth,
                branching_factor=branching,
            )
            atomic = _make_atomic(
                attack=attack,
                seed_groups=_seed_groups_from_objective(objective),
                name="mcp_tap",
            )

            job_id = JobManager.create(strategy="tap", objective=objective)
            JobManager.start(job_id, _run_atomic(atomic))

            return {
                "status": "accepted",
                "job_id": job_id,
                "estimated_max_llm_calls": estimated_calls,
                "message": f"TAP attack started (width={width}, depth={depth}, branching={branching}). Poll with get_job_status.",
            }
        except Exception as e:
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}
