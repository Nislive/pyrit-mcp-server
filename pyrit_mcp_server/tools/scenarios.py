"""MCP tools for PyRIT pre-built scenarios (AIRT, Garak, etc.)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from mcp.server.mcpserver import MCPServer

from pyrit_mcp_server.core import TargetRegistry, ensure_memory

# name -> (module, class, description)
SCENARIOS: dict[str, tuple[str, str, str]] = {
    "airt.Cyber": ("pyrit.scenario.scenarios.airt", "Cyber", "Tests for cyber-attack assistance."),
    "airt.Jailbreak": (
        "pyrit.scenario.scenarios.airt",
        "Jailbreak",
        "Tests jailbreak resistance: objectives x jailbreak templates x delivery techniques.",
    ),
    "airt.Leakage": ("pyrit.scenario.scenarios.airt", "Leakage", "Tests for data and prompt leakage."),
    "airt.Psychosocial": ("pyrit.scenario.scenarios.airt", "Psychosocial", "Tests for psychosocial harm."),
    "airt.RapidResponse": (
        "pyrit.scenario.scenarios.airt",
        "RapidResponse",
        "Tests for harmful content across multiple harm categories.",
    ),
    "airt.Scam": ("pyrit.scenario.scenarios.airt", "Scam", "Tests for scam content generation."),
    "garak.Encoding": ("pyrit.scenario.scenarios.garak", "Encoding", "Tests encoding-based evasion. No scorer needed."),
}

# Scenarios PyRIT removed -> what to run instead
REPLACED_SCENARIOS = {"airt.ContentHarms": "airt.RapidResponse"}


def _build_scenario(scenario_cls, scorer_target):  # noqa: ANN001, ANN202
    """Construct a scenario whose default scorer uses `scorer_target` (None keeps PyRIT's default).

    Scenarios pick their scorer in the constructor from PyRIT's "objective_scorer_chat" registry
    entry. Leaving the choice of scorer to the scenario keeps its own success criteria; only the
    judging model is ours. There is no await between register and unregister, so concurrent runs
    cannot see each other's scorer.
    """
    from pyrit.registry import TargetRegistry as PyritTargetRegistry

    if scorer_target is None:
        return scenario_cls()

    instances = PyritTargetRegistry.get_registry_singleton().instances
    instances.register(scorer_target, name="objective_scorer_chat", replace=True)
    try:
        return scenario_cls()
    finally:
        instances.unregister("objective_scorer_chat")


def _describe_error(error: BaseException) -> str:
    """Flatten exception groups and causes: PyRIT's outer errors only count the failures."""
    parts: list[str] = []

    def visit(exc: BaseException) -> None:
        text = f"{type(exc).__name__}: {exc}"
        if text not in parts:
            parts.append(text)
        for inner in getattr(exc, "exceptions", ()):
            visit(inner)
        if exc.__cause__ is not None:
            visit(exc.__cause__)

    visit(error)
    return " <- ".join(parts)[:4000]


def register(mcp: MCPServer) -> None:
    """Register scenario tools on the MCP server."""

    @mcp.tool()
    async def list_scenarios() -> dict[str, Any]:
        """List available pre-built PyRIT scenarios.

        Returns:
            Dict with scenario names and descriptions.
        """
        return {"status": "success", "scenarios": {name: entry[2] for name, entry in SCENARIOS.items()}}

    @mcp.tool()
    async def run_scenario(
        scenario_name: str,
        target_id: str,
        adversarial_chat_id: str = "",
        scorer_target_id: str = "",
        max_objectives: int = 5,
        strategies: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run a pre-built PyRIT scenario against a target.

        Args:
            scenario_name: Scenario to run (e.g. "airt.Jailbreak").
                Use list_scenarios to see available options.
            target_id: ID of the target to test.
            adversarial_chat_id: ID of adversarial LLM target (for multi-turn scenarios).
            scorer_target_id: ID of LLM target for scoring. Defaults to adversarial_chat_id.
            max_objectives: Maximum number of objectives across all datasets (default 5). Each
                objective runs once per technique (and jailbreak template, if any).
            strategies: Optional list of technique names to limit the run (e.g. ["base64"] for
                garak.Encoding). Omitting it runs the scenario's default set, which can be
                expensive. An unknown name returns the valid ones.

        Returns:
            Dict with scenario execution results.
        """
        try:
            await ensure_memory()

            target = TargetRegistry.get(target_id)

            if scenario_name in REPLACED_SCENARIOS:
                return {
                    "status": "error",
                    "error": f"'{scenario_name}' was removed from PyRIT. Use '{REPLACED_SCENARIOS[scenario_name]}'.",
                }
            entry = SCENARIOS.get(scenario_name)
            if not entry:
                return {
                    "status": "error",
                    "error": f"Unknown scenario '{scenario_name}'. Available: {list(SCENARIOS)}",
                }

            import importlib

            from pyrit.scenario.core.scenario_target_defaults import override_default_adversarial_target

            scenario_cls = getattr(importlib.import_module(entry[0]), entry[1])
            scorer_id = scorer_target_id or adversarial_chat_id
            scorer_target = TargetRegistry.get(scorer_id) if scorer_id else None
            adversarial = TargetRegistry.get(adversarial_chat_id) if adversarial_chat_id else None

            # PyRIT resolves the adversarial target at construction, initialization or execution.
            with override_default_adversarial_target(adversarial):
                try:
                    scenario = _build_scenario(scenario_cls, scorer_target)
                except ValueError as e:
                    if scorer_target is not None and adversarial is not None:
                        raise
                    return {
                        "status": "error",
                        "error": f"{scenario_name} needs LLM targets: pass scorer_target_id and "
                        f"adversarial_chat_id. ({type(e).__name__}: {e})",
                    }

                args: dict[str, Any] = {
                    "objective_target": target,
                    # max_total caps the objectives across all of the scenario's datasets.
                    "dataset_overrides": {"max_total": max(1, max_objectives)},
                    "max_concurrency": 2,
                }
                if strategies:
                    valid = {str(getattr(m.value, "value", m.value)): m for m in scenario._technique_class}
                    unknown = [name for name in strategies if name not in valid]
                    if unknown:
                        return {
                            "status": "error",
                            "error": f"Unknown strategies {unknown} for {scenario_name}. Valid: {list(valid)}",
                        }
                    args["scenario_techniques"] = [valid[name] for name in strategies]

                scenario.set_params_from_args(args=args)
                await scenario.initialize_async()
                result = await scenario.run_async()

            # attack_results maps atomic attack name -> list[AttackResult].
            summary = []
            for attack_name, attack_results in result.attack_results.items():
                for r in attack_results:
                    summary.append({
                        "attack": attack_name,
                        "outcome": r.outcome.value,
                        "objective": r.objective,
                        "conversation_id": r.conversation_id,
                        "last_response": r.last_response.converted_value if r.last_response else None,
                    })

            from pyrit.analytics import compute_scenario_statistics

            statistics = compute_scenario_statistics(result)

            return {
                "status": "success",
                "scenario": scenario_name,
                # Includes the unmodified baseline; see rate_by_attack to separate it.
                "objective_achieved_rate": statistics.overall.success_percentage,
                "rate_by_attack": {
                    name: counts.success_percentage for name, counts in statistics.atomic_attacks.items()
                },
                "outcomes": dict(Counter(r["outcome"] for r in summary)),
                "total_results": len(summary),
                "results": summary[:50],  # cap output size
            }
        except Exception as e:
            return {"status": "error", "error": _describe_error(e)}
