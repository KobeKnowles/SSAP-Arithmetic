"""One tiny piece of training: the agent, at a small width on the CPU, learns from two of the
teacher's demonstrations through the parts a run uses: the training view of each record, the
`steps` collator and the agent's `learn_from_batch`, the agent and the collator made from
SSAPling's registries as a run makes them. Each demonstration is learned from whole, as in the
whole-episode variation; the main configuration would first cut it into windows.
"""

import math

import pytest

from ssap_arithmetic.bundles.arithmetic.addition import Addition
from ssap_arithmetic.models.training_view import training_items
from ssap_arithmetic.teachers import demonstrate

CONDITION = {"fov": [4, 4], "utterances": "U1", "max_utterance_length": 14, "noop": True}
TEACHER = {
    "levels": ["plan", "semantic", "subgoal", "step"],
    "hand_back": "after_next_step",
    "off_problem": "move_back",
}
SMALL = {"d": 32, "heads": 4, "latents": 4, "channels": 8, "warmup": 0, "seed": 0}


@pytest.mark.torch
def test_a_few_updates_give_finite_losses_and_change_the_agents_parameters() -> None:
    """Three updates on the teacher's 47 + 35 and 99 + 99 each report a finite loss, behaviour
    cloning's and the utterances', and move the agent's parameters."""
    torch = pytest.importorskip("torch")
    from ssapling.data import collators
    from ssapling.models import registry

    from ssap_arithmetic.models.torch import register_components
    from ssap_arithmetic.models.torch.agent.model import AgentModel

    register_components()
    workspace = {**CONDITION, "step_limit": {"steps": 200}}
    records = [
        demonstrate(Addition(), workspace, TEACHER, {"a": a, "b": b}, record_id=f"add-{a}-{b}")
        for a, b in [(47, 35), (99, 99)]
    ]
    episodes = [training_items(record) for record in records]
    agent = registry.create("agent", {**CONDITION, **SMALL, "device": "cpu"})
    assert isinstance(agent, AgentModel)
    collate = collators.create("steps", {"fov": [4, 4], "max_utterance_length": 14})
    batch = collate(episodes)
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    losses = [agent.learn("learn_from_batch", batch=batch) for _ in range(3)]
    assert all(set(loss) == {"total", "bc", "tc"} for loss in losses)
    assert all(math.isfinite(value) for loss in losses for value in loss.values())
    moved = [name for name, p in agent.named_parameters() if not torch.equal(before[name], p)]
    assert moved
