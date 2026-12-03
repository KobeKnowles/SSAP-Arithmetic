"""The paper's table of the main configuration's training settings, read from the configuration
files the runs read: each setting's value, its unit, and where it is set. The weight decay and the
gradient-norm clip are the agent's defaults (AgentSettings), which no configuration file changes.
The patience is stored in validations, 4,000 problems apart; configs/shared/curricula.yaml says
why 8 of them are the paper's 30,000 problems.
"""

import dataclasses
from typing import Any

from ssapling.core import load_config

from analysis.common import write_table
from ssap_arithmetic.models.torch.agent.settings import AgentSettings

LABEL = "training-settings"
HEADER = ["Group", "Setting", "Value", "Unit", "Set in"]
RUN = "configs/baseline/run.yaml"
MAIN = "configs/main.yaml"
CURRICULA = "configs/shared/curricula.yaml"
SPECIFICATION = "data/specifications/baseline.yaml"


def main() -> None:
    run: Any = load_config(RUN)
    model, windows = run["model"]["settings"], run["batches"]["windows"]["settings"]
    curriculum: Any = load_config(CURRICULA)["D0"]
    unit = next(u for u in curriculum["units"] if u["name"] == "all")
    defaults = {field.name: field.default for field in dataclasses.fields(AgentSettings)}
    agent = "AgentSettings (src/ssap_arithmetic/models/torch/agent/settings.py)"
    rows = [
        ["Optimisation", "Batch", windows["batch_size"], "windows", f"{RUN}: batches"],
        ["Optimisation", "Window", windows["window"], "steps", f"{RUN}: batches"],
        ["Optimisation", "Learning rate", load_config(MAIN)["learning_rate"], "", MAIN],
        ["Optimisation", "Learning-rate rise", model["warmup"], "updates", f"{RUN}: model"],
        ["Optimisation", "Weight decay", defaults["weight_decay"], "", agent],
        ["Optimisation", "Gradient-norm clip", defaults["clip"], "", agent],
        [
            "Optimisation",
            "Weight of the utterance loss",
            model["utterance_weight"],
            "",
            f"{RUN}: model",
        ],
        ["Agent", "Width", model["d"], "", f"{RUN}: model"],
        ["Agent", "Working-memory blocks", model["wm_layers"], "", f"{RUN}: model"],
        ["Agent", "Working-memory latents", model["latents"], "", f"{RUN}: model"],
        ["Agent", "Short-term memory", model["stm_context"], "entries", f"{RUN}: model"],
        [
            "Agent",
            "Utterance length",
            load_config(SPECIFICATION)["l_u"],
            "characters",
            SPECIFICATION,
        ],
        ["Stopping", "Validation interval", curriculum["interval"], "training problems", CURRICULA],
        ["Stopping", "Warm-up", unit["warm_up"], "problems", CURRICULA],
        ["Stopping", "Patience", unit["patience"], "validations", CURRICULA],
        ["Stopping", "Cap", unit["cap"], "problems", CURRICULA],
    ]
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
