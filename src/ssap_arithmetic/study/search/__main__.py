"""The search's steps, from the command line, on this machine, from the repository's root:

    python -m ssap_arithmetic.study.search plan     # what is due now
    python -m ssap_arithmetic.study.search train    # train what is due, one run after another
    python -m ssap_arithmetic.study.search select   # record every selection that is complete
    python -m ssap_arithmetic.study.search table    # the paper's table, from the records

`plan` and `table` write nothing. `plan` prints, per configuration, where it stands, then the
runs due, by launch file; `train` trains them, each recorded as it ends, as `ssap-arithmetic
train` does (`--device` and `--workers` as there); `select` writes `records/<configuration>.json`,
once each. Every command takes `--search FILE` (search.yaml by default).
"""

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ssap_arithmetic.evidence.design import load_design, run_key
from ssap_arithmetic.evidence.launchfile import prepare_launch, train

from .search import SETTINGS, load_search, plan, select, table


def _levels(key: tuple[str, str, str]) -> str:
    return f"width {key[0]}, blocks {key[1]}, rate {key[2]}"


def _standing(state: Mapping[str, Any]) -> str:
    """One line on where a configuration stands."""
    if "waiting" in state:
        return f"waits for {state['waiting']}'s selection"
    running = len(state.get("running", []))
    if state["due"]:
        also = f", {running} running" if running else ""
        return f"{len(state['due'])} runs to train{also}"
    if running:
        return f"{running} runs running"
    if "selected" in state:
        return f"complete: {_levels(state['selected'])}"
    if "unscored" in state:  # a staged configuration with no setting scored (search.py)
        reached = "; ".join(
            f"{rate}: " + ", ".join(f"{operation} {stage}" for operation, stage in stages.items())
            for rate, stages in state["unscored"].items()
        )
        return (
            "no rate reached the furthest stage on both operations: a decision is needed "
            f"({reached})"
        )
    if state.get("uncollected"):
        return f"{len(state['uncollected'])} runs done but not recorded (`train` records them)"
    return "running"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssap_arithmetic.study.search", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("command", choices=("plan", "train", "select", "table"))
    parser.add_argument("--search", type=Path, default=SETTINGS)
    parser.add_argument(
        "--device",
        help="train: cpu, cuda or cuda:N; by default PyTorch's CUDA device when there is one, "
        "otherwise the CPU",
    )
    parser.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help="train: processes that make the teacher's demonstrations (the run settings' 8 by "
        "default)",
    )
    arguments = parser.parse_args(argv)
    search = load_search(arguments.search)
    if arguments.command == "table":
        print(json.dumps(table(search), indent=1))
        return 0
    if arguments.command == "select":
        written = select(search)
        for record in written:
            print(f"recorded {record}")
        if not written:
            print("no selection is complete and unrecorded; `plan` says what is due")
        return 0
    made = plan(search)
    if arguments.command == "train":
        return _train(made["due"], arguments.device, arguments.workers)
    for state in made["progress"]:
        print(f"{state['name']}: {_standing(state)}")
    for launch, keys in made["due"].items():
        print(f"\n{len(keys)} due through {launch}:")
        for key in keys:
            print(f"  {made['named'][key]}")
    if made["due"]:
        print("\ntrain them with `python -m ssap_arithmetic.study.search train`")
    if made["ready"]:
        print(f"\nready to record: {', '.join(made['ready'])} (`select`)")
    return 0


def _train(due: Mapping[str, list[str]], device: str | None, workers: int | None) -> int:
    """Train the runs due, by launch file, each recorded as it ends (`launchfile.train`)."""
    if importlib.util.find_spec("torch") is not None:  # a run's documents need its codec
        from ssap_arithmetic.models.torch import register_components

        register_components()
    if not due:
        print("nothing is due; `plan` says why")
    for launch, keys in due.items():
        prepared = prepare_launch(launch, keys, device=device, workers=workers)
        design = load_design(prepared.contents.design)
        picked = [e for e in design.all_runs() if run_key(e.configuration, e.run) in keys]
        train(prepared, picked, lambda said: print(said, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
