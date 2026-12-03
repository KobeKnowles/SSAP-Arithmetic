"""The control's commands, on this machine, from the repository's root.

    python -m ssap_arithmetic.study.control train-longer OPERATION RUN [--device D] [--workers N]
    python -m ssap_arithmetic.study.control test-reused-agents LAUNCH_FILE
    python -m ssap_arithmetic.study.control test-second-holdout LAUNCH_FILE
    python -m ssap_arithmetic.study.control second-holdout-report
    python -m ssap_arithmetic.study.control analyse configs/control/analysis.yaml

- **train-longer:** main trained longer for one row of configs/main-trained-longer.yaml
  (OPERATION and RUN pick it): the baseline's main configuration run on that operation with that
  run number, whose output is here (train it first with
  `ssap-arithmetic train configs/baseline/launch.yaml --configuration main ...`), continued to
  the row's target in outputs/main-trained-longer/<its entry id>; then tested on the control's
  draw of the longer-length set and recorded in records/control/trained-longer/<its entry id>.
  Started again, it resumes. Prints the continuation document, or the line that says the seed is
  skipped, then whether it was tested.
- **test-reused-agents:** the main configuration's and the 5x5 view's addition and subtraction
  agents of the launch file's ledger (the baseline's or the redesign's), whose outputs are here,
  tested on the control's draw of the longer-length set; then their records collected. Prints
  the ids it tested, one a line.
- **test-second-holdout:** the launch file's round's agents (the baseline's main configuration,
  the redesign's 5x5 view, the control's two) on addition and subtraction, here, tested on the
  second holdout (`second_holdout.py`); then their records collected. Prints the ids it tested,
  one a line.
- **second-holdout-report:** the second holdout's report, its paired comparison and level test,
  from the control's analysis results (after `records`), in their `report/second-holdout.json`
  and `second-holdout.md`; prints the files written, one a line.
- **analyse:** the control's report from what `ssap-arithmetic records` wrote with the control's
  analysis file; prints the files written, one a line.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from ssapling.core import load_config

from ssap_arithmetic.evidence.collect import collect
from ssap_arithmetic.evidence.launchfile import load_launch_file
from ssap_arithmetic.evidence.ledger import entries
from ssap_arithmetic.models.checkpoints import is_run

from .report import CONTINUATIONS, analyse
from .retest import assess, assess_continuation
from .second_holdout import second_holdout_analyse, test_second_holdout
from .train_longer import Skipped, continue_run

CONFIGS = Path("configs")
TRAINED_LONGER = CONFIGS / "main-trained-longer.yaml"  # its rows, rate and factor identifiers
LAUNCH = CONFIGS / "baseline" / "launch.yaml"  # the runs it continues: their settings and tables
OUTPUTS = Path("outputs") / "main-trained-longer"  # each continuation's whole output
_DONE = ("completed", "phase_budget")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssap_arithmetic.study.control", description=__doc__.splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    longer = commands.add_parser(
        "train-longer", help="main trained longer for one row: train, test and record it"
    )
    longer.add_argument("operation", choices=("addition", "subtraction"))
    longer.add_argument("run", type=int)
    longer.add_argument(
        "--device",
        help="cpu, cuda or cuda:N; by default PyTorch's CUDA device when there is one, "
        "otherwise the CPU",
    )
    longer.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help="processes that make the teacher's demonstrations (the run settings' 8 by default)",
    )
    reused = commands.add_parser(
        "test-reused-agents", help="the reused agents on the control's draw"
    )
    reused.add_argument("launch_file")
    second = commands.add_parser("test-second-holdout", help="the agents on the second holdout")
    second.add_argument("launch_file")
    commands.add_parser("second-holdout-report", help="the second holdout's report")
    analysing = commands.add_parser("analyse", help="the control's report")
    analysing.add_argument("analysis_file")
    arguments = parser.parse_args(argv)
    if arguments.command == "analyse":
        for written in analyse(arguments.analysis_file).values():
            print(written)
        return 0
    if arguments.command == "test-reused-agents":
        _codec()
        for tested in assess(arguments.launch_file):
            print(tested)
        collect(arguments.launch_file)
        return 0
    if arguments.command == "test-second-holdout":
        _codec()
        for tested in test_second_holdout(arguments.launch_file):
            print(tested)
        collect(arguments.launch_file)
        return 0
    if arguments.command == "second-holdout-report":
        for written in second_holdout_analyse():
            print(written)
        return 0
    _codec()
    return _train_longer(arguments, parser)


def _codec() -> None:
    """Register PyTorch's components, where it is installed: a run's documents need its codec."""
    if importlib.util.find_spec("torch") is not None:
        from ssap_arithmetic.models.torch import register_components

        register_components()


def _train_longer(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Main trained longer for one row (module docstring)."""
    held = load_config(TRAINED_LONGER)
    rows = held["runs"][arguments.operation]
    if arguments.run not in rows:
        parser.error(f"{TRAINED_LONGER} has no {arguments.operation} run {arguments.run}")
    launch = load_launch_file(LAUNCH)
    configuration = {"operation": arguments.operation, **held["factors"]}
    sources = [
        entry
        for entry in entries(Path(launch.ledger))
        if entry["configuration"] == configuration
        and entry["run"] == arguments.run
        and entry["status"] in _DONE
        and entry["invalidation"] is None
    ]
    source = Path(launch.outputs) / sources[-1]["id"] if sources else None
    if source is None or not is_run(source):
        where = (
            "isn't done in its ledger"
            if source is None
            else f"has no output in {source} (its entry is the paper's record: train it into a "
            "ledger without that record)"
        )
        parser.error(
            f"main trained longer continues the baseline's main configuration run on "
            f"{arguments.operation}, run {arguments.run}, which {where}; train it first with "
            f"`ssap-arithmetic train {LAUNCH} --configuration main --operation "
            f"{arguments.operation} --run {arguments.run}`"
        )
    entry = sources[-1]
    given = launch.settings
    settings = load_config(Path(given)) if isinstance(given, str) else given
    output = OUTPUTS / entry["id"]
    try:
        document = continue_run(
            entry,
            source,
            output,
            target=rows[arguments.run]["target"],
            settings=settings,
            learning_rate=held["learning_rate"],
            device=arguments.device,
            workers=arguments.workers,
        )
    except Skipped as skipped:
        print(skipped)
        return 0
    print(json.dumps(document, indent=1))
    assert launch.problems is not None  # the baseline's launch file declares its tables
    tested = assess_continuation(
        entry, output, CONTINUATIONS, settings=settings, problems=launch.problems
    )
    print(f"{entry['id']}: {'tested' if tested else 'tested already'}; recorded in "
          f"{CONTINUATIONS / entry['id']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
