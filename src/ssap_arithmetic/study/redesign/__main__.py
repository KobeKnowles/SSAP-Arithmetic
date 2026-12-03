"""The redesign's commands, run from the repository's root.

    python -m ssap_arithmetic.study.redesign test-main-agents configs/baseline/launch.yaml
    python -m ssap_arithmetic.study.redesign analyse configs/redesign/analysis.yaml
    python -m ssap_arithmetic.study.redesign moves
    python -m ssap_arithmetic.study.redesign traces configs/redesign/launch.yaml
    python -m ssap_arithmetic.study.redesign traces-l8 configs/baseline/launch.yaml
    python -m ssap_arithmetic.study.redesign traces-l8-report

- **test-main-agents:** the main configuration's addition and subtraction agents of the launch
  file's ledger, whose outputs are here, tested on the redesign's longer-length test set; then
  their records collected. Prints the ids it tested, one a line.
- **analyse:** the redesign's report, from what `ssap-arithmetic records` wrote with the
  redesign's analysis file; refused, writing nothing, until every main partner has its result
  on the redesign's test problems.
- **moves:** the teacher's body moves in addition and subtraction, by view (5x5, 9x9, 13x13)
  and L (1 to 12), over the shortest problems, every problem of the baseline's part, and fresh
  problems at L = 9 to 12 that no part's reserved.txt holds: the opening walk, the later moves,
  the arm's x-offsets and the symbol's offset after the walk. It is a direct count of the moves
  the paper's table of body movement gives.
- **traces:** the 13x13 agents' actions, run again on their longer-length test set
  (`traces_13x13.py`); then their records collected. Prints the ids traced.
- **traces-l8:** the baseline's main agents and the redesign's 5x5 agents on addition and
  subtraction, whose outputs are here, run again on the redesign's longer-length test problems at
  L = 8, each trajectory kept and the rerun checked against the tested attempt; prints a line for
  each entry: `<id>: rerun, d of n problems differ (p %)`, with `, above 5 %` when more than 5 %
  differ, or `<id>: skipped, <reason>`.
- **traces-l8-report:** after `traces-l8`, the trace check's tables (`traces_l8.finish`) in the
  control's report folder, from the baseline's and the redesign's launch files' outputs; refused,
  writing nothing, on a failed teacher control or an agent differing on more than 5 % of its
  problems.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from ssap_arithmetic.evidence.collect import collect

from .main_agents import assess_main
from .report import analyse
from .teacher_moves import count, table
from .traces_13x13 import traces
from .traces_l8 import LIMIT, finish, gather, traces_l8

COLLECTIONS = Path("data")
# traces-l8-report's inputs and output
REPORT_LAUNCH_FILES = ["configs/baseline/launch.yaml", "configs/redesign/launch.yaml"]
REPORT_SPECIFICATION = COLLECTIONS / "specifications" / "redesign.yaml"
REPORT_FOLDER = Path("outputs/analysis/control/report")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssap_arithmetic.study.redesign", description=__doc__.splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    testing = commands.add_parser(
        "test-main-agents", help="the main agents on the redesign's test problems"
    )
    testing.add_argument("launch_file")
    analysing = commands.add_parser("analyse", help="the redesign's report")
    analysing.add_argument("analysis_file")
    commands.add_parser("moves", help="the teacher's body moves, by view and L")
    tracing = commands.add_parser("traces", help="the 13x13 agents' actions, run again")
    tracing.add_argument("launch_file")
    rerunning = commands.add_parser(
        "traces-l8", help="the agents' trajectories at L = 8, run again"
    )
    rerunning.add_argument("launch_file")
    commands.add_parser("traces-l8-report", help="the trace check's tables")
    arguments = parser.parse_args(argv)
    if arguments.command == "test-main-agents":
        _codec()
        for tested in assess_main(arguments.launch_file):
            print(tested)
        collect(arguments.launch_file)
        return 0
    if arguments.command == "traces":
        _codec()
        for traced in traces(arguments.launch_file):
            print(traced)
        collect(arguments.launch_file)
        return 0
    if arguments.command == "traces-l8":
        made = traces_l8(arguments.launch_file)
        for entry, (differing, problems) in made["differ"].items():
            share = differing / problems
            above = f", above {100 * LIMIT:.0f} %" if share > LIMIT else ""
            print(f"{entry}: rerun, {differing} of {problems} problems differ "
                  f"({100 * share:.1f} %){above}")  # fmt: skip
        for entry, reason in made["skipped"].items():
            print(f"{entry}: skipped, {reason}")
        return 0
    if arguments.command == "traces-l8-report":
        agents, failed = gather(REPORT_LAUNCH_FILES, REPORT_SPECIFICATION)
        finish(agents, failed, REPORT_FOLDER)
        print(f"traces-l8-report: {len(agents)} agents, written to {REPORT_FOLDER}")
        return 0
    if arguments.command == "moves":
        print(table(count(COLLECTIONS, COLLECTIONS / "specifications" / "baseline.yaml")))
        return 0
    written = analyse(arguments.analysis_file)
    configurations = written["report"]["configurations"]
    print(f"analyse: the redesign's report, {len(configurations)} configurations")
    return 0


def _codec() -> None:
    """Register PyTorch's components, where it is installed: a run's documents need its codec."""
    if importlib.util.find_spec("torch") is not None:
        from ssap_arithmetic.models.torch import register_components

        register_components()


if __name__ == "__main__":
    sys.exit(main())
