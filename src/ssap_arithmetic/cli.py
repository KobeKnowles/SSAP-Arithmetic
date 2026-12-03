"""The ``ssap-arithmetic`` command, on this machine, from the repository's root: ``train`` (train,
test and record a round's runs, from its launch file), ``status`` (how far a round has got),
``records`` (each run's record, the analysis's input), ``analyse`` (the tables and figures),
``test-holdout`` and ``test-stored-checkpoints`` (the tests made after training)."""

import argparse
import importlib.util
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ssapling.core import ConfigError, load_named

from .evidence.collect import collect
from .evidence.design import load_design
from .evidence.launchfile import load_launch_file, prepare_launch, selected, train
from .evidence.results import analyse_results, build_results, load_analysis
from .evidence.status import STATES, status

TRAINED_LONGER = "python -m ssap_arithmetic.study.control train-longer OPERATION RUN"
"""Main trained longer's own command: it continues a baseline run."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ssap-arithmetic",
        description="Train, test and analyse the paper's runs on this machine, from the "
        "repository's root.",
    )
    commands = parser.add_subparsers(dest="command", metavar="command")
    training = commands.add_parser(
        "train",
        help="train, test and record a round's runs that aren't done, from its launch file",
        description=(
            "Train each run of the launch file's round that isn't done, one after another; or "
            "only the runs the options pick. Each run is trained, tested on the in-range and "
            "longer-length test sets, and recorded: its ledger entry is written before it "
            "starts, its whole output goes to the launch file's outputs, and when it ends, what "
            "the analysis reads of it goes to the launch file's collected folder. A run that "
            "was stopped resumes from its last checkpoint when trained again. Main trained "
            f"longer, which continues a baseline run, has its own command: {TRAINED_LONGER}. "
            "Exits 2 on a launch file or an option it can't use, 1 when a run fails, and 130 "
            "when stopped with Ctrl+C."
        ),
        epilog=(
            "example: ssap-arithmetic train configs/baseline/launch.yaml --configuration "
            "5x5-view --operation multiplication --run 3"
        ),
    )
    training.add_argument(
        "file", type=Path, help="the round's launch file, such as configs/baseline/launch.yaml"
    )
    training.add_argument(
        "--configuration",
        metavar="NAME",
        help="only this configuration: its file in configs/ without .yaml, such as main or "
        "5x5-view",
    )
    training.add_argument(
        "--operation", help="only this operation: addition, subtraction, multiplication or division"
    )
    training.add_argument(
        "--run",
        type=int,
        metavar="K",
        help="only run K (in the paper's designs, its seed is 100 + K)",
    )
    training.add_argument(
        "--device",
        help="cpu, cuda or cuda:N; by default PyTorch's CUDA device when there is one, "
        "otherwise the CPU",
    )
    training.add_argument(
        "--workers",
        type=_workers,
        metavar="N",
        help="processes that make the teacher's demonstrations (the run settings' 8 by "
        "default); the demonstrations are the same with any number",
    )
    reporting = commands.add_parser(
        "status",
        help="say how far a round's runs have got, from its launch file",
        description=(
            "Print, for the launch file's design and ledger, the runs done, invalidated, "
            "running, failed and not started, wave by wave; then the running ones, the failed "
            "ones and any done twice. Reads only the design and the ledger, and writes nothing."
        ),
    )
    reporting.add_argument("file", type=Path, help="the round's launch file")
    recording = commands.add_parser(
        "records",
        help="build the per-run records and the validation curves, from an analysis file",
        description=(
            "Build the per-run records (per-run-records.json), the validation curves "
            "(curves.json), the "
            "per-problem results (problems.json) and the stored checkpoints' results "
            "(stored.json) in the analysis file's results folder, from its ledgers and the "
            "runs' records. Exits 2 on a file it can't read, or records it can't build from."
        ),
        epilog="example: ssap-arithmetic records configs/baseline/analysis.yaml",
    )
    recording.add_argument("file", type=Path, help="the analysis file")
    analysing = commands.add_parser(
        "analyse",
        help="make the tables and draw the figures, from the built records",
        description=(
            "Make the analysis tables (tables.json and report/) and draw each figure of the "
            "analysis file's figures file (figures/<name>.json, its numbers, with .pdf and "
            ".png), from what the records command built. Every figure is checked first: one "
            "the records can't give, or matplotlib missing, exits 2 and writes nothing."
        ),
        epilog="example: ssap-arithmetic analyse configs/baseline/analysis.yaml",
    )
    analysing.add_argument("file", type=Path, help="the analysis file")
    holdout = commands.add_parser(
        "test-holdout",
        help="test each trained agent here on its holdout set, then record the results",
        description=(
            "Test each trained agent of the launch file's round whose output is here on its "
            "operation's first holdout set, saving results/holdout-1 in its output; an agent "
            "tested already is skipped. Then record the results, as train does."
        ),
        epilog="example: ssap-arithmetic test-holdout configs/baseline/launch.yaml",
    )
    holdout.add_argument("file", type=Path, help="the round's launch file")
    stored = commands.add_parser(
        "test-stored-checkpoints",
        help="test the checkpoints each run here stored at its validations, then record them",
        description=(
            "Test each checkpoint stored at a validation by each trained run of the launch "
            "file's round whose output is here (the main configuration's runs store them), on "
            "the tests and problems the run settings' `parameters` name, saving "
            "results/stored-<stage>-<test> and the checkpoint's summary, stored/<stage>, in its "
            "output; one tested already is skipped, so it can be run again after a stop. Then "
            "record the summaries, as train does. Exits 2 if the run settings have no "
            "`parameters`."
        ),
        epilog="example: ssap-arithmetic test-stored-checkpoints configs/baseline/launch.yaml",
    )
    stored.add_argument("file", type=Path, help="the round's launch file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "train":
        return _train(arguments, parser)
    if arguments.command == "status":
        return _status(arguments, parser)
    if arguments.command == "records":
        return _records(arguments, parser)
    if arguments.command == "analyse":
        return _analyse(arguments, parser)
    if arguments.command == "test-holdout":
        return _test(arguments, parser, "ssap_arithmetic.study.holdout:test_holdout")
    if arguments.command == "test-stored-checkpoints":
        where = "ssap_arithmetic.study.stored_checkpoints:test_stored_checkpoints"
        return _test(arguments, parser, where)
    parser.print_help()
    return 0


def _workers(given: str) -> int:
    """`--workers N`: a whole number, 0 or more (0: in the training process itself)."""
    if not given.isdigit():
        raise argparse.ArgumentTypeError(f"{given!r} isn't a whole number, 0 or more")
    return int(given)


def _codec() -> None:
    """Register PyTorch's components, where it is installed: a run's documents need its codec."""
    if importlib.util.find_spec("torch") is not None:
        from .models.torch import register_components

        register_components()


def _train(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    command = f"{parser.prog} train"
    _codec()
    try:
        if arguments.device is not None:  # refused here, not as a failed run
            from .models.torch.device import resolve_device

            resolve_device(arguments.device)
        prepared = prepare_launch(
            arguments.file, device=arguments.device, workers=arguments.workers
        )
        design = load_design(prepared.contents.design)
        picked = selected(design, arguments.configuration, arguments.operation, arguments.run)
    except (ConfigError, ValueError, OSError, ImportError) as error:
        parser.exit(2, f"{command}: {error}\n")
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("ssapling.train").setLevel(logging.INFO)  # each stage as the run decides it
    print(f"{len(picked)} {'run' if len(picked) == 1 else 'runs'} of {prepared.contents.design}"
          " picked; each is trained unless it is done", flush=True)  # fmt: skip
    try:
        train(prepared, picked, lambda said: print(said, flush=True))
    except KeyboardInterrupt:
        print(f"{command}: stopped; the same command resumes from the last checkpoint",
              file=sys.stderr)  # fmt: skip
        return 130
    except Exception as error:  # a run's own error, its entry already ended failed
        print(f"{command}: a run failed, so training stopped: {error}", file=sys.stderr)
        return 1
    return 0


def _status(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        contents = load_launch_file(arguments.file)
        found = status(Path(contents.design), [Path(contents.ledger)])
    except (ConfigError, ValueError, OSError) as error:
        parser.exit(2, f"{parser.prog} status: {error}\n")
    print(f"{found['design']}: {found['runs']} runs")
    print((f"{'wave':<6}{'runs':<8}" + "".join(f"{state:<13}" for state in STATES)).rstrip())
    for wave in found["waves"]:
        first, last = wave["runs"]
        counts = "".join(f"{wave[state]:<13}" for state in STATES)
        print(f"{wave['wave']:<6}{f'{first}-{last}':<8}{counts}".rstrip())
    for item in found["running"]:
        print(f"running: {_run(item)}, entry {item['entry']}, since {item['started']}")
    for item in found["failed"]:
        print(f"failed: {_run(item)}, entry {item['entry']}: {item['outcome']}")
    for item in found["twice"]:
        print(f"done twice: {_run(item)}, entries {', '.join(item['entries'])}")
    return 0


def _run(item: dict[str, Any]) -> str:
    return f"{' '.join(item['configuration'].values())} run {item['run']}"


def _records(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _codec()  # a whole run's documents may need it
    try:
        written = build_results(load_analysis(arguments.file))
    except (ConfigError, ValueError, OSError) as error:
        parser.exit(2, f"{parser.prog} records: {error}\n")
    print("wrote " + " and ".join(str(path) for path in written.values()))
    return 0


def _analyse(arguments: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    command = f"{parser.prog} analyse"
    try:
        analysis = load_analysis(arguments.file)
    except (ConfigError, ValueError, OSError) as error:
        parser.exit(2, f"{command}: {error}\n")
    try:  # every plot checked first, then matplotlib, before anything is written
        written = analyse_results(analysis)
    except (ConfigError, ValueError, OSError, ImportError) as error:
        parser.exit(2, f"{command}: {error}\n")
    for path in written:
        print(f"wrote {path}")
    return 0


def _test(arguments: argparse.Namespace, parser: argparse.ArgumentParser, where: str) -> int:
    """A test made after training, `where` (MODULE:NAME, given the launch file, the ids tested),
    then `collect`."""
    command = f"{parser.prog} {arguments.command}"
    _codec()
    test = load_named(where, "the test")
    try:
        tested = test(arguments.file)
        found = collect(arguments.file)
    except (ConfigError, ValueError, OSError) as error:
        parser.exit(2, f"{command}: {error}\n")
    for identity in tested:
        print(f"tested {identity}")
    collected = load_launch_file(arguments.file).collected
    print(f"tested {len(tested)}; recorded {len(found['collected'])} in {collected}")
    return 0
