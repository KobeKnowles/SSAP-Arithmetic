"""The paper's sets, from the command line: a round's part, or a holdout.

    uv run python -m ssap_arithmetic.study.sets build
    uv run python -m ssap_arithmetic.study.sets verify --workers 15 [--keep DIR]
    uv run python -m ssap_arithmetic.study.sets build-holdout --workers 15
    uv run python -m ssap_arithmetic.study.sets pass-again --workers 15

- **build:** a round's sets, from the specification (data/specifications/baseline.yaml unless
  given), into the collections directory, checked structurally (verification without the
  teacher pass).
- **verify:** a round's sets verified, and the teacher pass over them (the teacher's steps for
  every problem and condition, the shortest problems' included); with --keep, their
  trajectories stored.
- **build-holdout:** step 1 (the holdout built against the rounds' parts and verified), then
  step 2 (its teacher pass, checked against L_u). Refused once the holdout exists.
- **pass-again:** step 2 again, after a teacher change; it replaces the holdout's teacher results
  and never touches the problems.

`--part` names the part: for `build` and `verify` a round's part, `baseline` unless given; for
`build-holdout` and `pass-again` a holdout, `holdout-1` unless given (the second holdout is
`holdout-2`). Each refuses the other kind. The redesign's sets are their own part, built
against the earlier draws their specification names:

    uv run python -m ssap_arithmetic.study.sets build --part redesign \
        --specification data/specifications/redesign.yaml
    uv run python -m ssap_arithmetic.study.sets verify --part redesign --workers 6 \
        --specification data/specifications/redesign.yaml

Each command says how long it took, and stops with the findings if there are any.
"""

import argparse
import sys
import time
from pathlib import Path

from ssap_arithmetic.data.build import build
from ssap_arithmetic.data.holdout import build_holdout, holdout_pass
from ssap_arithmetic.data.membership import is_holdout
from ssap_arithmetic.data.verify import Finding, teacher_pass, verify

from .expand import expand, load_specification

DATA = Path("data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ssap_arithmetic.study.sets", description=__doc__.splitlines()[0]
    )
    parser.add_argument("command", choices=("build", "verify", "build-holdout", "pass-again"))
    parser.add_argument(
        "--specification", type=Path, default=DATA / "specifications" / "baseline.yaml"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DATA,
        help="the collections directory, holding baseline/ and holdout-1/",
    )
    parser.add_argument(
        "--part",
        default=None,
        help="the part: build and verify a round's part (default baseline), build-holdout and "
        "pass-again a holdout (default holdout-1)",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--keep",
        type=Path,
        default=None,
        help="verify only: a new directory to store the trajectories in",
    )
    arguments = parser.parse_args(argv)
    holdout = arguments.command in ("build-holdout", "pass-again")
    part = arguments.part or ("holdout-1" if holdout else "baseline")
    if is_holdout(part) != holdout:
        parser.error(
            f"--part {part}: build and verify take a round's part, build-holdout and "
            "pass-again a holdout"
        )
    plan = expand(load_specification(arguments.specification))
    start = time.perf_counter()
    findings: list[Finding] = []
    if arguments.command == "build":
        build(plan, arguments.root, part=part)
        findings = verify(plan, arguments.root, part=part)
    elif arguments.command == "verify":
        findings = verify(plan, arguments.root, part=part) or teacher_pass(
            plan, arguments.root, part=part, workers=arguments.workers, keep=arguments.keep
        )
    elif arguments.command == "build-holdout":
        findings = build_holdout(plan, arguments.root, part=part) or holdout_pass(
            plan, arguments.root, part=part, workers=arguments.workers
        )
    else:
        findings = holdout_pass(plan, arguments.root, part=part, workers=arguments.workers)
    seconds = time.perf_counter() - start
    for finding in findings:
        print(finding, file=sys.stderr)
    verdict = f"{len(findings)} findings" if findings else "done"
    print(f"{arguments.command}: {verdict} in {seconds:.0f} s")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
