"""The analysis outputs, rebuilt from the shipped records, and checked against the shipped
per-run records and curves. Run from the repository's root:

    python -m analysis.build_records [--model-costs]

1. Unpacks records/collected.tar.xz, the collected runs, into records/collected/.
2. Runs every analysis command, each as a reader would type it, printed before it runs: for each
   round, `ssap-arithmetic records` and, for the baseline and the redesign, `ssap-arithmetic
   analyse` with its analysis file (configs/<round>/analysis.yaml); the redesign's report; the
   control's report, its second holdout's report and the sensitivity of the verdicts to δ. Each
   writes in outputs/analysis/<round>/.
3. Compares each round's rebuilt per-run records and curves, value for value, with the shipped
   copies: records/<round>/per-run-records.json.xz and curves.json.xz, the same JSON compressed
   with lzma at preset 9.

With --model-costs, it first recomputes each round's model costs into
outputs/analysis/<round>/model-costs.json and compares them with records/<round>/model-costs.json,
which the analysis reads. That needs PyTorch (the torch extra) and takes about 11 minutes.

Exits with 1 if a command fails or a rebuilt file differs from its shipped copy.
"""

import argparse
import json
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from analysis.common import OUTPUTS, RECORDS, utf8_output

ROUNDS = ("baseline", "redesign", "control")
CLI = "import sys; from ssap_arithmetic.cli import main; sys.exit(main())"  # ssap-arithmetic
SHIPPED = ("per-run-records.json", "curves.json")


COMMANDS = [  # every analysis command, in order: the arguments after `python`
    ["-c", CLI, "records", "configs/baseline/analysis.yaml"],
    ["-c", CLI, "analyse", "configs/baseline/analysis.yaml"],
    ["-c", CLI, "records", "configs/redesign/analysis.yaml"],
    ["-c", CLI, "analyse", "configs/redesign/analysis.yaml"],
    ["-m", "ssap_arithmetic.study.redesign", "analyse", "configs/redesign/analysis.yaml"],
    ["-c", CLI, "records", "configs/control/analysis.yaml"],  # no figures: no `analyse`
    ["-m", "ssap_arithmetic.study.control", "analyse", "configs/control/analysis.yaml"],
    ["-m", "ssap_arithmetic.study.control", "second-holdout-report"],
    ["-m", "ssap_arithmetic.study.control.sensitivity"],
]
MODEL_COSTS = [  # each round's model costs, beside its analysis outputs
    ["-m", "ssap_arithmetic.study.model_costs", f"configs/{round_}/launch.yaml", "--out",
     f"{OUTPUTS.as_posix()}/{round_}/model-costs.json"]
    for round_ in ROUNDS
]  # fmt: skip


def run(arguments: list[str]) -> None:
    """Run `python arguments`, printing it as a reader would type it; exit on a failure."""
    shown = (
        ["ssap-arithmetic", *arguments[2:]]
        if arguments[:2] == ["-c", CLI]
        else ["python", *arguments]
    )
    print(f"$ {' '.join(shown)}", flush=True)
    started = time.monotonic()
    utf8 = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # so δ prints on any platform
    done = subprocess.run([sys.executable, *arguments], check=False, env=utf8)
    if done.returncode != 0:
        sys.exit(f"failed ({done.returncode}): {' '.join(shown)}")
    print(f"  ({time.monotonic() - started:.0f} s)", flush=True)


def unpack() -> None:
    """records/collected.tar.xz into records/collected/, in place of any earlier copy."""
    shutil.rmtree(RECORDS / "collected", ignore_errors=True)
    with tarfile.open(RECORDS / "collected.tar.xz") as packed:
        packed.extractall(RECORDS, filter="data")
    print(f"unpacked {RECORDS / 'collected.tar.xz'}", flush=True)


def first_difference(a: Any, b: Any, path: str = "") -> str | None:
    """Where two JSON values first differ, as a path with both values; None if they are equal."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in list(a) + [k for k in b if k not in a]:
            if key not in a or key not in b:
                return f"{path}/{key}: only in one"
            found = first_difference(a[key], b[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} items against {len(b)}"
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    return None if a == b and type(a) is type(b) else f"{path}: {a!r} against {b!r}"


def compare(rebuilt: Path, shipped: Path) -> bool:
    """Whether a rebuilt JSON file equals its shipped copy (lzma-compressed if it ends .xz),
    printing the outcome."""
    data = shipped.read_bytes()
    theirs = json.loads(lzma.decompress(data) if shipped.suffix == ".xz" else data)
    found = first_difference(json.loads(rebuilt.read_text(encoding="utf-8")), theirs)
    if found is None:
        print(f"same as shipped: {rebuilt.as_posix()}")
        return True
    print(f"DIFFERS from {shipped.as_posix()}: {rebuilt.as_posix()}{found}")
    return False


def main(argv: list[str] | None = None) -> int:
    utf8_output()
    parser = argparse.ArgumentParser(
        prog="python -m analysis.build_records", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--model-costs",
        action="store_true",
        help="recompute the model costs too (needs PyTorch; about 11 minutes)",
    )
    arguments = parser.parse_args(argv)
    unpack()
    same = True
    if arguments.model_costs:
        for command in MODEL_COSTS:
            run(command)
        for round_ in ROUNDS:
            same &= compare(
                OUTPUTS / round_ / "model-costs.json", RECORDS / round_ / "model-costs.json"
            )
    for command in COMMANDS:
        run(command)
    for round_ in ROUNDS:
        for name in SHIPPED:
            same &= compare(OUTPUTS / round_ / name, RECORDS / round_ / f"{name}.xz")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
