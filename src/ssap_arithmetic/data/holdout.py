"""The holdouts, in two steps.

1. **Build** (`build_holdout`): build a holdout's collections against the baseline's stores and
   verify them. Like any build, it refuses a directory that exists already, so a holdout's
   problems never change once built; verification checks every stored part's files against its
   manifest (`verify.stale`).
2. **Teacher pass** (`holdout_pass`): T_teach for every holdout item under every condition, and
   the edge-case checks. L_u, the longest sentence across every collection, the holdouts'
   included, must be the declared L_u. It can run again whenever a teacher changes; each run
   replaces the teacher results and never touches the problems.

Both steps take the part: `holdout-1`, the first holdout, unless given, or another holdout
(`membership.is_holdout`), such as the second, `holdout-2`; each refuses a part that isn't a
holdout. A new holdout (any but `holdout-1`) is also checked for **separation** (`separation`)
after it is verified: every source of it, by digest, against every sibling part's `reserved.txt`
(whatever parts the root holds, the first holdout's included, read only through that file) and
the unreserved collections (the shortest problems). Digests are of sorted keys, so both operand
orders are caught. A shared source refuses the part, which is removed; the finding names the
count and the other part, never a problem. The first holdout is built and verified without a
separation check.
"""

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

from .build import RESERVED, build, loaded_tasks
from .membership import digest, is_holdout
from .plan import Plan, SamplingTask, unreserved_problems
from .verify import PASS, Finding, teacher_pass, verify

__all__ = ["build_holdout", "holdout_pass", "separation"]


def build_holdout(
    plan: Plan,
    root: Path,
    *,
    part: str = "holdout-1",
    tasks: Mapping[str, SamplingTask] | None = None,
) -> list[Finding]:
    """Step 1: build and verify a holdout's collections under `root / part`; for a new holdout,
    check its separation (module docstring).

    Returns:
        Verification's and separation's findings; with any, nothing is left behind.

    Raises:
        ValueError: `part` isn't a holdout, or `root / part` exists already.
    """
    _holdout_only(part)
    build(plan, root, part=part, tasks=tasks)
    findings = verify(plan, root, part=part, tasks=tasks)
    if not findings and part != "holdout-1":
        findings = separation(plan, root, part, tasks=tasks)
    if findings:
        shutil.rmtree(Path(root) / part)
    return findings


def separation(
    plan: Plan, root: Path, part: str, *, tasks: Mapping[str, SamplingTask] | None = None
) -> list[Finding]:
    """The sources the holdout `part` shares with a sibling part or an unreserved
    collection, by digest (module docstring): one finding per part or collection, naming the
    count alone."""
    own = set(_digests(Path(root) / part / RESERVED))
    findings = []
    for sibling in sorted(p for p in Path(root).iterdir() if p.is_dir() and p.name != part):
        if (sibling / RESERVED).exists():
            shared = own & set(_digests(sibling / RESERVED))
            if shared:
                findings.append(Finding(part, _shared(len(shared), sibling.name)))
    tasks = tasks or loaded_tasks(plan)
    unreserved: dict[str, set[str]] = {}  # each unreserved collection's digests, by its name
    for name in plan.tasks:
        for collection, cells in plan.unreserved[name].items():
            unreserved.setdefault(collection, set()).update(
                digest(i.problem_key)
                for params in cells
                for i in unreserved_problems(tasks[name], params)
            )
    for collection, held in sorted(unreserved.items()):
        if own & held:
            findings.append(Finding(part, _shared(len(own & held), collection)))
    return findings


def _digests(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split()


def _shared(count: int, where: str) -> str:
    return f"{count} source{'' if count == 1 else 's'} shared with {where}"


def _holdout_only(part: str) -> None:
    if not is_holdout(part):
        raise ValueError(f"{part!r} isn't a holdout: its name must begin 'holdout'")


def holdout_pass(
    plan: Plan,
    root: Path,
    *,
    part: str = "holdout-1",
    tasks: Mapping[str, SamplingTask] | None = None,
    workers: int = 0,
) -> list[Finding]:
    """Step 2: the teacher pass on the holdout's collections, checked against L_u.

    Returns:
        The findings; with any, no new results are kept.

    Raises:
        ValueError: `part` isn't a holdout.
    """
    _holdout_only(part)
    findings = teacher_pass(plan, root, part=part, tasks=tasks, workers=workers)
    if findings:
        return findings
    results = Path(root) / part / PASS
    baseline_pass = Path(root) / "baseline" / PASS
    if not baseline_pass.exists():
        results.unlink()
        return [
            Finding(str(baseline_pass), "L_u spans every collection: run the baseline pass first")
        ]
    longest = max(
        (
            entry
            for path in (baseline_pass, results)
            for entry in json.loads(path.read_text(encoding="utf-8"))["longest_sentence"].values()
        ),
        key=lambda entry: entry["length"],
        default=None,
    )
    found = 0 if longest is None else longest["length"]
    if found != plan.l_u:
        results.unlink()
        said = (
            ""
            if longest is None
            else (f": {longest['sentence']!r}, in {longest['task']}/{longest['item']}")
        )
        return [Finding("L_u", f"declared {plan.l_u}, but the longest sentence is {found}{said}")]
    return []
