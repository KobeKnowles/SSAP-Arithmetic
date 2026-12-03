"""The teacher's answer-write offsets and the symbol's visibility. Teacher only: no agent is run
and no test is made.

The paper's movement hypothesis names "a competence limited to the body movement that the
demonstrations contain and to the cell offsets that this movement produces". This check lists
those offsets. Every problem of the redesign's part on addition and subtraction is demonstrated
under 9x9 U1, 5x5 U1 and 13x13 U1 (the agents' conditions) with the teacher pass's step limit
(`pass_budget`): the shortest problems (every problem of their cells), the validation set
(`validation-L2` to `validation-L5`) and the in-range and longer-length test sets (the validation
set and the shortest problems are the baseline's, byte for byte).

- An **answer write** is a `write` into a cell of the layout's answer field. Its **column** is
  counted from the ones column (the rightmost x of operand a) as 1; a final carry brought down
  is in column L + 1. Its **offset** is the arm's position less the body's (a MoveArm's dx, dy:
  the arm moves relative to the body). The **symbol** is in view when the cell (0, 0), where
  every layout puts the operation's symbol (layout.yaml's marks), lies within the view, the
  body's position plus or minus the field of view's half-widths.
- An offset is **new** at L = 6 to 8 when no answer write of the same operation and view used it
  at L <= 5.
- The **later moves** are the body moves after the opening walk (the "Later" column of the
  paper's table of body movement, counted as `teacher_moves.body_moves` counts them): each with
  the teacher's thoughts (the utterances of its NoOps) just before and after it, the column of
  cells it brings into view, and what the teacher does next.
- The **cross tab** reads the baseline's main agents' unsolved problems at L = 8 as the trace
  check's report does (`traces_l8.gather`): each problem's first missed milestone's column,
  against whether the teacher's answer write in that column under 9x9 uses a new offset and has
  the symbol in view.

    python -m ssap_arithmetic.study.redesign.teacher_offsets          # after traces-l8

writes `teacher-offsets.md` and `teacher-offsets.json` in the control's report folder.
"""

import asyncio
import collections
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ssapling.data import RecordStore

from ssap_arithmetic.data.plan import unreserved_problems
from ssap_arithmetic.data.verify import stored_items
from ssap_arithmetic.environments.records import frames
from ssap_arithmetic.study.sets.expand import expand, load_specification
from ssap_arithmetic.tasks import load_task
from ssap_arithmetic.teachers import demonstrate

from .teacher_moves import body_moves
from .traces_l8 import gather

__all__ = ["answer_writes", "cross_tab", "later_moves", "main", "survey"]

COLLECTIONS = Path("data")
SPECIFICATION = COLLECTIONS / "specifications" / "redesign.yaml"
PART = "redesign"
LAUNCH_FILE = "configs/baseline/launch.yaml"  # the baseline's: its outputs hold the trace check's
FOLDER = Path("outputs/analysis/control/report")
OPERATIONS = ("addition", "subtraction")
VIEWS = {"9x9": "9x9 U1", "5x5": "5x5 U1", "13x13": "13x13 U1"}
SYMBOL = (0, 0)  # every layout's operation symbol, where the body starts
ANSWER = "answer"
FORMATION = 5  # the formation range's largest L
# The later move's reading, from the procedures (addition/procedure.py: "The '+' column ends the
# operands"; subtraction's reads the next column of a likewise) and the tables above it.
READING = (
    "The procedure reads each column's cells, right to left, until the column after the leftmost "
    "digits, the symbol's column at x = 0, holds no digit: that column ends the operands. At "
    "L = 8 the body stands at x = 5 after its walk, so the 9x9 view spans x = 1 to 9 and that "
    "column lies one cell outside it. The teacher moves one cell west to bring it into view: it "
    'thinks "find a" ("find next" on subtraction), reads a\'s cell there, (0, 1), above the '
    "symbol, finds it empty and submits. Addition's stop test also reads b's cell there, which "
    "is the '+' itself at (0, 0), and the carry cell (0, 2): the same move brings them into "
    "view, and no thought names them. When column 8 carries, the teacher moves instead to write "
    "the carry over the symbol, at (0, 2), and brings it down into the answer at (0, -2). The "
    "Later column of the paper's table of body movement counts this move: one later move on "
    "every L = 8 problem, as the table gives."
)
FIVE_LATER = (
    'The 5x5 Later column of the table of body movement in the paper gives ranges ("1 to 2" at '
    'L = 5 to "1 to 5" at L = 8); every problem of a length makes the same number of later '
    "moves, as above."
)
THIRTEEN_WALK = (
    "Under 13x13 the body doesn't move at L <= 5 (the paper's table of body movement), so an "
    "offset there is also the cell's place from the symbol. At L = 6, 7 and 8 the teacher first "
    "walks 1, 2 and 3 cells, a walk never demonstrated at L <= 5, so an offset not flagged new "
    "doesn't mean the movement was shown."
)
BORROWS = (
    "A first missed milestone is placed by the first cell its step writes: on subtraction a "
    "borrow's step writes the lender's borrow cell (y = 2) first, so it is flagged by its "
    "column's answer write. The body doesn't move within the calculation, so both writes have "
    "the same dx."
)


def answer_writes(record: Any) -> list[dict[str, Any]]:
    """A demonstration's answer writes, in order: {step, column, offset, symbol}."""
    info = record.header.reset.info
    cells = set(map(tuple, info["fields"][ANSWER]))
    ones = max(x for x, _ in info["fields"]["a"])
    h_x, h_y = info["environment"]["fov"]
    found = []
    for step, frame in enumerate(frames(record)[1:], 1):
        action = (record.steps[step - 1].executed_actions or {})["student"]
        if action["type"] != "write" or frame.arm not in cells:
            continue
        (b_x, b_y), (a_x, a_y) = frame.body, frame.arm
        found.append({
            "step": step,
            "column": ones - a_x + 1,
            "offset": (a_x - b_x, a_y - b_y),
            "symbol": abs(SYMBOL[0] - b_x) <= h_x and abs(SYMBOL[1] - b_y) <= h_y,
        })  # fmt: skip
    return found


def later_moves(record: Any) -> list[dict[str, Any]]:
    """A demonstration's body moves after its opening walk: {step, dx, before, after, shows,
    next}: the thoughts just before and after it (the NoOps' utterances), the x of the column it
    brings into view (None when it brings none), and the teacher's next actions up to its next
    write or submit, each as "type (x, y)" for a write."""
    actions = [(step.executed_actions or {})["student"] for step in record.steps]
    walk, _ = body_moves([a["type"] for a in actions])
    seen, found = 0, []
    shown = frames(record)
    h_x = record.header.reset.info["environment"]["fov"][0]
    for step, action in enumerate(actions, 1):
        if action["type"] != "noop":
            seen += 1
        if action["type"] != "move_body" or seen <= walk:
            continue
        before = shown[step - 1].body[0]
        after = shown[step].body[0]
        edge = after - h_x if after < before else after + h_x
        found.append({
            "step": step,
            "dx": action["dx"],
            "before": _thought(actions, step, -1),
            "after": _thought(actions, step, +1),
            "shows": edge if after != before else None,
            "next": _next(actions, shown, step),
        })  # fmt: skip
    return found


def _thought(actions: Sequence[Mapping[str, Any]], step: int, way: int) -> str | None:
    """The utterance of the NoOp next to `step` (1-based) on the side `way`, if one is."""
    index = step - 1 + way
    if 0 <= index < len(actions) and actions[index]["type"] == "noop":
        return actions[index].get("utterance") or None
    return None


def _next(actions: Sequence[Mapping[str, Any]], shown: Sequence[Any], step: int) -> list[str]:
    """The workspace actions after `step` up to the next write or submit, as text."""
    found = []
    for later, action in enumerate(actions[step:], step + 1):
        if action["type"] == "noop":
            continue
        cell = shown[later].arm
        found.append(f"write at {cell}" if action["type"] == "write" else action["type"])
        if action["type"] in ("write", "submit"):
            break
    return found


def problems(root: Path, plan: Any, spec: Mapping[str, Any], operation: str) -> list[Any]:
    """The redesign's part's problems of `operation`: its stored collections and the shortest
    problems."""
    task = load_task(plan.tasks[operation])
    stored = stored_items(Path(root) / PART / operation)
    found = [d.instance for drawn in stored.values() for d in drawn]
    for params in plan.unreserved[operation]["shortest"]:
        found += list(unreserved_problems(task, params))
    return found


def _length(inputs: Mapping[str, Any]) -> int:
    return max(len(str(inputs["a"])), len(str(inputs["b"])))


def survey(root: Path = COLLECTIONS, specification: Path = SPECIFICATION) -> dict[str, Any]:
    """Every problem demonstrated under the three views (module docstring): by view, operation,
    L and column, the offsets of its answer writes with their counts and how many had the symbol
    in view; the later moves at L = 8; and each L = 8 problem's answer writes by id."""
    spec = load_specification(specification)
    plan = expand(spec)
    made: dict[str, Any] = {"columns": {}, "later": {}, "l8": {}, "counts": {}}
    for operation in OPERATIONS:
        task = load_task(plan.tasks[operation])
        found = problems(root, plan, spec, operation)
        made["counts"][operation] = dict(sorted(collections.Counter(
            _length(p.inputs) for p in found).items()))  # fmt: skip
        for view, condition in VIEWS.items():
            environment = {**plan.conditions[condition], "step_limit": dict(plan.pass_budget)}
            columns: dict[int, dict[int, dict[str, Any]]] = {}
            later: collections.Counter[str] = collections.Counter()
            counted: collections.Counter[int] = collections.Counter()
            with asyncio.Runner() as runner:  # one loop for the batch
                for problem in found:
                    length = _length(problem.inputs)
                    record = demonstrate(task, environment, plan.teacher, problem.inputs,
                                         record_id="offsets", runner=runner)  # fmt: skip
                    writes = answer_writes(record)
                    for write in writes:
                        held = columns.setdefault(length, {}).setdefault(
                            write["column"], {"offsets": collections.Counter(), "symbol": 0,
                                              "writes": 0})  # fmt: skip
                        held["offsets"][write["offset"]] += 1
                        held["symbol"] += write["symbol"]
                        held["writes"] += 1
                    if length == 8:
                        moves = later_moves(record)
                        counted[len(moves)] += 1
                        for move in moves:
                            later[json.dumps({k: move[k] for k in ("dx", "before", "after", "shows",
                                                                   "next")})] += 1  # fmt: skip
                        if view == "9x9":
                            made["l8"].setdefault(operation, {})[problem.id] = writes
            made["columns"].setdefault(view, {})[operation] = columns
            made["later"].setdefault(view, {})[operation] = {
                "moves per problem": dict(sorted(counted.items())),
                "moves": [{**json.loads(k), "problems": n} for k, n in later.most_common()],
            }
    return made


def offsets(columns: Mapping[int, Mapping[int, Mapping[str, Any]]]) -> dict[str, Any]:
    """One view and operation's offsets: those used at L <= 5 with their writes, those of them
    used there only by final carries brought down (column L + 1), and at each column of L = 6 to
    8 the offsets with whether each is new."""
    early: collections.Counter[tuple[int, int]] = collections.Counter()
    sums: set[tuple[int, int]] = set()
    for length, by_column in columns.items():
        if length <= FORMATION:
            for column, held in by_column.items():
                early.update(held["offsets"])
                if column <= length:  # a column sum, not a final carry brought down
                    sums.update(held["offsets"])
    beyond = {
        length: {
            column: [{"offset": o, "writes": n, "new": o not in early}
                     for o, n in sorted(held["offsets"].items())]
            for column, held in sorted(columns[length].items())
        }
        for length in sorted(columns) if length > FORMATION
    }  # fmt: skip
    return {"early": dict(sorted(early.items())), "beyond": beyond,
            "final carries only": sorted(set(early) - sums)}  # fmt: skip


def cross_tab(
    agents: Sequence[Mapping[str, Any]],
    ids: Mapping[str, Sequence[str]],
    l8: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    early: Mapping[str, Iterable[tuple[int, int]]],
) -> dict[str, Any]:
    """The main agents' unsolved problems at L = 8 by operation: first missed milestone's column x
    whether the teacher's 9x9 answer write in that column used a new offset x whether it had the
    symbol in view; the all-reached problems apart; and how many of those with a missed milestone
    (with an answer write in its column) missed it at a new offset. `ids`: each agent's problems,
    in the order of its readings."""
    made: dict[str, Any] = {}
    for agent in agents:
        if agent["group"] != "main" or agent["missing"]:
            continue
        op = agent["operation"]
        held = made.setdefault(op, {"cells": collections.Counter(), "all reached": 0,
                                    "no answer write": 0, "missed": 0,
                                    "at new offsets": 0})  # fmt: skip
        used = set(early[op])
        for problem, read in zip(ids[agent["id"]], agent["readings"], strict=True):
            if read["solved"]:
                continue
            if read["missed"] is None:
                held["all reached"] += 1
                continue
            column = read["missed"]["column"]
            writes = [w for w in l8[op][problem] if w["column"] == column]
            if not writes:
                held["no answer write"] += 1
                continue
            new = any(tuple(w["offset"]) not in used for w in writes)
            symbol = all(w["symbol"] for w in writes)
            held["cells"][column, new, symbol] += 1
            held["missed"] += 1
            held["at new offsets"] += new
    for held in made.values():
        held["cells"] = [{"column": c, "new offset": n, "symbol in view": s, "problems": k}
                         for (c, n, s), k in sorted(held["cells"].items())]  # fmt: skip
    return made


def _ids(launch_file: str) -> dict[str, list[str]]:
    """Each main agent's problems in the order `gather` reads them: its records' sorted ids,
    without those the rerun check left out (`traces_l8._read`)."""
    from ssap_arithmetic.evidence.launchfile import load_launch_file

    from .traces_l8 import RECORDS, RESULT

    launch = load_launch_file(launch_file)
    found = {}
    for folder in Path(launch.outputs).iterdir():
        store_path = folder / RECORDS
        if not store_path.is_dir():
            continue
        store = RecordStore(store_path)
        differs = store.load_document(f"results/{RESULT}")["differs"]
        found[folder.name] = [rid.split(":", 1)[1] for rid in sorted(store.record_ids())
                              if rid.split(":", 1)[1] not in differs]  # fmt: skip
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Survey, cross-tabulate, and write the tables (module docstring)."""
    made = survey()
    tables: dict[str, Any] = {"counts": made["counts"], "views": {}, "later": made["later"]}
    early = {}
    for view, by_op in made["columns"].items():
        tables["views"][view] = {}
        for op, columns in by_op.items():
            tables["views"][view][op] = {
                "offsets": offsets(columns),
                "symbol": {length: {column: f"{held['symbol']} of {held['writes']}"
                                    for column, held in sorted(by_column.items())}
                           for length, by_column in sorted(columns.items())},
            }  # fmt: skip
            if view == "9x9":
                early[op] = tables["views"][view][op]["offsets"]["early"]
    agents, failed = gather([LAUNCH_FILE], SPECIFICATION)
    if failed:
        raise ValueError(f"the teacher control failed: {failed[:3]}")
    tables["cross"] = cross_tab(agents, _ids(LAUNCH_FILE), made["l8"], early)
    for op, held in tables["cross"].items():  # new offsets against columns unseen at L <= 5
        columns = made["columns"]["9x9"][op]
        seen = {c for length, by in columns.items() if length <= FORMATION for c in by}
        beyond = tables["views"]["9x9"][op]["offsets"]["beyond"][8]
        held["new columns"] = sorted(c for c, found in beyond.items()
                                     if any(f["new"] for f in found))  # fmt: skip
        held["unseen columns"] = sorted(c for c in beyond if c not in seen)
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "teacher-offsets.json").write_text(json.dumps(_plain(tables), indent=1) + "\n",
                                                encoding="utf-8")  # fmt: skip
    (FOLDER / "teacher-offsets.md").write_text(_markdown(tables), encoding="utf-8")
    print(FOLDER / "teacher-offsets.md")
    return 0


def _plain(value: Any) -> Any:
    """JSON-ready: tuple keys and offsets as text."""
    if isinstance(value, Mapping):
        return {(_offset(k) if isinstance(k, tuple) else str(k)): _plain(v)
                for k, v in value.items()}  # fmt: skip
    if isinstance(value, tuple):
        return _offset(value)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _offset(offset: Sequence[int]) -> str:
    return f"({offset[0]:+d}, {offset[1]:+d})"


def _markdown(tables: Mapping[str, Any]) -> str:
    """The tables (module docstring)."""
    lines = ["# The teacher's answer-write offsets (teacher only)", ""]
    lines.append("Problems demonstrated, by L: " + "; ".join(
        f"{op} " + ", ".join(f"L{L} {n}" for L, n in counts.items())
        for op, counts in tables["counts"].items()) + ".")  # fmt: skip
    for view, by_op in tables["views"].items():
        for op, held in by_op.items():
            o = held["offsets"]
            lines += [
                "",
                f"## {view} view, {op}",
                "",
                "Offsets (dx, dy) of the answer writes at L <= 5, with their writes: "
                + ", ".join(f"{_offset(k)} {n}" for k, n in o["early"].items())
                + ".",
            ]
            if o["final carries only"]:
                lines.append(
                    "Used there only by final carries brought down, never by a column "
                    "sum: " + ", ".join(map(_offset, o["final carries only"])) + "."
                )
            if not any(
                f["new"] for by in o["beyond"].values() for found in by.values() for f in found
            ):
                lines.append("No offset at L = 6 to 8 is new.")
            if view == "13x13":
                lines.append(THIRTEEN_WALK)
            lines.append("")
            lines += [
                "| L | Column | Offsets (writes; * never used at L <= 5) |",
                "| --- | --- | --- |",
            ]
            for length, by_column in o["beyond"].items():
                for column, found in by_column.items():
                    text = ", ".join(f"{_offset(f['offset'])}{'*' if f['new'] else ''} "
                                     f"({f['writes']})" for f in found)  # fmt: skip
                    lines.append(f"| {length} | {column} | {text} |")
            lines += ["", "Symbol in view when the column's answer is written (writes with it in "
                      "view, of all):", ""]  # fmt: skip
            most = max(max(by_column) for by_column in held["symbol"].values())
            lines += ["| L | " + " | ".join(f"c{c}" for c in range(1, most + 1)) + " |",
                      "|" + " --- |" * (most + 1)]  # fmt: skip
            for length, by_column in held["symbol"].items():
                cells = [by_column.get(c, "") for c in range(1, most + 1)]
                lines.append(f"| {length} | " + " | ".join(cells) + " |")
    for view, by_op in tables["later"].items():
        for op, held in by_op.items():
            lines += ["", f"## Later moves at L = 8, {view} view, {op}", "",
                      "Later moves per problem (the Later column of the paper's table of body "
                      "movement): " + ", ".join(
                          f"{k}: {n} problems" for k, n in held["moves per problem"].items()) + ".",
                      ""]  # fmt: skip
            if not held["moves"]:
                lines.append("No later moves.")
                continue
            lines += ["| dx | Thought before | Thought after | Column brought into view (x) "
                      "| Next | Problems |", "| --- | --- | --- | --- | --- | --- |"]  # fmt: skip
            for m in held["moves"][:12]:
                lines.append(f"| {m['dx']} | {m['before'] or '-'} | {m['after'] or '-'} | "
                             f"{m['shows']} | {'; '.join(m['next'])} | "
                             f"{m['problems']} |")  # fmt: skip
            if len(held["moves"]) > 12:
                lines.append(f"\n{len(held['moves']) - 12} more kinds in the JSON.")
            if view == "5x5":
                lines += ["", FIVE_LATER]
    lines += ["", "## What the later move at L = 8 is for (9x9 view)", "", READING]
    lines += ["", "## The baseline's main agents' unsolved problems at L = 8 (9x9 view)", ""]
    for op, held in tables["cross"].items():
        lines += [f"### {op}", "",
                  "| First missed column | New offset | Symbol in view | Problems |",
                  "| --- | --- | --- | --- |"]  # fmt: skip
        for cell in held["cells"]:
            lines.append(
                f"| {cell['column']} | {'yes' if cell['new offset'] else 'no'} | "
                f"{'yes' if cell['symbol in view'] else 'no'} | {cell['problems']} |"
            )
        share = held["at new offsets"] / held["missed"] if held["missed"] else 0.0
        lines += ["", f"At a new offset: {held['at new offsets']} of {held['missed']} "
                  f"({100 * share:.1f} %). All reached: {held['all reached']}; no answer write "
                  f"in the column: {held['no answer write']}."]  # fmt: skip
        if held["new columns"] == held["unseen columns"]:
            lines.append(
                "Here a new offset is the same as a column never written at L <= 5 (columns "
                + ", ".join(map(str, held["new columns"]))
                + "): each column's answer is written at one offset on every L = 8 problem, and "
                "the symbol is out of view for every column. So the share can't tell offsets "
                "from column positions, the two substitutes the paper says the 9x9 view doesn't "
                "separate."
            )
        else:
            lines.append(f"Columns at new offsets: {held['new columns']}; columns never written "
                         f"at L <= 5: {held['unseen columns']}.")  # fmt: skip
        lines += ["", BORROWS, ""] if op == "subtraction" else [""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
