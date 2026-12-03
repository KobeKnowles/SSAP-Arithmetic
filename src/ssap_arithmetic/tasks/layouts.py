"""Layout files: a task's layout as plain YAML.

A layout file says where a problem goes on the grid, for any problem of the task:

    fields:
      number:
        at: [0, 1]            # the anchor cell
        grows: right          # right: the anchor is the field's first cell; left: its last
        holds: number         # written at reset from this input, one character per cell
      copy:
        at: [-1, 0]
        grows: right
        length: len(number) + 1
    marks:
      - {at: [-2, 1], symbol: "+"}
      - {at: [1, -1], grows: left, length: len(number) + 1, symbol: "-", note: a line}
    answer: [copy]
    examples:
      - {inputs: {number: "7"}, note: one digit}

- A **field** is a row of cells, listed left to right (reading order), so a procedure's
  `field.digit(0)` is always its last cell. It **holds** an input, written in at reset and exactly
  as long as the input, or has a **length** and starts empty, for the student to write in.
- A **mark** is a fixed symbol written at reset, such as an operator. Given a **length** and a
  direction (`grows`), as a field is, it writes its symbol in every cell along them: a line.
- The **answer** fields are what the answer reader gets at Submit, in order.
- A field or mark may have a **note**: plain words saying what it is meant to be, for people
  only. The **examples** are problems chosen to show the layout's edge cases, each its inputs
  and a note, for checking the layout. Neither changes the layout.
- A **length or coordinate** may be a whole number, or an expression over the inputs: whole
  numbers, `len(INPUT)`, `value(INPUT)`, `max(...)`, `min(...)`, `+`, `-` and parentheses. `len`
  of an input is the length of its text as written into a field, so an integer's number of
  digits; `value` of a whole-number input is the number itself, so a target can sit k cells
  away. Expressions are parsed, and only those forms are evaluated: nothing is run as Python.

The layout's cells come field by field in the file's order, each in reading order, then the
marks. No two fields or marks may share a cell. Every error names the field or mark, and what is
wrong. `placed` says which field or mark placed each cell, from the same pass. `examples` returns
the examples, checked as `lay_out` checks them.
"""

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from ssapling.core import load_config

from ssap_arithmetic.environments import EMPTY, Layout

Source = str | os.PathLike[str] | Mapping[str, Any]
"""A layout file's path, or the layout it holds."""

_KEYS = ("fields", "marks", "answer", "examples")
_FIELD_KEYS = ("at", "grows", "holds", "length", "note")
_MARK_KEYS = ("at", "grows", "length", "symbol", "note")
_EXAMPLE_KEYS = ("inputs", "note")


@dataclass(frozen=True)
class Placed:
    """What placed a cell: a field and the digit a procedure would call it (`digit(0)` is the
    field's last cell), or a mark, numbered from 1 as the errors number them."""

    field: str | None = None
    digit: int | None = None
    mark: int | None = None


def lay_out(source: Source, inputs: Mapping[str, Any]) -> Layout:
    """The layout of the problem with `inputs`, from a layout file or the layout it holds.

    Raises:
        ValueError: The layout is malformed, or doesn't fit these inputs; the error names the
            field or mark, and what is wrong.
    """
    return _lay_out(source, inputs)[0]


def placed(source: Source, inputs: Mapping[str, Any]) -> dict[tuple[int, int], Placed]:
    """Which field or mark placed each cell of the problem with `inputs`: fields in the file's
    order, each in reading order, then the marks.

    Raises:
        ValueError: As `lay_out`.
    """
    return _lay_out(source, inputs)[1]


def examples(source: Source) -> list[dict[str, Any]]:
    """The layout's examples, each its `inputs` and maybe a `note`, in the file's order; [] for a
    layout without examples.

    Raises:
        ValueError: The layout has a key a layout file doesn't, or an example is malformed; the
            error names the example.
    """
    layout = source if isinstance(source, Mapping) else load_config(source)
    _known(layout, _KEYS, "the layout")
    _examples(layout.get("examples"))
    return [dict(example) for example in _list(layout.get("examples"), "examples")]


def _lay_out(
    source: Source, inputs: Mapping[str, Any]
) -> tuple[Layout, dict[tuple[int, int], Placed]]:
    layout = source if isinstance(source, Mapping) else load_config(source)
    _known(layout, _KEYS, "the layout")
    lengths = {name: len(t) for name, value in inputs.items() if (t := _text(value)) is not None}
    values = {name: value for name, value in inputs.items() if _whole(value)}
    cells: list[tuple[int, int, int]] = []
    fields: dict[str, tuple[tuple[int, int], ...]] = {}
    taken: dict[tuple[int, int], str] = {}  # which field or mark has each cell
    by: dict[tuple[int, int], Placed] = {}
    for name, field in _mapping(layout.get("fields"), "fields").items():
        where = f"field {name!r}"
        _known(field, _FIELD_KEYS, where)
        _note(field, where)
        x, y = _position(field.get("at"), lengths, values, where)
        grows = field.get("grows")
        if grows not in ("left", "right"):
            raise ValueError(f"{where}: grows must be left or right; got {grows!r}")
        holds, length = field.get("holds"), field.get("length")
        if holds is not None and length is not None:
            raise ValueError(f"{where}: give holds (an input) or length, not both")
        if holds is None and length is None:
            raise ValueError(f"{where}: give holds (an input) or length; it has neither")
        if holds is not None:
            if holds not in inputs:
                known = ", ".join(map(repr, inputs)) or "none"
                raise ValueError(f"{where} holds {holds!r}, which isn't an input (inputs: {known})")
            text = _text(inputs[holds])
            if text is None:
                raise ValueError(f"{where} holds {holds!r}, which isn't text or a whole number")
            if not text:
                raise ValueError(f"{where} holds {holds!r}, which is empty; a field needs a cell")
            written, count = text, len(text)
        else:
            count = _evaluate(length, lengths, values, where)
            if count < 1:
                raise ValueError(
                    f"{where}: its length, {length!r}, comes to {count}; a field needs at least "
                    "one cell"
                )
        run = _run(x, y, grows, count)
        for i, cell in enumerate(run):
            _take(taken, cell, where)
            by[cell] = Placed(field=name, digit=count - 1 - i)
        fields[name] = run
        if holds is not None:
            cells += [(cx, cy, _symbol(c, where)) for (cx, cy), c in zip(run, written, strict=True)]
    for i, mark in enumerate(_list(layout.get("marks"), "marks"), start=1):
        where = f"mark {i}"
        _known(mark, _MARK_KEYS, where)
        _note(mark, where)
        x, y = _position(mark.get("at"), lengths, values, where)
        symbol = mark.get("symbol")
        if not (isinstance(symbol, str) and len(symbol) == 1):
            raise ValueError(f"{where}: its symbol must be one character; got {symbol!r}")
        grows, length = mark.get("grows"), mark.get("length")
        if grows is None and length is None:
            run = ((x, y),)
        elif length is None:
            raise ValueError(f"{where}: a line needs a length as well as grows")
        elif grows is None:
            raise ValueError(f"{where}: a line needs grows (left or right) as well as a length")
        elif grows not in ("left", "right"):
            raise ValueError(f"{where}: grows must be left or right; got {grows!r}")
        else:
            count = _evaluate(length, lengths, values, where)
            if count < 1:
                raise ValueError(
                    f"{where}: its length, {length!r}, comes to {count}; a line needs at least "
                    "one cell"
                )
            run = _run(x, y, grows, count)
        for cell in run:
            _take(taken, cell, where)
            by[cell] = Placed(mark=i)
            cells.append((*cell, _symbol(symbol, where)))
    answer = _list(layout.get("answer"), "answer")
    unknown = [name for name in answer if name not in fields]
    if unknown:
        raise ValueError(f"the answer names {', '.join(map(repr, unknown))}, which isn't a field")
    _examples(layout.get("examples"))
    return Layout(cells=tuple(cells), fields=fields, answer_fields=tuple(answer)), by


def write_layout(path: str | os.PathLike[str], layout: Mapping[str, Any]) -> None:
    """Write `layout` to `path` as plain YAML, in a fixed order: fields (each `at`, `grows`, then
    `holds` or `length`, then `note`), marks (each `at`, then a line's `grows` and `length`, then
    `symbol`, then `note`), answer, examples (each `inputs`, then `note`). Empty marks and
    examples are left out.

    Raises:
        ValueError: The layout has a key a layout file doesn't.
    """
    _known(layout, _KEYS, "the layout")
    fields = {}
    for name, field in _mapping(layout.get("fields"), "fields").items():
        _known(field, _FIELD_KEYS, f"field {name!r}")
        fields[name] = {key: field[key] for key in _FIELD_KEYS if key in field}
    ordered: dict[str, Any] = {"fields": fields}
    marks = _list(layout.get("marks"), "marks")
    for i, mark in enumerate(marks, start=1):
        _known(mark, _MARK_KEYS, f"mark {i}")
    if marks:
        ordered["marks"] = [{key: mark[key] for key in _MARK_KEYS if key in mark} for mark in marks]
    ordered["answer"] = list(_list(layout.get("answer"), "answer"))
    examples = _list(layout.get("examples"), "examples")
    for i, example in enumerate(examples, start=1):
        _known(example, _EXAMPLE_KEYS, f"example {i}")
    if examples:
        ordered["examples"] = [
            {key: example[key] for key in _EXAMPLE_KEYS if key in example} for example in examples
        ]
    # No wrapping: a note stays on its line, so a rewrite changes only what changed.
    text = yaml.safe_dump(ordered, sort_keys=False, default_flow_style=None, width=float("inf"))
    Path(path).write_text(text, encoding="utf-8")


# Checking and evaluating


def _known(value: Any, keys: tuple[str, ...], where: str) -> None:
    """`value` must be a mapping with only `keys`."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping of {', '.join(keys)}; got {value!r}")
    unknown = [key for key in value if key not in keys]
    if unknown:
        raise ValueError(
            f"{where}: unknown key {', '.join(map(repr, unknown))}; the keys are {', '.join(keys)}"
        )


def _note(part: Mapping[str, Any], where: str) -> None:
    """A field's or mark's note, if it has one, must be text."""
    note = part.get("note")
    if note is not None and not isinstance(note, str):
        raise ValueError(f"{where}: its note must be text; got {note!r}")


def _examples(value: Any) -> None:
    """Each example must be a mapping with its inputs, as a mapping, and maybe a note."""
    for i, example in enumerate(_list(value, "examples"), start=1):
        where = f"example {i}"
        _known(example, _EXAMPLE_KEYS, where)
        if "inputs" not in example:
            raise ValueError(f"{where}: give its inputs, a mapping by name")
        if not isinstance(example["inputs"], Mapping):
            raise ValueError(
                f"{where}: its inputs must be a mapping, by name; got {example['inputs']!r}"
            )
        _note(example, where)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, by name; got {value!r}")
    return value


def _list(value: Any, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list; got {value!r}")
    return value


def _text(value: Any) -> str | None:
    """An input's text as written into a field: text as it is, a whole number in decimal; None
    for anything else."""
    if isinstance(value, str):
        return value
    if _whole(value):
        return str(value)
    return None


def _whole(value: Any) -> bool:
    """Whether an input is a whole number: an int, but not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _symbol(character: str, where: str) -> int:
    if ord(character) >= EMPTY:
        raise ValueError(f"{where}: {character!r} isn't an ASCII character")
    return ord(character)


def _run(x: int, y: int, grows: str, count: int) -> tuple[tuple[int, int], ...]:
    """`count` cells in reading order, starting (right) or ending (left) at (x, y)."""
    start = x if grows == "right" else x - count + 1
    return tuple((start + i, y) for i in range(count))


def _take(taken: dict[tuple[int, int], str], cell: tuple[int, int], where: str) -> None:
    """Give `cell` to `where`, unless another field or mark has it."""
    if cell in taken:
        raise ValueError(f"{where} and {taken[cell]} both use the cell {cell}")
    taken[cell] = where


def _position(
    value: Any, lengths: Mapping[str, int], values: Mapping[str, int], where: str
) -> tuple[int, int]:
    if not (isinstance(value, list) and len(value) == 2):
        raise ValueError(f"{where}: at must be [x, y]; got {value!r}")
    return _evaluate(value[0], lengths, values, where), _evaluate(value[1], lengths, values, where)


def _evaluate(
    expression: Any, lengths: Mapping[str, int], values: Mapping[str, int], where: str
) -> int:
    """A whole number, or an expression over the inputs' lengths and whole-number values,
    worked out."""
    if isinstance(expression, int) and not isinstance(expression, bool):
        return expression
    if not isinstance(expression, str):
        raise ValueError(f"{where}: {expression!r} isn't a whole number or an expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError(f"{where}: can't read the expression {expression!r}") from None
    return _value(tree.body, lengths, values, where, expression)


def _value(
    node: ast.expr,
    lengths: Mapping[str, int],
    values: Mapping[str, int],
    where: str,
    expression: str,
) -> int:
    """The value of one part of an expression; anything but the allowed forms is an error."""
    match node:
        case ast.Constant(value=int() as number) if not isinstance(number, bool):
            return number
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_value(operand, lengths, values, where, expression)
        case ast.BinOp(left=left, op=ast.Add() | ast.Sub() as op, right=right):
            a = _value(left, lengths, values, where, expression)
            b = _value(right, lengths, values, where, expression)
            return a + b if isinstance(op, ast.Add) else a - b
        case ast.Call(func=ast.Name(id="len"), args=[ast.Name(id=name)], keywords=[]):
            if name not in lengths:
                known = ", ".join(map(repr, lengths)) or "none"
                raise ValueError(
                    f"{where}: {expression!r} takes len({name}), but {name!r} isn't an input "
                    f"(inputs: {known})"
                )
            return lengths[name]
        case ast.Call(func=ast.Name(id="value"), args=[ast.Name(id=name)], keywords=[]):
            if name not in values:
                known = ", ".join(map(repr, values)) or "none"
                raise ValueError(
                    f"{where}: {expression!r} takes value({name}), but {name!r} isn't a "
                    f"whole-number input (whole-number inputs: {known})"
                )
            return values[name]
        case ast.Call(
            func=ast.Name(id="max" | "min" as function), args=[_, *_] as args, keywords=[]
        ):
            each = [_value(arg, lengths, values, where, expression) for arg in args]
            return max(each) if function == "max" else min(each)
    raise ValueError(
        f"{where}: {expression!r} uses something a layout can't: only whole numbers, "
        "len(INPUT), value(INPUT), max(...), min(...), + and - are allowed"
    )
