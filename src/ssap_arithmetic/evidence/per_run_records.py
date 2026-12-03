"""The per-run records' builder: it makes the per-run records, which the paper's numbers are
read from.

`build` joins the ledger's entries with what each run left in its store, by a field list the
paper declares, so a later paper adds fields without changing the builder:

    fields:
      stage: {source: entry, path: stage}                       # the ledger entry
      accuracy: {source: results/final-in-range,           # a document in the run's store
                 path: aggregates.exact_equal.value}            # keys, by dots; * maps over keys
    summary: [accuracy]                                         # summarised per configuration

    build(settings, [ledger_a, ledger_b], outputs=Path("outputs"),
          path=Path("per-run-records.json"))

- **Rows.** One per run, in the ledger's order (start time, then id), so every run ever
  started has one. An entry is a run's, but for a restarted attempt (`ledger.restarted`): it
  has no row of its own, and its run's row lists it under `restarts` ({id, reason}, in start
  order); a restarted attempt whose run the ledgers don't hold is refused, naming both. Each
  row holds the per-run records' own columns (`OWN`), then each field. Given `rounds`, {ledger
  folder: round}, a `round` column follows the own columns, each row its ledger's round; an
  entry in the ledgers of two rounds is refused, naming it (an entry in the wrong round's
  ledger). A run is `counted`
  when it is done (`completed` or `phase_budget`, the launcher's rule) and not invalidated; the
  summary and the analysis count only these.
- **A run's store** is `<outputs>/<entry id>`, the launcher's output for it, read as SSAPling's
  `RecordStore` only if it is one already: building never makes a store.
- **Absent values are None**, never 0: a path that leads nowhere, a document the store lacks, or
  a run with no store. A counted run lacking a document a field names is refused, so the
  per-run records are never built from records that miss a run. A field declared
  `later: true` is the exception: its document is made after the run is first counted (the
  holdout test's results), so without it the field is None and the run isn't refused.
- **The summary**, per configuration (in the order first seen) and summarised field: the counted
  runs that have a value, with `evaluate.uncertainty`'s `runs` (mean, SD, range, t-interval).
  Given `rounds`, per round and configuration, each entry naming its round: one
  configuration's runs in two rounds are two runs each.
- **The per-run records hold nothing but what the records give**, no time of their own, and
  are written whole, so the same records always give the same bytes.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from ssapling.core import load_config, setting, validate_settings
from ssapling.data import RecordStore

from ssap_arithmetic.evaluate.uncertainty import runs

from .ledger import entries

__all__ = ["OWN", "Field", "PerRunRecordsSettings", "build", "load_per_run_records"]

OWN = ("id", "configuration", "run", "wave", "status", "invalidation", "restarts", "counted")
"""The per-run records' own columns, from the ledger entry (`restarts`, from its restarted
attempts), before the declared fields."""

ENTRY = "entry"  # the source that is the ledger entry itself
_DONE = ("completed", "phase_budget")


@dataclass(frozen=True)
class Field:
    """Where one of the per-run records' fields comes from."""

    source: str = setting(
        min_length=1,
        description="'entry', the ledger entry; or the name of a document in the run's store.",
    )
    path: str = setting(
        min_length=1,
        description="Keys into the source, joined by dots; '*' maps over every key of a mapping.",
    )
    later: bool = setting(
        False,
        description=(
            "Whether the field's document is made after the run is first counted (the holdout "
            "test's): absent, the field is None, and a counted run isn't refused for it."
        ),
    )


@dataclass(frozen=True)
class PerRunRecordsSettings:
    """A paper's field list."""

    fields: dict[str, Field] = setting(
        min_length=1,
        description="The per-run records' fields by name, in order, after their own columns.",
    )
    summary: list[str] = setting(
        default_factory=list, description="The fields summarised per configuration, by name."
    )

    def validate(self) -> None:
        problems = [
            f"field {name!r} is one of the per-run records' own columns ({', '.join(OWN)})"
            for name in self.fields
            if name in OWN
        ]
        problems += [
            f"the summary names {name!r}, which isn't a field"
            for name in self.summary
            if name not in self.fields
        ]
        if problems:
            raise ValueError("; ".join(problems))


def load_per_run_records(path: str | Path) -> PerRunRecordsSettings:
    """The field list in the YAML or JSON file at `path`.

    Raises:
        ConfigError: The list is malformed; it names every problem.
    """
    return validate_settings(PerRunRecordsSettings, load_config(path))


def _counted(entry: Mapping[str, Any]) -> bool:
    """Whether the summary and the analysis count the entry's run: done, and not invalidated."""
    return entry["status"] in _DONE and entry["invalidation"] is None


def build(
    settings: PerRunRecordsSettings | Mapping[str, Any],
    ledgers: Sequence[Path],
    *,
    outputs: Path,
    path: Path,
    rounds: Mapping[Path, int] | None = None,
) -> dict[str, Any]:
    """Build the per-run records from the `ledgers` and the runs' stores under `outputs`, write
    them whole to `path`, and return them (module docstring).

    Raises:
        ConfigError: The field list is malformed.
        ValueError: A ledger doesn't exist or two disagree (`ledger.entries`); a counted run
            lacks a document; two counted entries are one configuration's run; a summarised
            value isn't a number; an entry is in the ledgers of two rounds; a restarted attempt's
            run isn't in the ledgers. Nothing is written.
    """
    settings = validate_settings(PerRunRecordsSettings, settings)
    found = entries(*ledgers)
    restarts = _restarts(found)
    rows = [_row(entry, settings, Path(outputs), restarts.get(entry["id"], []))
            for entry in found if entry.get("restart") is None]  # fmt: skip
    own = list(OWN)
    if rounds is not None:
        of = _rounds(rounds)
        rows = [{**{k: row[k] for k in OWN}, "round": of.get(row["id"]),
                 **{k: v for k, v in row.items() if k not in OWN}} for row in rows]  # fmt: skip
        own.append("round")
    contents = {
        "columns": [*own, *settings.fields],
        "rows": rows,
        "summary": _summary(rows, settings),
    }
    _write(Path(path), contents)
    return contents


def _restarts(found: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Each run's restarted attempts, {id, reason} in start order, by the run's entry id.

    Raises:
        ValueError: A restarted attempt's run isn't among `found`, naming both.
    """
    held = {entry["id"] for entry in found}
    made: dict[str, list[dict[str, str]]] = {}
    for entry in found:
        restart = entry.get("restart")
        if restart is None:
            continue
        if restart["by"] not in held:
            raise ValueError(
                f"entry {entry['id']} is restarted as {restart['by']}, which isn't in the "
                "ledgers: a restart's run is read with it"
            )
        made.setdefault(restart["by"], []).append({"id": entry["id"], "reason": restart["reason"]})
    return made


def _rounds(rounds: Mapping[Path, int]) -> dict[str, int]:
    """Each entry's round, by id, from the files of each round's ledger.

    Raises:
        ValueError: An entry is in the ledgers of two rounds, naming it.
    """
    found: dict[str, int] = {}
    for ledger, number in rounds.items():
        for entry in entries(ledger):
            if found.setdefault(entry["id"], number) != number:
                raise ValueError(
                    f"entry {entry['id']} is in the ledgers of rounds {found[entry['id']]} and "
                    f"{number}: a run belongs to one round"
                )
    return found


def _row(
    entry: Mapping[str, Any],
    settings: PerRunRecordsSettings,
    outputs: Path,
    restarts: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    """The entry's row: its own columns (`restarts`, its restarted attempts), then each
    field's value."""
    named = {f.source for f in settings.fields.values() if f.source != ENTRY}
    documents = _documents(outputs / entry["id"], named)
    row = {name: entry[name] for name in OWN if name not in ("restarts", "counted")}
    row["restarts"] = [dict(each) for each in restarts]
    row["counted"] = _counted(entry)
    required = {f.source for f in settings.fields.values() if not f.later} - {ENTRY}
    missing = sorted(required - documents.keys())
    if row["counted"] and missing:
        raise ValueError(
            f"entry {entry['id']} ({entry['configuration']}, run {entry['run']}) is counted, but "
            f"its store at {outputs / entry['id']} has no {', '.join(map(repr, missing))}; "
            "copy its outputs here before building the per-run records"
        )
    sources = {ENTRY: entry, **documents}
    for name, field in settings.fields.items():
        row[name] = _follow(sources.get(field.source), field.path.split("."))
    return row


def _documents(store: Path, names: set[str]) -> dict[str, Any]:
    """The documents of `names` that the store at `store` holds; none if it isn't a store.
    Opened only if it is a store already, since SSAPling's RecordStore makes a missing one."""
    if not (store / "manifest.json").is_file():
        return {}
    opened = RecordStore(store)
    held = set(opened.document_names())
    return {name: opened.load_document(name) for name in names if name in held}


def _follow(value: Any, keys: Sequence[str]) -> Any:
    """The value at `keys` inside `value`, None where they lead nowhere; '*' maps over every
    key of a mapping."""
    if not keys:
        return value
    if not isinstance(value, Mapping):
        return None
    key, *rest = keys
    if key == "*":
        return {name: _follow(inner, rest) for name, inner in value.items()}
    return _follow(value[key], rest) if key in value else None


def _summary(
    rows: Sequence[Mapping[str, Any]], settings: PerRunRecordsSettings
) -> list[dict[str, Any]]:
    """Each configuration's summary of each summarised field, configurations as first seen; given
    rows with a round, each round's configuration apart, naming its round (the control's 9x9
    view at 1e-4 has the baseline's main configuration's levels and run numbers)."""
    by_configuration: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        key = json.dumps([row.get("round"), row["configuration"]], sort_keys=True)
        by_configuration.setdefault(key, []).append(row)
    summaries = []
    for group in by_configuration.values():
        used = [row for row in group if row["counted"]]
        _check_runs_once(used)
        rounded = {"round": group[0]["round"]} if "round" in group[0] else {}
        for name in settings.summary:
            values = [(row["run"], row[name], row["id"]) for row in used if row[name] is not None]
            summaries.append(
                {
                    **rounded,
                    "configuration": group[0]["configuration"],
                    "field": name,
                    **_summarise(name, values),
                }
            )
    return summaries


def _check_runs_once(used: Sequence[Mapping[str, Any]]) -> None:
    """Refuse two counted entries for one run of a configuration."""
    first: dict[int, str] = {}
    for row in used:
        if row["run"] in first:
            raise ValueError(
                f"entries {first[row['run']]} and {row['id']} are both counted as run "
                f"{row['run']} of {row['configuration']}; a run is counted once"
            )
        first[row["run"]] = row["id"]


def _summarise(name: str, values: Sequence[tuple[int, Any, str]]) -> dict[str, Any]:
    """N, each run's value, and `evaluate.uncertainty`'s run summary, over `values` (run, value,
    entry id)."""
    for _, value, identity in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(
                f"field {name!r} is summarised, but entry {identity}'s value is {value!r}, "
                "not a number"
            )
    in_order = sorted(values, key=lambda used: used[0])
    floats = [float(value) for _, value, _ in in_order]
    if not floats:
        return {
            "n": 0,
            "runs": [],
            "mean": None,
            "sd": None,
            "range": None,
            "interval": None,
        }
    summary = runs(floats)
    return {
        "n": len(floats),
        "runs": [{"run": run, "value": value} for run, value, _ in in_order],
        "mean": summary.mean,
        "sd": summary.sd,
        "range": list(summary.range),
        "interval": [summary.interval.low, summary.interval.high],
    }


def _write(path: Path, contents: Mapping[str, Any]) -> None:
    """Replace the file at `path` whole: write it beside, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.tmp")
    beside.write_bytes((json.dumps(contents, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    beside.replace(path)
