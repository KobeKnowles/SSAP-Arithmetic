"""The analysis tables: matched-pair factor contrasts over the per-run records' rows, with cost
as ratios, and the between-run SD pooled within configurations. No plots. A paper declares its
tables as settings:

    runs: [1, 10]                                       # every mean is over the same runs
    contrasts:
      D1-D0: {factor: protocol, levels: [D1, D0]}       # the first level minus the second
      wave2-wave1: {factor: wave, levels: ["2", "1"]}   # the between-wave check
    values: {in_range_accuracy: difference, generated_steps_total: ratio}
    variability: [in_range_accuracy]

    analyse(per_run, settings, tables=Path("tables.json"))   # evidence.per_run_records.build's

- **A contrast** pairs each configuration at the first level with the one that matches it on
  every other factor at the second. Each side is its configuration's mean over its counted runs
  within `runs` that have the value. A `difference` is `evaluate.uncertainty`'s `paired` over
  the pairs' differences; a `ratio` (a cost) is its `log_ratios` over the pairs, reported as a
  ratio.
- **The factor `wave`** is each row's wave, matched on the whole configuration, so the
  between-wave check is a contrast like the others.
- **A pair missing a side** is left out and listed, naming the levels it lacks; with no pair,
  the contrast is undefined (None), not 0.
- **Variability** is `pooled_sd` within configurations, over the same runs.
- The tables are written whole, from the per-run records alone, so the same records give the
  same bytes.

Nothing here names a factor, a level or a value: the paper's are in its settings.
"""

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ssapling.core import load_config, setting, validate_settings

from ssap_arithmetic.evaluate.uncertainty import Interval, log_ratios, paired, pooled_sd

__all__ = ["Contrast", "TablesSettings", "analyse", "load_tables"]

WAVE = "wave"  # the factor that is each row's wave, not a level of its configuration


@dataclass(frozen=True)
class Contrast:
    """One factor contrast: the first level minus the second."""

    factor: str = setting(
        min_length=1, description="A factor of the design, or 'wave' for each row's wave."
    )
    levels: tuple[str, str] = setting(
        description="The two levels compared: the contrast is the first minus the second."
    )

    def validate(self) -> None:
        if self.levels[0] == self.levels[1]:
            raise ValueError(f"level {self.levels[0]!r} is contrasted with itself")


@dataclass(frozen=True)
class TablesSettings:
    """A paper's analysis tables."""

    runs: tuple[int, int] = setting(
        description="The first and last run each configuration's mean is over."
    )
    contrasts: dict[str, Contrast] = setting(
        min_length=1, description="The contrasts, by name, each made of every value."
    )
    values: dict[str, Literal["difference", "ratio"]] = setting(
        min_length=1,
        description=(
            "The per-run records' fields contrasted, each as a difference, or a ratio (a cost)."
        ),
    )
    variability: list[str] = setting(
        default_factory=list,
        description="The fields whose SD pooled within configurations is given.",
    )

    def validate(self) -> None:
        first, last = self.runs
        if first < 1 or last < first:
            raise ValueError(f"runs {list(self.runs)} must start at 1 or later and run forwards")


def load_tables(path: str | Path) -> TablesSettings:
    """The tables settings in the YAML or JSON file at `path`.

    Raises:
        ConfigError: The settings are malformed; it names every problem.
    """
    return validate_settings(TablesSettings, load_config(path))


def analyse(
    per_run: Mapping[str, Any], settings: TablesSettings | Mapping[str, Any], *, tables: Path
) -> dict[str, Any]:
    """Make the tables from `per_run` (its columns and rows, as the per-run records' builder
    gives them), write them whole to `tables`, and return them (module docstring).

    Raises:
        ConfigError: The settings are malformed.
        ValueError: A contrast's factor is in no row, or a value isn't one of the per-run
            records' columns. Nothing is written.
    """
    settings = validate_settings(TablesSettings, settings)
    rows = per_run["rows"]
    _check(per_run, settings)
    contents = {
        "runs": list(settings.runs),
        "contrasts": [
            _contrast(rows, name, contrast, value, method, settings.runs)
            for name, contrast in settings.contrasts.items()
            for value, method in settings.values.items()
        ],
        "variability": [_variability(rows, value, settings.runs) for value in settings.variability],
    }
    _write(Path(tables), contents)
    return contents


def _check(per_run: Mapping[str, Any], settings: TablesSettings) -> None:
    """Refuse a contrast's factor that no row has, and a value that isn't a column."""
    factors = {factor for row in per_run["rows"] for factor in row["configuration"]} | {WAVE}
    problems = [
        f"contrast {name!r}: no row has the factor {contrast.factor!r}"
        for name, contrast in settings.contrasts.items()
        if contrast.factor not in factors
    ]
    problems += [
        f"{value!r} isn't one of the per-run records' columns"
        for value in [*settings.values, *settings.variability]
        if value not in per_run["columns"]
    ]
    if problems:
        raise ValueError("; ".join(problems))


def _contrast(
    rows: Sequence[Mapping[str, Any]],
    name: str,
    contrast: Contrast,
    value: str,
    method: str,
    runs: tuple[int, int],
) -> dict[str, Any]:
    """One contrast of one value: its pairs, the pairs left out, and its estimate."""
    groups: dict[str, dict[str, Any]] = {}  # by what is matched, in the order first seen
    for row in rows:
        level = str(row[WAVE]) if contrast.factor == WAVE else row["configuration"][contrast.factor]
        if level not in contrast.levels:
            continue
        matched = _matched(row, contrast.factor)
        group = groups.setdefault(
            json.dumps(matched, sort_keys=True),
            {"matched": matched, "values": {each: [] for each in contrast.levels}},
        )
        if _used(row, value, runs):
            group["values"][level].append(row[value])
    pairs, left_out = [], []
    for group in groups.values():
        missing = [level for level in contrast.levels if not group["values"][level]]
        if missing:
            left_out.append({"matched": group["matched"], "missing": missing})
            continue
        first, second = (statistics.fmean(group["values"][level]) for level in contrast.levels)
        compared = first - second if method == "difference" else first / second
        pairs.append({"matched": group["matched"], "first": first, "second": second,
                      method: compared})  # fmt: skip
    return {
        "contrast": name,
        "factor": contrast.factor,
        "levels": list(contrast.levels),
        "value": value,
        "method": method,
        **_estimate(pairs, method),
        "pairs": pairs,
        "left_out": left_out,
    }


def _matched(row: Mapping[str, Any], factor: str) -> dict[str, str]:
    """What a pair matches on: every factor but `factor`; for the wave, the whole configuration."""
    return {name: level for name, level in row["configuration"].items() if name != factor}


def _used(row: Mapping[str, Any], value: str, runs: tuple[int, int]) -> bool:
    """Whether the row's value enters the means: counted, in the run range, and present."""
    first, last = runs
    return bool(row["counted"]) and first <= row["run"] <= last and row[value] is not None


def _estimate(pairs: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    """The contrast's estimate and interval over its pairs; undefined with none."""
    if not pairs:
        found = Interval(None, None, None, 0)
    elif method == "difference":
        found = paired([pair["difference"] for pair in pairs])
    else:
        found = log_ratios([(pair["first"], pair["second"]) for pair in pairs])
    return {"estimate": found.estimate, "low": found.low, "high": found.high, "n": found.n}


def _variability(
    rows: Sequence[Mapping[str, Any]], value: str, runs: tuple[int, int]
) -> dict[str, Any]:
    """The SD of `value` pooled within configurations, over their counted runs in range."""
    by_configuration: dict[str, list[float]] = {}
    for row in rows:
        if _used(row, value, runs):
            key = json.dumps(row["configuration"], sort_keys=True)
            by_configuration.setdefault(key, []).append(row[value])
    counted = sum(len(values) for values in by_configuration.values())
    if any(len(values) > 1 for values in by_configuration.values()):
        found = pooled_sd(by_configuration)
        sd, low, high = found.estimate, found.low, found.high
    else:
        sd = low = high = None  # no configuration of two runs: nothing to pool
    return {
        "value": value,
        "sd": sd,
        "low": low,
        "high": high,
        "runs": counted,
        "configurations": len(by_configuration),
    }


def _write(path: Path, contents: Mapping[str, Any]) -> None:
    """Replace the file at `path` whole: write it beside, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.tmp")
    beside.write_bytes((json.dumps(contents, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    beside.replace(path)
