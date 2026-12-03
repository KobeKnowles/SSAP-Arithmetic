"""The paper's figures as settings, and the data each shows: what a figure shows of the
paper's numbers, and the intervals and the δ rule it applies.

A paper declares its figures in a figures file, never codes them:

    delta: 0.05
    main: {protocol: D0, utterances: U1}        # the main configuration's level of each factor
    figures:
      variations: {kind: forest, marker: operation, rows: {...}, panels: {...}, ...}
      length: {kind: lengths, panels: operation, regions: {...}, ...}

`figure_data` turns one figure, the per-run records, the curves and the problems file (what the
`records` command wrote) into plain data: every point, mean and interval the figure shows, in
the order it shows them. `evidence/drawing.py` only lays that data out. Nothing here names a
factor, a field, a level or an operation: they are the paper's settings.

**The kinds.**

- `forest`: each row is the main configuration against the configuration that differs from it
  in one factor; its pairs are the two configurations' counted runs with the same run number,
  at one level of the `marker` factor. A `difference` is main less variation with the
  t-interval over pairs; a `ratio` is main over variation, the geometric mean with the
  t-interval on the log scale. A measure of the problems file is taken over the problems both
  agents of a pair solve, read on `both_solve.final`, or on its `fallback` when fewer than two
  pairs have such a problem there, or when the comparison is at floor. One panel of a row is
  primary: `primary.panel`, or `primary.at_floor` when both configurations' means of the
  primary field lie below δ, at floor.
- `lengths`: a run's value at L is the equal-weight mean of its length pairs whose larger entry
  is L, or, where the region gives `counts`, the mean over those pairs' problems; a panel holds
  a series per run and their mean with its t-interval, by region, with further mean lines where
  the panel is `split` and the failures' parts at each L; or, with `series: configuration`, one
  mean line per configuration.
- `families`: each structural family's accuracy against its uniform-sample reference, a length
  pair weighing by the family's items there.
- `scatter`: one point per counted run, a per-run records field against another.
- `curves`: each run's validation curve, with a mark where each of its stages ended, and, with
  `stage_curves`, each named stage's own validation within that stage; its own `labels` over
  the file's, when drawn on its own.
- `strip`: each counted run's value of a per-run records field, a row per configuration and
  level of a factor.
- `combined`: several figures of the kinds above drawn as one image; its data is each part's.
  Each part is a block, in rows or columns; or, `together`, forests with the same rows are
  drawn as one forest, every part's markers in each row.
"""

import ast
import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ssapling.core import ConfigError, Problem, load_config, setting, validate_settings

from ssap_arithmetic.evaluate.uncertainty import Interval, log_ratios, paired, runs
from ssap_arithmetic.evidence.measures import families

__all__ = [
    "CombinedFigure",
    "CurvesFigure",
    "FamiliesFigure",
    "Figures",
    "ForestFigure",
    "LengthsFigure",
    "Measure",
    "ScatterFigure",
    "StripFigure",
    "check_figure",
    "drawn_panels",
    "figure_data",
    "load_figures",
    "value_at",
]

_ROUNDING = 1e-9  # far below any real rate, far above float error
_PROBLEM_MEASURES = ("efficiency", "steps", "workspace_steps", "agreement")
MAIN = "main"  # the side of a pair that is the main configuration, in `left_out`


# The settings


@dataclass(frozen=True)
class Row:
    """A forest row: the configuration that differs from the main one in `factor`, at `level`."""

    factor: str = setting(min_length=1, description="The factor the variation changes.")
    level: str = setting(min_length=1, description="The variation's level of it.")


@dataclass(frozen=True)
class Measure:
    """What a forest panel compares, and how."""

    method: Literal["difference", "ratio"] = setting(
        description="main less variation, or main over variation (on a log scale)."
    )
    field: str | None = setting(None, description="A per-run records field, one value per run.")
    problems: str | None = setting(
        None,
        description=(
            "A measure of the problems both agents of a pair solve: efficiency, steps, "
            "workspace_steps or agreement."
        ),
    )
    limits: tuple[float, float] | None = setting(
        None,
        description=(
            "The panel's x range, drawn; a mark beyond it is drawn at it, an arrowhead pointing "
            "out and an interval's end printed."
        ),
    )

    def validate(self) -> None:
        if (self.field is None) == (self.problems is None):
            raise ValueError("a measure reads one of `field` and `problems`")
        if self.problems is not None and self.problems not in _PROBLEM_MEASURES:
            raise ValueError(
                f"problems: {self.problems!r} isn't one of {', '.join(_PROBLEM_MEASURES)}"
            )


@dataclass(frozen=True)
class Primary:
    """A forest's primary measure: a panel, and the one read in its place at floor."""

    panel: str = setting(min_length=1, description="The primary panel.")
    at_floor: str | None = setting(
        None, description="The panel that is primary when the comparison is at floor."
    )


@dataclass(frozen=True)
class BothSolve:
    """Which problems a forest's problems measures are over."""

    final: str = setting(min_length=1, description="The problems table read.")
    fallback: str | None = setting(
        None, description="The table read when fewer than two pairs have a problem both solve."
    )
    group: str | None = setting(None, description="Only problems of this group. None: every one.")
    at_least: int = setting(
        1,
        ge=1,
        description="The fewest problems both must solve for their pair to count.",
    )


@dataclass(frozen=True)
class Drawn:
    """What of a forest is drawn; its data, which the report reads, holds every panel and
    extra measure whatever is drawn."""

    panels: list[str] | None = setting(
        None, description="The panels drawn, in order. None: every panel."
    )
    extra: bool = setting(True, description="Whether the extra measures are drawn.")


@dataclass(frozen=True)
class ForestFigure:
    """A forest plot over seed pairs (module docstring)."""

    kind: Literal["forest"] = setting(description="forest")
    marker: str = setting(min_length=1, description="The factor with one marker per level.")
    rows: dict[str, Row] = setting(min_length=1, description="The rows, by name, in order.")
    panels: dict[str, Measure] = setting(min_length=1, description="The panels, by name.")
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    primary: Primary | None = setting(None, description="The primary measure.")
    both_solve: BothSolve | None = setting(
        None, description="The problems a `problems` measure is over."
    )
    extra: dict[str, dict[str, dict[str, Measure]]] = setting(
        default_factory=dict,
        description="Further measures of one row in one panel: {row: {panel: {name: measure}}}.",
    )
    drawn: Drawn | None = setting(None, description="What is drawn. None: everything.")
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")
    fields: dict[str, dict[str, str]] = setting(
        default_factory=dict,
        description=(
            "Per configuration (main or a row), the per-run records field it reads in a field's "
            "place: {configuration: {field: its field}}, such as main's results on a later draw."
        ),
    )
    finals: dict[str, dict[str, str]] = setting(
        default_factory=dict,
        description=(
            "Per configuration, the problems table it reads in a final's place: "
            "{configuration: {final: its table}}; without that table, none."
        ),
    )

    def validate(self) -> None:
        problems = []
        for row, panels in self.extra.items():
            if row not in self.rows:
                problems.append(f"extra: {row!r} isn't one of the rows")
            problems += [
                f"extra: {panel!r} isn't one of the panels"
                for panel in panels
                if panel not in self.panels
            ]
        if self.primary is not None:
            for name in (self.primary.panel, self.primary.at_floor):
                if name is None:
                    continue
                if name not in self.panels:
                    problems.append(f"primary: {name!r} isn't one of the panels")
                elif self.panels[name].method != "difference" or self.panels[name].field is None:
                    problems.append(
                        f"primary: {name!r} isn't a difference of a per-run records field"
                    )
        if self.drawn is not None and self.drawn.panels is not None:
            problems += [
                f"drawn: {panel!r} isn't one of the panels"
                for panel in self.drawn.panels
                if panel not in self.panels
            ]
        measures = [*self.panels.values()]
        measures += [
            m for panels in self.extra.values() for named in panels.values() for m in named.values()
        ]
        if any(m.problems is not None for m in measures) and self.both_solve is None:
            problems.append("a `problems` measure needs `both_solve`")
        if problems:
            raise ValueError("; ".join(problems))


@dataclass(frozen=True)
class Region:
    """A region of the lengths figure: the per-run records field of its value by length pair."""

    field: str = setting(min_length=1, description="A per-run records field: {length pair: value}.")
    counts: str | None = setting(
        None,
        description=(
            "A per-run records field: {length pair: the problems its value is over}. Given, a "
            "value at L is the mean over those problems; otherwise the pairs' "
            "equal-weight mean."
        ),
    )
    fields: dict[str, str] = setting(
        default_factory=dict,
        description=(
            "series: configuration: {configuration: the per-run records field it reads instead of "
            "`field`}, such as the main configuration's results on a later round's draw."
        ),
    )


@dataclass(frozen=True)
class LengthsFigure:
    """A value against L (module docstring)."""

    kind: Literal["lengths"] = setting(description="lengths")
    panels: str = setting(min_length=1, description="The factor with one panel per level.")
    regions: dict[str, Region] = setting(min_length=1, description="The regions, in order.")
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    series: Literal["runs", "configuration"] = setting(
        "runs",
        description="A line per run with their mean, or one mean line per configuration.",
    )
    configurations: dict[str, dict[str, str]] = setting(
        default_factory=dict,
        description=(
            "series: configuration: each configuration by name, as the levels in which it "
            "differs from the main one ({} for the main configuration itself)."
        ),
    )
    split: dict[str, int] = setting(
        default_factory=dict,
        description="{panel level: i}: there, also one mean line per value of the pair's entry i.",
    )
    split_label: str | None = setting(
        None, description="What a split's value is, for the legend: 'divisor length'."
    )
    reference: str | None = setting(
        None,
        description=(
            "series: configuration: draw small multiples, a row per other configuration, this "
            "one in grey in every panel."
        ),
    )
    layout: Literal["row", "grid"] = setting(
        "row",
        description=(
            "With failures: the panels in one row, or in a 2 x 2 grid, each an accuracy axis "
            "over its failures."
        ),
    )
    failures: dict[str, dict[str, str]] = setting(
        default_factory=dict,
        description="{failure: {region: the per-run records field of its rate by length pair}}.",
    )
    bounds: tuple[float, float] | None = setting(
        None, description="The interval's ends are cut to these."
    )
    shade: tuple[int, int] | None = setting(None, description="The range of L shaded.")
    x: tuple[int, int] | None = setting(None, description="The x axis's ends.")
    x_ticks: tuple[int, ...] | None = setting(
        None,
        description=(
            "The x axis's labelled ticks, a minor tick at every other L in `x`; None: a labelled "
            "tick at every L."
        ),
    )
    y_label: str | None = setting(None, description="The y axis's label.")
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")

    def validate(self) -> None:
        problems = []
        if self.series == "configuration" and not self.configurations:
            problems.append("series: configuration needs `configurations`")
        if self.series == "configuration" and (self.split or self.failures):
            problems.append("series: configuration takes no `split` and no `failures`")
        for region, settings in self.regions.items():
            if settings.fields and self.series != "configuration":
                problems.append(f"regions.{region}.fields needs series: configuration")
            unknown = sorted(set(settings.fields) - set(self.configurations))
            if unknown and self.series == "configuration":
                problems.append(
                    f"regions.{region}.fields names {', '.join(map(repr, unknown))}, which isn't "
                    f"one of the configurations ({', '.join(self.configurations)})"
                )
        for name, fields in self.failures.items():
            missing = [region for region in self.regions if region not in fields]
            if missing:
                problems.append(f"failures: {name!r} gives no field for {', '.join(missing)}")
        if any(index not in (0, 1) for index in self.split.values()):
            problems.append("split: an entry of a length pair is 0 or 1")
        if self.reference is not None and self.reference not in self.configurations:
            problems.append(
                f"reference: {self.reference!r} isn't one of the configurations "
                f"({', '.join(self.configurations) or 'none: it needs series: configuration'})"
            )
        if self.x_ticks is not None and self.x is None:
            problems.append("x_ticks needs x: the ticks are within its ends")
        if problems:
            raise ValueError("; ".join(problems))


@dataclass(frozen=True)
class FamiliesFigure:
    """Each family's accuracy against its uniform-sample reference (module docstring)."""

    kind: Literal["families"] = setting(description="families")
    panels: str = setting(min_length=1, description="The factor with one panel per level.")
    finals: dict[str, str] = setting(
        min_length=1, description="{region: its table in the problems file}, in order."
    )
    configurations: dict[str, dict[str, str]] = setting(
        default_factory=lambda: {MAIN: {}},
        description="Each configuration by name, as the levels in which it differs from main.",
    )
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    family: str = setting("family", description="The descriptor naming a problem's family.")
    group: str = setting("group", description="The descriptor naming a problem's group.")
    uniform: str = setting("uniform", description="The group of the uniform-sample problems.")
    show: Literal["points", "heatmap"] = setting(
        "points",
        description=(
            "points: a panel per level, each family's accuracy against its reference; heatmap: "
            "one grid of each difference, a row per configuration."
        ),
    )
    limits: tuple[float, float] = setting(
        (-0.3, 0.3), description="heatmap: the differences at the diverging map's two ends."
    )
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")


@dataclass(frozen=True)
class ScatterFigure:
    """One per-run records field against another, a point per counted run."""

    kind: Literal["scatter"] = setting(description="scatter")
    x: str = setting(min_length=1, description="A per-run records field.")
    y: str = setting(min_length=1, description="A per-run records field.")
    colour: str | None = setting(None, description="A factor: one series per level.")
    panels: str | None = setting(None, description="A factor: one panel per level.")
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    log_x: bool = setting(False, description="A log x axis.")
    x_unit: float | None = setting(
        None, gt=0, description="The x tick values are written divided by it."
    )
    x_ticks: tuple[float, ...] | None = setting(
        None, description="The x axis's ticks, in the field's own values."
    )
    x_label: str | None = setting(None, description="The x axis's label.")
    y_label: str | None = setting(None, description="The y axis's label.")
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")


@dataclass(frozen=True)
class CurvesFigure:
    """Each run's validation curve, with its stages' ends marked."""

    kind: Literal["curves"] = setting(description="curves")
    y: str = setting(
        min_length=1,
        description=(
            "TEST.AGGREGATE: a validation result's name and one of its aggregates; with "
            "`stored`, FINAL.AGGREGATE of each stored parameter set."
        ),
    )
    stored: bool = setting(
        False,
        description=(
            "Read each run's stored parameter sets (stored.json) in place of its validation "
            "curve: a point per set, at its episodes."
        ),
    )
    configurations: dict[str, dict[str, str]] = setting(
        default_factory=dict,
        description=(
            "Each configuration by name, as the levels in which it differs from the main one: "
            "a panel per configuration and level of `panels` that has a run."
        ),
    )
    colour: str | None = setting(None, description="A factor: one colour per level.")
    panels: str | None = setting(None, description="A factor: one panel per level.")
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    marks: Literal["stages"] | None = setting(
        None, description="stages: a mark where each stage of the run ended."
    )
    stages: str = setting(
        "stages", description="The per-run records field holding each run's stages."
    )
    stage_curves: dict[str, str] = setting(
        default_factory=dict,
        description=(
            "A stage's unit (as `stages` names it) to the validation test drawn within "
            "that stage alone, each in its own hue and line style, at most three."
        ),
    )
    columns: int | None = setting(
        None,
        ge=1,
        description=(
            "With configurations: the panels to a row; each configuration starts a new row. "
            "None: the number of levels."
        ),
    )
    x_range: tuple[float, float] | None = setting(None, description="The x axis's ends.")
    y_range: tuple[float, float] | None = setting(None, description="The y axis's ends.")
    x_unit: float | None = setting(
        None, gt=0, description="The x tick values are written divided by it (1000: thousands)."
    )
    x_label: str | None = setting(None, description="The x axis's label.")
    y_label: str | None = setting(None, description="The y axis's label.")
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")
    labels: dict[str, str] = setting(
        default_factory=dict,
        description=(
            "This figure's own texts, by name, over the figures file's `labels` when it is "
            "drawn on its own; never in a part of a combined figure."
        ),
    )

    def validate(self) -> None:
        assessment, _, aggregate = self.y.partition(".")
        if not assessment or not aggregate:
            raise ValueError(f"y is TEST.AGGREGATE, such as validation.exact_equal; got {self.y!r}")
        if len(self.stage_curves) > 3:
            raise ValueError("stage_curves: at most three stages, one for each hue and line style")
        if self.stage_curves and self.colour is not None:
            raise ValueError("stage_curves: a segment's colour is its stage's; no `colour` beside")
        if self.stage_curves and self.stored:
            raise ValueError("stage_curves: stored parameter sets have no stages")


@dataclass(frozen=True)
class StripFigure:
    """Each counted run's value of a per-run records field, a dot per run."""

    kind: Literal["strip"] = setting(description="strip")
    fields: dict[str, str] = setting(
        min_length=1, description="{panel: the per-run records field it shows}, in order."
    )
    rows: str = setting(min_length=1, description="A factor: a row per configuration and level.")
    configurations: dict[str, dict[str, str]] = setting(
        min_length=1,
        description="Each configuration by name, as the levels in which it differs from main.",
    )
    where: dict[str, list[str]] = setting(
        default_factory=dict, description="Only these levels, by factor."
    )
    reference: float | None = setting(None, description="A vertical line at this value.")
    x_label: str | None = setting(None, description="The x axis's label.")
    x_range: tuple[float, float] | None = setting(
        None, description="The x axis's ends, in every panel."
    )
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")


Part = ForestFigure | LengthsFigure | FamiliesFigure | ScatterFigure | CurvesFigure | StripFigure


@dataclass(frozen=True)
class _CombinedSettings:
    kind: Literal["combined"] = setting(description="combined")
    parts: dict[str, dict[str, Any]] = setting(
        min_length=2, description="The figures it holds, by name, in order: any kind but combined."
    )
    arrange: Literal["rows", "columns", "together"] = setting(
        "rows",
        description=(
            "The parts' blocks stacked in rows, or side by side in columns; or, forests with the "
            "same rows, drawn together as one forest."
        ),
    )
    widths: tuple[float, ...] | None = setting(
        None,
        description=(
            "In columns: the blocks' widths, relative to each other, one per part; None: equal."
        ),
    )
    size: tuple[float, float] | None = setting(
        None, description="[width, height] in inches; None: the style's 6.05 x 3.0."
    )
    title: str | None = setting(None, description="The figure's title.")

    def validate(self) -> None:
        if self.widths is None:
            return
        problems = []
        if self.arrange != "columns":
            problems.append("widths are for columns: the blocks side by side")
        if len(self.widths) != len(self.parts):
            problems.append(f"widths: one width per part ({len(self.parts)})")
        if any(width <= 0 for width in self.widths):
            problems.append("widths: each width above 0")
        if problems:
            raise ValueError("; ".join(problems))


@dataclass(frozen=True)
class CombinedFigure:
    """Several figures drawn as one image: each part's panels a block of it, or, `together`,
    forests drawn as one."""

    parts: dict[str, Part]
    arrange: Literal["rows", "columns", "together"] = "rows"
    size: tuple[float, float] | None = None
    title: str | None = None
    widths: tuple[float, ...] | None = None
    kind: Literal["combined"] = "combined"


Figure = Part | CombinedFigure
_KINDS: dict[str, type] = {
    "forest": ForestFigure,
    "lengths": LengthsFigure,
    "families": FamiliesFigure,
    "scatter": ScatterFigure,
    "curves": CurvesFigure,
    "strip": StripFigure,
}


@dataclass(frozen=True)
class Figures:
    """A paper's figures file, loaded."""

    delta: float
    main: dict[str, str]
    figures: dict[str, Figure]
    labels: dict[str, str] = field(default_factory=dict)  # every text a figure shows


@dataclass(frozen=True)
class _File:
    delta: float = setting(gt=0, description="The paper's δ.")
    main: dict[str, str] = setting(description="The main configuration's level of each factor.")
    figures: dict[str, dict[str, Any]] = setting(
        min_length=1, description="Each figure by name, its files' name."
    )
    labels: dict[str, str] = setting(
        default_factory=dict,
        description="Every text a figure shows, by the name the settings or data give.",
    )


def load_figures(path: str | Path) -> Figures:
    """The figures in the YAML or JSON file at `path`.

    Raises:
        ConfigError: The file or a figure is malformed (an unknown kind among the problems); it
            names every problem of every figure.
    """
    file = validate_settings(_File, load_config(Path(path)))
    figures: dict[str, Figure] = {}
    problems: list[Problem] = []
    for name, given in file.figures.items():
        found = _figure(f"figures.{name}", given, problems)
        if found is not None:
            figures[name] = found
    if problems:
        raise ConfigError("the figures file", problems)
    return Figures(file.delta, dict(file.main), figures, dict(file.labels))


def _part(
    where: str, given: Mapping[str, Any], problems: list[Problem], *, inner: bool = False
) -> Part | None:
    """One figure of a kind but combined, its problems added to `problems`; `inner`: a part of
    a combined figure."""
    kind = given.get("kind")
    if kind not in _KINDS:
        message = f"{kind!r} isn't one of {', '.join([*_KINDS, 'combined'])}"
        if inner:
            message = f"{kind!r} isn't one of {', '.join(_KINDS)}"
            if kind == "combined":
                message = "a part of a combined figure can't be combined"
        problems.append(Problem(f"{where}.kind", message))
        return None
    try:
        made: Part = validate_settings(_KINDS[kind], given)
    except ConfigError as error:
        problems += [
            Problem(f"{where}.{found.path}".rstrip("."), found.message) for found in error.problems
        ]
        return None
    if inner and isinstance(made, CurvesFigure) and made.labels:
        problems.append(
            Problem(f"{where}.labels", "a part is drawn with the figures file's labels")
        )
        return None
    return made


def _figure(where: str, given: Mapping[str, Any], problems: list[Problem]) -> Figure | None:
    """One figure of the file: a combined one with each of its parts, or any other kind."""
    if given.get("kind") != "combined":
        return _part(where, given, problems)
    try:
        settings = validate_settings(_CombinedSettings, given)
    except ConfigError as error:
        problems += [
            Problem(f"{where}.{found.path}".rstrip("."), found.message) for found in error.problems
        ]
        return None
    parts = {
        name: _part(f"{where}.parts.{name}", part, problems, inner=True)
        for name, part in settings.parts.items()
    }
    if any(part is None for part in parts.values()):
        return None
    if settings.arrange == "together":
        found = _together_problems(parts)
        problems += [Problem(where, message) for message in found]
        if found:
            return None
    return CombinedFigure(
        parts={name: part for name, part in parts.items() if part is not None},
        arrange=settings.arrange,
        size=settings.size,
        title=settings.title,
        widths=settings.widths,
    )


def drawn_panels(figure: ForestFigure) -> list[str]:
    """The panels a forest draws, in order; none given, or none listed, every one."""
    if figure.drawn is not None and figure.drawn.panels:
        return list(figure.drawn.panels)
    return list(figure.panels)


def _together_problems(parts: Mapping[str, Part | None]) -> list[str]:
    """Why these parts can't be drawn together as one forest; none if they can."""
    forests: dict[str, ForestFigure] = {}
    problems = []
    for name, part in parts.items():
        if isinstance(part, ForestFigure):
            forests[name] = part
        else:
            problems.append(f"part {name!r} isn't a forest: only forests are drawn together")
    if problems:
        return problems
    first = next(iter(forests.values()))
    if any(list(f.rows.items()) != list(first.rows.items()) for f in forests.values()):
        problems.append("the parts' rows differ: forests drawn together share their rows")
    if any(f.marker != first.marker for f in forests.values()):
        problems.append("the parts' markers differ: forests drawn together share their marker")
        return problems
    seen: set[str] = set()
    for name, forest in forests.items():
        if first.marker not in forest.where:
            problems.append(f"part {name!r} has no `where` on its marker ({first.marker})")
            continue
        problems += [f"{level!r} is in two parts" for level in forest.where[first.marker]
                     if level in seen]  # fmt: skip
        seen.update(forest.where[first.marker])

    def extra(forest: ForestFigure) -> tuple[Any, bool]:
        return forest.extra, forest.drawn is None or forest.drawn.extra

    if any(extra(f) != extra(first) for f in forests.values()):
        problems.append("the parts' extra measures differ, or whether they are drawn")
    every = {panel for forest in forests.values() for panel in drawn_panels(forest)}
    if not any(set(drawn_panels(forest)) == every for forest in forests.values()):
        problems.append(f"no part draws every panel the parts draw ({', '.join(sorted(every))})")
    for panel in sorted(every):
        measures = [f.panels[panel] for f in forests.values() if panel in drawn_panels(f)]
        if any(measure != measures[0] for measure in measures):
            problems.append(f"panel {panel!r} differs between the parts that draw it")
    return problems


def check_figure(
    name: str,
    figure: Figure,
    file: Figures,
    per_run: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
    *,
    problems: bool,
) -> None:
    """Refuse a figure the design, the per-run records and the analysis can't give; `problems`
    says whether the analysis has a problems file.

    Raises:
        ValueError: Naming the figure and every problem: a factor or level the design lacks, a
            field the per-run records lack, a main configuration short of a factor, a row at the
            main configuration's own level, a figure that reads problems the analysis doesn't
            keep.
    """
    if isinstance(figure, CombinedFigure):
        for part_name, part in figure.parts.items():
            check_figure(f"{name}.{part_name}", part, file, per_run, factors, problems=problems)
        return
    found: list[str] = []
    columns = per_run["columns"]

    def factor(named: str | None) -> bool:
        if named is not None and named not in factors:
            found.append(f"{named!r} is not a factor of the design ({', '.join(factors)})")
            return False
        return named is not None

    def level(named: str, value: str) -> None:
        if value not in factors[named]:
            found.append(f"{named} has no level {value!r}")

    def field(named: str | None) -> None:
        if named is not None and named not in columns:
            found.append(f"{named!r} is not a field of the per-run records")

    def levels(given: Mapping[str, str]) -> None:
        for named, value in given.items():
            if factor(named):
                level(named, value)

    for named, values in figure.where.items():
        if factor(named):
            for value in values:
                level(named, value)
    levels(file.main)
    free = {
        getattr(figure, attribute, None)
        for attribute in ("marker", "panels", "rows")
        if isinstance(getattr(figure, attribute, None), str)
    }
    needs_main = not isinstance(figure, ScatterFigure | CurvesFigure)
    if needs_main:
        for named in factors:
            if named not in file.main and named not in free:
                found.append(f"main gives no level of {named}")
    reads_problems = isinstance(figure, FamiliesFigure)
    if isinstance(figure, ForestFigure):
        factor(figure.marker)
        for row_name, row in figure.rows.items():
            if factor(row.factor):
                level(row.factor, row.level)
                if file.main.get(row.factor) == row.level:
                    found.append(f"row {row_name!r} is the main configuration's own level")
        measures = [*figure.panels.values()]
        measures += [
            m for by in figure.extra.values() for named_ in by.values() for m in named_.values()
        ]
        for measure in measures:
            field(measure.field)
            reads_problems = reads_problems or measure.problems is not None
    elif isinstance(figure, LengthsFigure):
        factor(figure.panels)
        for region in figure.regions.values():
            field(region.field)
            field(region.counts)
            for named in region.fields.values():
                field(named)
        for fields in figure.failures.values():
            for named in fields.values():
                field(named)
        for given in figure.configurations.values():
            levels(given)
        if figure.panels in factors:
            for value in figure.split:
                level(figure.panels, value)
    elif isinstance(figure, FamiliesFigure):
        factor(figure.panels)
        for given in figure.configurations.values():
            levels(given)
    elif isinstance(figure, ScatterFigure):
        field(figure.x)
        field(figure.y)
        factor(figure.colour)
        factor(figure.panels)
    elif isinstance(figure, StripFigure):
        factor(figure.rows)
        for named in figure.fields.values():
            field(named)
        for given in figure.configurations.values():
            levels(given)
    else:
        factor(figure.colour)
        factor(figure.panels)
        if figure.marks is not None or figure.stage_curves:
            field(figure.stages)
    if reads_problems and not problems:
        found.append("it reads the problems file, and the analysis declares no `problems`")
    if found:
        raise ValueError(f"figure {name!r}: " + "; ".join(dict.fromkeys(found)))


def figure_data(
    figure: Figure,
    file: Figures,
    per_run: Mapping[str, Any],
    curves: Mapping[str, Any],
    problems: Mapping[str, Any] | None,
    factors: Mapping[str, Sequence[str]],
    *,
    stored: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What the figure shows (module docstring), as plain data in the shape
    `evidence/drawing.py` reads for its kind. `problems` is the problems file, or None when the
    analysis keeps none; `stored` the stored sets' file, or None.

    Raises:
        ValueError: A ratio of a value that isn't positive; failure rates above the failures; a
            problems table with targeted problems but no `families` descriptor; a value at or
            below zero on a log axis. Each names where.
    """
    if isinstance(figure, CombinedFigure):  # each part's data, in order
        return {
            "parts": [
                {
                    "name": name,
                    "data": figure_data(
                        part, file, per_run, curves, problems, factors, stored=stored
                    ),
                }
                for name, part in figure.parts.items()
            ]
        }
    tables = {} if problems is None else problems["runs"]
    if isinstance(figure, ForestFigure):
        return _forest(figure, file, per_run, tables, factors)
    if isinstance(figure, LengthsFigure):
        return _lengths(figure, file, per_run, factors)
    if isinstance(figure, FamiliesFigure):
        return _families(figure, file, per_run, tables, factors)
    if isinstance(figure, ScatterFigure):
        return _scatter(figure, per_run, factors)
    if isinstance(figure, StripFigure):
        return _strip(figure, file, per_run, factors)
    return _curves(figure, file, per_run, curves, stored or {"runs": {}}, factors)


# Shared


def _within(where: Mapping[str, Sequence[str]], configuration: Mapping[str, str]) -> bool:
    return all(configuration.get(factor) in allowed for factor, allowed in where.items())


def _levels(
    factor: str, where: Mapping[str, Sequence[str]], factors: Mapping[str, Sequence[str]]
) -> list[str]:
    """The factor's levels in the design's order, as `where` allows them."""
    return [level for level in factors[factor] if level in where.get(factor, factors[factor])]


def _matching(
    per_run: Mapping[str, Any], levels: Mapping[str, str], where: Mapping[str, Sequence[str]]
) -> list[Mapping[str, Any]]:
    """The per-run records' rows of the configuration with these levels, within `where`, in run
    order."""
    found = [
        row
        for row in per_run["rows"]
        if all(row["configuration"].get(factor) == level for factor, level in levels.items())
        and _within(where, row["configuration"])
    ]
    return sorted(found, key=lambda row: row["run"])


def _counted(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row["counted"]]


def _estimate(found: Interval) -> dict[str, Any]:
    return {"estimate": found.estimate, "low": found.low, "high": found.high, "n": found.n}


_NONE = {"estimate": None, "low": None, "high": None, "n": 0}


# The forest


def _forest(
    figure: ForestFigure,
    file: Figures,
    per_run: Mapping[str, Any],
    tables: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    entries = []
    for row_name, row in figure.rows.items():
        for marker in _levels(figure.marker, figure.where, factors):
            main = {**file.main, figure.marker: marker}
            variation = {**main, row.factor: row.level}
            mains = _remapped(_matching(per_run, main, figure.where), figure.fields.get(MAIN))
            others = _remapped(
                _matching(per_run, variation, figure.where), figure.fields.get(row_name)
            )
            here = _retabled(tables, mains, figure.finals.get(MAIN))
            here = _retabled(here, others, figure.finals.get(row_name))
            pairs, left_out = _pairs(mains, others, row_name)
            floor = _at_floor(figure, file.delta, mains, others)
            read_on = _read_on(figure.both_solve, pairs, here, floor)
            primary = _primary(figure, floor)
            made = []
            for panel, measure in figure.panels.items():
                made.append((panel, panel, measure))
                extra = figure.extra.get(row_name, {}).get(panel, {})
                made += [(panel, name, further) for name, further in extra.items()]
            found = [
                {
                    "row": row_name,
                    "marker": marker,
                    "panel": panel,
                    "measure": name,
                    "primary": name == panel == primary,
                    **_entry(measure, pairs, left_out, figure.both_solve, read_on, here, row_name),
                }
                for panel, name, measure in made
            ]
            entries += found
    return {"rows": entries}


def _pairs(
    mains: Sequence[Mapping[str, Any]], others: Sequence[Mapping[str, Any]], variation: str
) -> tuple[list[tuple[int, Mapping[str, Any], Mapping[str, Any]]], list[dict[str, Any]]]:
    """The seed pairs: for each run number the variation has a row for, its counted run and the
    main configuration's; and the runs left out for want of a counted side, naming it."""
    main_of = {row["run"]: row for row in _counted(mains)}
    other_of = {row["run"]: row for row in _counted(others)}
    pairs, left_out = [], []
    for run in sorted({row["run"] for row in others}):
        missing = [
            side for side, held in ((MAIN, main_of), (variation, other_of)) if run not in held
        ]
        if missing:
            left_out.append({"run": run, "missing": ", ".join(missing)})
        else:
            pairs.append((run, main_of[run], other_of[run]))
    return pairs, left_out


def _remapped(
    rows: Sequence[Mapping[str, Any]], fields: Mapping[str, str] | None
) -> list[Mapping[str, Any]]:
    """A configuration's per-run records rows with each of its `fields` read in its field's
    place."""
    if not fields:
        return list(rows)
    return [{**row, **{field: row.get(own) for field, own in fields.items()}} for row in rows]


def _retabled(
    tables: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], finals: Mapping[str, str] | None
) -> Mapping[str, Any]:
    """The problems tables with each of the rows' runs reading its `finals` in each final's
    place, and none where its run lacks that table."""
    if not finals:
        return tables
    found = dict(tables)
    for row in rows:
        own = tables.get(row["id"], {})
        kept = {name: table for name, table in own.items() if name not in finals}
        found[row["id"]] = {
            **kept,
            **{final: own[table] for final, table in finals.items() if table in own},
        }
    return found


def _table(
    tables: Mapping[str, Any], row: Mapping[str, Any], final: str
) -> Mapping[str, Any] | None:
    held: Mapping[str, Any] | None = tables.get(row["id"], {}).get(final)
    return held


def _solved(table: Mapping[str, Any], group: str | None) -> dict[str, int]:
    """Each solved problem's place in the table, by id: those with `exact` 1, of `group`."""
    groups = table["descriptors"].get("group") if group is not None else None
    return {
        identity: index
        for index, identity in enumerate(table["ids"])
        if table["measurements"]["exact"][index] == 1 and (groups is None or groups[index] == group)
    }


def _shared(
    both: BothSolve, tables: Mapping[str, Any], first: Mapping[str, Any], second: Mapping[str, Any],
    final: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any], list[tuple[int, int]]] | None:  # fmt: skip
    """The two runs' tables of `final` and, for each problem both solve, its place in each;
    None when either has no table."""
    one, two = _table(tables, first, final), _table(tables, second, final)
    if one is None or two is None:
        return None
    here, there = _solved(one, both.group), _solved(two, both.group)
    return (
        one,
        two,
        [(index, there[identity]) for identity, index in here.items() if identity in there],
    )


def _read_on(
    both: BothSolve | None,
    pairs: Sequence[tuple[int, Mapping[str, Any], Mapping[str, Any]]],
    tables: Mapping[str, Any],
    floor: bool,
) -> str | None:
    """The table a row and marker's problems measures read: the fallback at floor,
    or when fewer than two pairs share enough solved problems on the final."""
    if both is None:
        return None
    if both.fallback is None:
        return both.final
    if floor:
        return both.fallback
    enough = 0  # pairs sharing at least `at_least` solved problems
    for _, first, second in pairs:
        shared = _shared(both, tables, first, second, both.final)
        enough += shared is not None and len(shared[2]) >= both.at_least
    return both.final if enough >= 2 else both.fallback


def _problem_value(table: Mapping[str, Any], places: Sequence[int], measure: str) -> float:
    held = table["measurements"]
    if measure == "efficiency":
        values = [held["efficiency_if_correct"][place] for place in places]
    elif measure == "agreement":  # the problems are solved, so each has its agreement
        values = [held["agreement_if_correct"][place] for place in places]
    elif measure == "steps":
        values = [held["steps"][place] for place in places]
    else:
        values = [held["steps"][place] - held["steps_noop"][place] for place in places]
    return statistics.fmean(values)


def _entry(
    measure: Measure,
    pairs: Sequence[tuple[int, Mapping[str, Any], Mapping[str, Any]]],
    left_out: Sequence[Mapping[str, Any]],
    both: BothSolve | None,
    read_on: str | None,
    tables: Mapping[str, Any],
    variation: str,
) -> dict[str, Any]:
    """One measure of one row and marker: its pairs' values, those left out, and the
    estimate."""
    kept, out = [], [dict(item) for item in left_out]
    for run, first, second in pairs:
        count: dict[str, int] = {}  # a problems measure's pair: the problems both solve
        if measure.field is not None:
            sides = (first[measure.field], second[measure.field])
            missing = [
                side for side, value in zip((MAIN, variation), sides, strict=True) if value is None
            ]
            if missing:
                out.append({"run": run, "missing": ", ".join(missing)})
                continue
        else:
            assert both is not None
            assert read_on is not None
            assert measure.problems is not None
            shared = _shared(both, tables, first, second, read_on)
            count = {"shared": 0 if shared is None else len(shared[2])}
            if count["shared"] < both.at_least:
                few = both.at_least
                lacks = "a problem both solve" if few == 1 else f"{few} problems both solve"
                out.append({"run": run, "missing": lacks, **count})
                continue
            assert shared is not None
            one, two, places = shared
            sides = (
                _problem_value(one, [here for here, _ in places], measure.problems),
                _problem_value(two, [there for _, there in places], measure.problems),
            )
        if measure.method == "ratio" and min(sides) <= 0:
            raise ValueError(
                f"run {run} of {variation}: a ratio needs positive values, and has {sides}"
            )
        value = sides[0] - sides[1] if measure.method == "difference" else sides[0] / sides[1]
        kept.append({"run": run, "first": sides[0], "second": sides[1], "value": value, **count})
    out.sort(key=lambda item: item["run"])
    if not kept:
        estimate = dict(_NONE)
    elif measure.method == "difference":
        estimate = _estimate(paired([pair["value"] for pair in kept]))
    else:
        estimate = _estimate(log_ratios([(pair["first"], pair["second"]) for pair in kept]))
    return {
        "read_on": read_on if measure.problems is not None else None,
        "pairs": kept,
        "left_out": out,
        **estimate,
    }


def _at_floor(
    figure: ForestFigure,
    delta: float,
    mains: Sequence[Mapping[str, Any]],
    others: Sequence[Mapping[str, Any]],
) -> bool:
    """Whether the row and marker's comparison is at floor: the figure has a panel to read in
    the primary's place there, and each configuration's mean of the primary field, over all its
    counted runs with a value, lies below δ."""
    if figure.primary is None or figure.primary.at_floor is None:
        return False
    field = figure.panels[figure.primary.panel].field
    assert field is not None  # ForestFigure.validate: the primary panel reads a records field
    means = []
    for rows in (mains, others):
        values = [row[field] for row in _counted(rows) if row[field] is not None]
        means.append(statistics.fmean(values) if values else None)
    return all(mean is not None and mean < delta for mean in means)


def _primary(figure: ForestFigure, floor: bool) -> str | None:
    """The row and marker's primary panel: `at_floor`'s at floor, else `panel`'s."""
    if figure.primary is None:
        return None
    return figure.primary.at_floor if floor else figure.primary.panel


# Lengths


def value_at(
    by_pair: Mapping[str, float | None] | None,
    keep: Callable[[tuple[int, ...]], bool] = lambda pair: True,
    *,
    counts: Mapping[str, int | None] | None = None,
) -> dict[int, float]:
    """A run's value at each L: the mean of its length pairs whose larger entry is L, each
    weighing the same; a pair without a value is left out, and so is an L with none. `keep`
    takes only some pairs (a split's). Given `counts`, the problems each pair's value is over,
    the mean is over those problems instead, each pair weighing by its count; a pair with none
    is left out too."""
    held: dict[int, list[tuple[float, float]]] = {}
    for key, value in (by_pair or {}).items():
        pair = tuple(ast.literal_eval(key))
        weight = 1 if counts is None else (counts.get(key) or 0)
        if value is not None and weight > 0 and keep(pair):
            held.setdefault(max(pair), []).append((value, weight))
    return {
        length: math.fsum(value * weight for value, weight in found)
        / math.fsum(weight for _, weight in found)
        for length, found in sorted(held.items())
    }


def _region_at(
    row: Mapping[str, Any],
    region: Region,
    keep: Callable[[tuple[int, ...]], bool] = lambda pair: True,
    configuration: str | None = None,
) -> dict[int, float]:
    """A run's value at each L of one region, from the region's field for `configuration` if it
    names one."""
    counts = None if region.counts is None else (row[region.counts] or {})
    return value_at(row[region.fields.get(configuration or "", region.field)], keep, counts=counts)


def _mean_points(
    figure: LengthsFigure,
    rows: Sequence[Mapping[str, Any]],
    keep: Callable[[tuple[int, ...]], bool] = lambda pair: True,
    configuration: str | None = None,
) -> list[dict[str, Any]]:
    """The mean over `rows` at each L of each region, with its t-interval; a configuration's
    rows read the field its region names for it."""
    points = []
    for region, settings in figure.regions.items():
        at: dict[int, list[float]] = {}
        for row in rows:
            for length, value in _region_at(row, settings, keep, configuration).items():
                at.setdefault(length, []).append(value)
        for length, values in sorted(at.items()):
            interval = runs(values).interval
            low, high = interval.low, interval.high
            if figure.bounds is not None and low is not None and high is not None:
                low, high = max(low, figure.bounds[0]), min(high, figure.bounds[1])
            points.append({"x": length, "y": interval.estimate, "low": low, "high": high,
                           "region": region, "n": len(values)})  # fmt: skip
    return points


def _lengths(
    figure: LengthsFigure,
    file: Figures,
    per_run: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    panels = []
    for level in _levels(figure.panels, figure.where, factors):
        base = {**file.main, figure.panels: level}
        series: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        if figure.series == "configuration":
            for name, changed in figure.configurations.items():
                rows = _counted(_matching(per_run, {**base, **changed}, figure.where))
                points = _mean_points(figure, rows, configuration=name)
                if points:
                    series.append({"label": name, "kind": "mean", "points": points})
        else:
            rows = _counted(_matching(per_run, base, figure.where))
            for row in rows:
                points = [
                    {"x": length, "y": value, "low": None, "high": None, "region": region, "n": 1}
                    for region, settings in figure.regions.items()
                    for length, value in _region_at(row, settings).items()
                ]
                if points:
                    series.append({"label": f"run {row['run']}", "kind": "run", "points": points})
            mean = _mean_points(figure, rows)
            if mean:
                series.append({"label": "mean", "kind": "mean", "points": mean})
            if level in figure.split:
                series += _split(figure, rows, figure.split[level])
            failures = _failures(figure, rows, mean, level)
        panels.append({"title": level, "shade": figure.shade and list(figure.shade),
                       "series": series, "failures": failures})  # fmt: skip
    return {"x": figure.x and list(figure.x), "panels": panels}


def _split(
    figure: LengthsFigure, rows: Sequence[Mapping[str, Any]], index: int
) -> list[dict[str, Any]]:
    """One mean series per value of entry `index` of the rows' length pairs."""
    values = sorted(
        {
            tuple(ast.literal_eval(key))[index]
            for row in rows
            for settings in figure.regions.values()
            for key in row[settings.field] or {}
        }
    )
    found = []
    for value in values:
        points = _mean_points(figure, rows, _entry_is(index, value))
        if points:
            found.append({"label": str(value), "kind": "split", "points": points})
    return found


def _entry_is(index: int, value: int) -> Callable[[tuple[int, ...]], bool]:
    return lambda pair: pair[index] == value


def _failures(
    figure: LengthsFigure,
    rows: Sequence[Mapping[str, Any]],
    mean: Sequence[Mapping[str, Any]],
    level: str,
) -> list[dict[str, Any]]:
    """Each failure's mean rate at each L of each region, and `incorrect`, what is left of the
    failures."""
    if not figure.failures:
        return []
    found = []
    for point in mean:
        parts: dict[str, float] = {}
        for name, fields in figure.failures.items():
            rates = [value_at(row[fields[point["region"]]]).get(point["x"]) for row in rows]
            held = [rate for rate in rates if rate is not None]
            parts[name] = statistics.fmean(held) if held else 0.0
        incorrect = 1 - point["y"] - sum(parts.values())
        if incorrect < -_ROUNDING:
            raise ValueError(
                f"panel {level}, {point['region']}, L = {point['x']}: the named failures "
                f"({parts}) are more than the failures there (1 - {point['y']}); they must be "
                "disjoint parts of them"
            )
        parts["incorrect"] = max(incorrect, 0.0)
        found.append({"x": point["x"], "region": point["region"], "parts": parts})
    return found


# Families


def _family_values(figure: FamiliesFigure, table: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each family's accuracy and its reference in one run's table, in the order the families
    are first met: `measures.families`, the reference being the family's complement, with the
    figure's descriptor names."""
    return families(table, uniform=figure.uniform, group=figure.group, family=figure.family)


def _families(
    figure: FamiliesFigure,
    file: Figures,
    per_run: Mapping[str, Any],
    tables: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    panels = []
    for level in _levels(figure.panels, figure.where, factors):
        base = {**file.main, figure.panels: level}
        rows = []
        for region, final in figure.finals.items():
            held: dict[str, dict[str, list[tuple[float, float]]]] = {}  # family, configuration
            dropped: dict[str, dict[str, set[tuple[int, ...]]]] = {}
            for name, changed in figure.configurations.items():
                for row in _counted(_matching(per_run, {**base, **changed}, figure.where)):
                    table = _table(tables, row, final)
                    if table is None:
                        continue
                    for family, values in _family_values(figure, table).items():
                        held.setdefault(family, {}).setdefault(name, [])
                        lost = dropped.setdefault(family, {}).setdefault(name, set())
                        lost.update(tuple(pair) for pair in values["dropped"])
                        if values["accuracy"] is not None:  # nothing left to compare: left out
                            held[family][name].append((values["accuracy"], values["reference"]))
            for family, by_configuration in held.items():
                for name in figure.configurations:
                    found = by_configuration.get(name)
                    if not found:
                        continue
                    rows.append(
                        {
                            "family": family,
                            "region": region,
                            "configuration": name,
                            "accuracy": statistics.fmean(a for a, _ in found),
                            "reference": statistics.fmean(r for _, r in found),
                            "difference": _estimate(paired([a - r for a, r in found])),
                            "dropped": sorted(dropped[family][name]),
                        }
                    )
        panels.append({"title": level, "rows": rows})
    return {"panels": panels}


# Scatter and curves


def _grouped(
    figure: ScatterFigure | CurvesFigure, factors: Mapping[str, Sequence[str]]
) -> tuple[list[str | None], list[str | None]]:
    """The panels' and the series' levels, in the design's order; [None] without the factor."""
    panels: list[str | None] = [None]
    colours: list[str | None] = [None]
    if figure.panels is not None:
        panels = [*_levels(figure.panels, figure.where, factors)]
    if figure.colour is not None:
        colours = [*_levels(figure.colour, figure.where, factors)]
    return panels, colours


def _scatter(
    figure: ScatterFigure, per_run: Mapping[str, Any], factors: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    panel_levels, colours = _grouped(figure, factors)
    rows = [
        row
        for row in sorted(per_run["rows"], key=lambda row: row["run"])
        if row["counted"]
        and _within(figure.where, row["configuration"])
        and row[figure.x] is not None
        and row[figure.y] is not None
    ]
    if figure.log_x:
        for row in rows:
            if row[figure.x] <= 0:
                raise ValueError(
                    f"run {row['run']} ({row['id']}) has {figure.x} {row[figure.x]}, which a "
                    "log axis can't show"
                )
    panels = []
    for panel in panel_levels:
        series = []
        for colour in colours:
            points = [
                {"x": row[figure.x], "y": row[figure.y], "run": row["run"]}
                for row in rows
                if (figure.panels is None or row["configuration"][figure.panels] == panel)
                and (figure.colour is None or row["configuration"][figure.colour] == colour)
            ]
            if points:
                series.append({"label": colour, "points": points})
        panels.append({"title": panel, "series": series})
    return {"log_x": figure.log_x, "panels": panels}


def _curve_points(
    figure: CurvesFigure, run: Mapping[str, Any], stored: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """A run's points, by x: its validation curve's, or its stored sets'."""
    assessment, _, aggregate = figure.y.partition(".")
    if figure.stored:
        found = [
            {"x": held["episodes"], "y": held["results"][assessment][aggregate]["value"]}
            for held in stored["runs"].get(run["id"], [])
            if held["results"].get(assessment, {}).get(aggregate, {}).get("value") is not None
        ]
    else:
        found = [
            {"x": point["episodes"], "y": point["aggregates"][aggregate]}
            for point in run["points"]
            if point["assessment"] == assessment
            and point["episodes"] is not None
            and point["aggregates"].get(aggregate) is not None
        ]
    return sorted(found, key=lambda point: point["x"])


def _segments(
    figure: CurvesFigure, run: Mapping[str, Any], spans: Mapping[str, tuple[int, int]]
) -> list[dict[str, Any]]:
    """Each unit of `stage_curves` the run has, in its order, with its validation's points
    within the unit's own span, start < episodes <= end, as the search's `stage_values` splits a
    curve; a unit with no such point has none."""
    _, _, aggregate = figure.y.partition(".")
    found: list[dict[str, Any]] = []
    for unit, assessment in figure.stage_curves.items():
        if unit not in spans:
            continue
        start, end = spans[unit]
        points: list[dict[str, Any]] = [
            {"x": point["episodes"], "y": point["aggregates"][aggregate]}
            for point in run["points"]
            if point["assessment"] == assessment
            and point["episodes"] is not None
            and point["aggregates"].get(aggregate) is not None
            and start < point["episodes"] <= end
        ]
        if points:
            found.append({"unit": unit, "points": sorted(points, key=lambda point: point["x"])})
    return found


def _curves(
    figure: CurvesFigure,
    file: Figures,
    per_run: Mapping[str, Any],
    curves: Mapping[str, Any],
    stored: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    panel_levels, _ = _grouped(figure, factors)
    stages = {row["id"]: row.get(figure.stages) for row in per_run["rows"]}
    order = [figure.colour] if figure.colour is not None else []
    order += [factor for factor in factors if factor != figure.colour]

    def rank(run: Mapping[str, Any]) -> tuple[int, ...]:
        levels = run["configuration"]
        return (*(list(factors[factor]).index(levels[factor]) for factor in order), run["run"])

    made = []
    for run in sorted(curves["runs"], key=rank):
        levels = run["configuration"]
        if not _within(figure.where, levels):
            continue
        points = _curve_points(figure, run, stored)
        marks, spans, start = [], {}, 0
        for stage in stages.get(run["id"]) or []:
            end = start + stage["trained"]
            spans[stage["unit"]] = (start, end)
            if figure.marks is not None:
                marks.append({"x": end, "unit": stage["unit"], "reason": stage["reason"]})
            start = end
        segments = _segments(figure, run, spans)
        if not points and not segments:  # a run stopped early still shows its stages
            continue
        label = levels[figure.colour] if figure.colour is not None else None
        one: dict[str, Any] = {"id": run["id"], "label": label, "run": run["run"],
                               "points": points, "marks": marks}  # fmt: skip
        if figure.stage_curves:
            one["segments"] = segments
        made.append((levels, one))
    if figure.configurations:  # a panel per configuration and level with a run
        by_configuration = []
        for name, changed in figure.configurations.items():
            for panel in panel_levels:
                wanted = {**file.main, **changed}
                if figure.panels is not None and panel is not None:
                    wanted[figure.panels] = panel
                series = [
                    one
                    for levels, one in made
                    if all(levels.get(factor) == level for factor, level in wanted.items())
                ]
                if series:
                    title = name if panel is None else f"{name}, {panel}"
                    by_configuration.append(
                        {"title": title, "configuration": name, "level": panel, "series": series}
                    )
        return {"panels": by_configuration}
    panels = [
        {
            "title": panel,
            "series": [
                series
                for levels, series in made
                if figure.panels is None or levels[figure.panels] == panel
            ],
        }
        for panel in panel_levels
    ]
    return {"panels": panels}


# The strip


def _strip(
    figure: StripFigure,
    file: Figures,
    per_run: Mapping[str, Any],
    factors: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Per panel, a row per configuration (in the declared order) and level of `rows` (in the
    design's) that has counted runs with a value, each holding those values with their
    run numbers, in run order."""
    panels = []
    for title, named in figure.fields.items():
        rows = []
        for name, changed in figure.configurations.items():
            for level in _levels(figure.rows, figure.where, factors):
                levels = {**file.main, **changed, figure.rows: level}
                values = [
                    {"run": row["run"], "value": row[named]}
                    for row in _counted(_matching(per_run, levels, figure.where))
                    if row[named] is not None
                ]
                if values:
                    rows.append({"configuration": name, "level": level, "values": values})
        panels.append({"title": title, "rows": rows})
    return {"reference": figure.reference, "panels": panels}
