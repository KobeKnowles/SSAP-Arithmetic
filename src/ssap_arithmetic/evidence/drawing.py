"""Drawing the paper's figures: each kind's data, as `evidence.figures.figure_data` gives it,
laid out with matplotlib, imported only here. A drawing shows what the data holds and makes no
choice the data doesn't: which points, means, intervals, marks and order are all the data's.

Every figure is drawn inside the shared style (`evidence/style.py`), at its declared `size`,
and every text it shows is looked up in the figures file's `labels` by the name the settings or
the data give: `drawn` raises `MissingLabelsError`, naming each name the labels lack, once the
figure is laid out. Fixed texts have generic names: `L`, `difference`,
`ratio`, `failures`, `mean`, `training problems`, `accuracy`.

Every drawn mark carries a group id (`Artist.get_gid`), so what a figure shows can be counted:

- `forest`: `pair` (one faint point per seed pair), `interval` (the bar from low to high),
  `estimate` (the mean; filled when it is the row's primary measure, hollow otherwise),
  `reference` (the line of no effect: 0 for a difference, 1 for a ratio, which is on a log axis);
- `lengths`: `shade` (the declared range), `run` (a thin line per run and region),
  `mean` and `band` (the mean and its interval, per region; in small multiples, the reference's
  and the row's), `split` (a dashed mean line per split value and region), `failure:<name>`
  (the stacked bars below the panel);
- `families`: `accuracy` and `reference`, a point each per family, region and configuration;
  as a heatmap, `value` (a cell's printed difference, bold where its interval reaches -delta)
  and `region` (a region's label over its columns);
- `strip`: `run` (a row's dots) and `reference` (the dashed line);
- `scatter`: `point`; `curves`: `curve`, `mark` (a tick up from the x axis where a stage
  ended) and `segment` (a stage's own validation, in its stage's hue and line style).

A combined figure draws each part into a block (a matplotlib subfigure) of one canvas.

Lines break between regions: a region is its own collection, and nothing was measured between
two. Colours come from the style's palette, one meaning each, and a categorical
colour always comes with a marker shape or line style.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .figures import (
    _ROUNDING,
    CombinedFigure,
    CurvesFigure,
    FamiliesFigure,
    Figure,
    Figures,
    ForestFigure,
    LengthsFigure,
    Part,
    ScatterFigure,
    StripFigure,
    drawn_panels,
)
from .style import (
    BAND,
    DIVERGING,
    GRID,
    INK,
    MUTED,
    PALETTE,
    SHAPES,
    STAGE_LINES,
    STYLE,
    fmt,
    styled,
)

__all__ = ["MissingLabelsError", "draw", "drawn", "save"]


class MissingLabelsError(ValueError):
    """Names a figure shows that the figures file's `labels` lack."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = list(names)
        super().__init__(f"the labels lack {', '.join(map(repr, self.names))}")


class _Text:
    """The labels, looked up by name; a name they lack is kept, and drawn as itself meanwhile."""

    def __init__(self, labels: Mapping[str, str]) -> None:
        self.labels = labels
        self.missing: list[str] = []

    def __call__(self, name: Any) -> str:
        key = str(name)
        if key in self.labels:
            return self.labels[key]
        if key not in self.missing:
            self.missing.append(key)
        return key


def drawn(figure: Figure, data: Mapping[str, Any], file: Figures) -> Any:
    """The figure's data laid out as a matplotlib figure, in the shared style, at its size.

    Raises:
        MissingLabelsError: The figure shows a name the figures file's `labels` lack (and, for a
            curves figure, its own `labels`); it names each.
        FileNotFoundError: The style's font isn't installed (`evidence/style.py`).
    """
    from matplotlib.figure import Figure as Canvas

    labels = file.labels
    if isinstance(figure, CurvesFigure):  # its own texts over the file's
        labels = {**labels, **figure.labels}
    text = _Text(labels)
    with styled():
        size = figure.size if figure.size is not None else STYLE["figure.figsize"]
        canvas = Canvas(figsize=tuple(size), layout="constrained")
        if isinstance(figure, CombinedFigure):
            _combined(figure, data, canvas, text, file.delta)
        else:
            _draw(figure, data, canvas, text, file.delta)
        if figure.title:
            canvas.suptitle(text(figure.title))
    if text.missing:
        raise MissingLabelsError(text.missing)
    return canvas


def save(canvas: Any, paths: Sequence[Path]) -> None:
    """Write a drawn figure into each file of `paths`, its format by its suffix: at its size,
    never cropped (no `bbox_inches`), with no creation date, so drawing it again gives
    the same bytes."""
    with styled():
        for path in paths:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            canvas.savefig(path, dpi=200, metadata={"CreationDate": None})


def draw(figure: Figure, data: Mapping[str, Any], paths: Sequence[Path], file: Figures) -> None:
    """Draw the figure's data (`drawn`) into each file of `paths` (`save`)."""
    save(drawn(figure, data, file), paths)


def _draw(figure: Part, data: Mapping[str, Any], container: Any, text: _Text, delta: float) -> None:
    """One figure's panels, drawn into `container`: the canvas, or a block of a combined one."""
    if isinstance(figure, ForestFigure):
        _forest(figure, data, container, text, delta)
    elif isinstance(figure, LengthsFigure):
        _lengths(figure, data, container, text)
    elif isinstance(figure, FamiliesFigure):
        _families(figure, data, container, text, delta)
    elif isinstance(figure, ScatterFigure):
        _scatter(figure, data, container, text)
    elif isinstance(figure, StripFigure):
        _strip(figure, data, container, text)
    else:
        _curves(figure, data, container, text)


def _combined(
    figure: CombinedFigure, data: Mapping[str, Any], canvas: Any, text: _Text, delta: float
) -> None:
    """Each part's panels a block of one image. In rows, each block's y label is its
    part's label (a forest or families part has none), the column titles are on the first
    block, and the blocks share x, its tick labels and label on the last block only; in
    columns, each block's label is above it. Together, the parts are one forest, their names
    not drawn."""
    if figure.arrange == "together":  # loading checked that every part is a forest
        held = zip(figure.parts.values(), data["parts"], strict=True)
        forests = [(part, of["data"]) for part, of in held if isinstance(part, ForestFigure)]
        _forests(forests, canvas, text, delta)
        return
    rows = figure.arrange == "rows"
    count = len(figure.parts)
    blocks = list(
        (
            canvas.subfigures(count, 1)
            if rows
            else canvas.subfigures(1, count, width_ratios=figure.widths)
        ).flat
    )
    for block, (name, part), held in zip(blocks, figure.parts.items(), data["parts"], strict=True):
        if rows and isinstance(part, LengthsFigure | ScatterFigure | CurvesFigure):
            part = replace(part, y_label=part.y_label or name)  # its own, or its name
        _draw(part, held["data"], block, text, delta)
        if not rows:
            block.suptitle(text(name))
    if not rows:  # a block with the first's rows and y label reads them off it
        first = blocks[0]
        for block in blocks[1:]:
            same = [a.get_ylabel() for a in block.axes] == [a.get_ylabel() for a in first.axes]
            if same and block.get_supylabel() == first.get_supylabel():
                block.axes[0].sharey(first.axes[0])
                for axis in block.axes:
                    axis.set_ylabel("")
                    axis.tick_params(labelleft=False)
                block.supylabel("")
    if rows:
        first = blocks[0].axes[0]
        for block in blocks[1:]:
            block.axes[0].sharex(first)
            for axis in block.axes:
                axis.set_title("")
        for block in blocks[:-1]:
            for axis in block.axes:
                axis.tick_params(labelbottom=False)
            block.supxlabel("")


def _new(container: Any, rows: int, columns: int, **grid: Any) -> Any:
    axes = container.subplots(rows, columns, squeeze=False, **grid)
    for axis in axes.flat:
        _plain(axis)
    return axes


def _plain(axis: Any) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=INK)
    axis.grid(True, color=GRID)
    axis.set_axisbelow(True)


def _figure_legend(container: Any, axes: Sequence[Any]) -> None:
    """One legend for the figure, above its panels, holding each key any panel draws once."""
    unique: dict[str, Any] = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            unique.setdefault(label, handle)
    if unique:
        legend = container.legend(
            list(unique.values()), list(unique), loc="outside upper center", ncols=len(unique)
        )
        for key in legend.legend_handles:  # a faint mark's key drawn whole, so it shows
            if key is not None:
                key.set_alpha(1)


def _legend(axis: Any, **settings: Any) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    if len(unique) > 1:
        axis.legend(unique.values(), unique.keys(), **settings)


# The forest


def _ratio_axis(axis: Any) -> None:
    """A log x axis read as ratios: ticks at powers of two (0.5, 1, 2, ...), written plainly."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.set_xscale("log")
    # every power of two in view: by default a narrow panel keeps only every third (0.5, 4)
    axis.xaxis.set_major_locator(LogLocator(base=2, numticks=20))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())


def _clip(value: float, limits: tuple[float, float] | None) -> float:
    if limits is None:
        return value
    return min(max(value, limits[0]), limits[1])


def _forest(
    figure: ForestFigure, data: Mapping[str, Any], container: Any, text: _Text, delta: float
) -> None:
    """One forest: `_forests` with a single part."""
    _forests([(figure, data)], container, text, delta)


def _forests(
    parts: Sequence[tuple[ForestFigure, Mapping[str, Any]]],
    container: Any,
    text: _Text,
    delta: float,
) -> None:
    """Forests drawn as one: their rows, extra measures and shared panels the same; each
    part's entries in the panels it draws, its markers after the previous part's, each marker
    level its own colour and shape."""
    lead = parts[0][0]
    every = {panel for figure, _ in parts for panel in drawn_panels(figure)}
    shown = next(drawn_panels(f) for f, _ in parts if set(drawn_panels(f)) == every)
    measures = {panel: f.panels[panel] for f, _ in reversed(parts) for panel in drawn_panels(f)}
    entries = [e for f, data in parts for e in data["rows"] if e["panel"] in drawn_panels(f)]
    extra = lead.drawn is None or lead.drawn.extra
    markers = list(dict.fromkeys(entry["marker"] for entry in entries))
    colours = PALETTE["levels"]
    # delta decides the primary measure (and the one read in its place at floor): only there is
    # its margin shaded
    margined = {
        panel
        for figure, _ in parts
        if figure.primary
        for panel in (figure.primary.panel, figure.primary.at_floor)
    }
    # Each row's lines: its own measure first, then each extra measure's name, top to bottom.
    lines: dict[str, list[str | None]] = {name: [None] for name in lead.rows}
    if extra:
        for row, by_panel in lead.extra.items():
            for named in by_panel.values():
                lines[row] += [name for name in named if name not in lines[row]]
    place: dict[tuple[str, str | None], float] = {}
    ticks, labels, spans, y = [], [], [], 0.0
    for row, held in lines.items():
        first = y
        for line in held:
            place[row, line] = y
            ticks.append(y)
            labels.append(text(row) if line is None else f"  {text(line)}")
            y += 1.0
        spans.append((first - 0.5, y - 0.5))
        y += 0.5
    axes = _new(container, 1, len(shown), sharey=True)[0]
    for axis, panel in zip(axes, shown, strict=True):
        measure = measures[panel]
        ratio = measure.method == "ratio"
        limits = measure.limits
        if ratio:
            _ratio_axis(axis)
        for index, (top, bottom) in enumerate(spans):
            if index % 2:  # every other row banded, across every panel
                axis.axhspan(top, bottom, color=BAND, linewidth=0, zorder=0, gid="band")
        if panel in margined:
            axis.axvspan(-delta, delta, color=GRID, alpha=0.8, linewidth=0, gid="delta")
        axis.axvline(1 if ratio else 0, color=MUTED, linewidth=0.8, gid="reference")
        for entry in entries:
            own = entry["measure"] == panel
            if entry["panel"] != panel or not (own or extra):
                continue
            index = markers.index(entry["marker"])
            colour, shape = colours[index % len(colours)], SHAPES[index % len(SHAPES)]
            offset = (index - (len(markers) - 1) / 2) * 0.28
            at = place[entry["row"], None if own else entry["measure"]] + offset
            for pair in entry["pairs"]:
                value = pair["value"]
                axis.plot(
                    [_clip(value, limits)],
                    [at],
                    linestyle="none",
                    marker=_beyond(value, limits) or shape,
                    markersize=3,
                    color=colour,
                    alpha=0.3,
                    gid="pair",
                )
            if entry["estimate"] is None:
                continue
            edge = entry["estimate"]
            if entry["low"] is not None:
                low, high = entry["low"], entry["high"]
                edge = _clip(high, limits)
                axis.plot(
                    [_clip(low, limits), edge],
                    [at, at],
                    color=colour,
                    linewidth=1.2 if own else 0.8,
                    gid="interval",
                )
                for end, side in ((low, -1), (high, 1)):
                    if _beyond(end, limits) is None:
                        continue
                    assert limits is not None
                    axis.plot(
                        [_clip(end, limits)],
                        [at],
                        linestyle="none",
                        marker=_beyond(end, limits),
                        markersize=5,
                        color=colour,
                        gid="clipped",
                    )
                    axis.annotate(
                        _number(end),
                        (_clip(end, limits), at),
                        xytext=(-2 * side, 3),
                        textcoords="offset points",
                        ha="right" if side > 0 else "left",
                        va="bottom",
                        fontsize=8,
                        color=colour,
                        gid="end",
                    )
            axis.plot(
                [_clip(entry["estimate"], limits)],
                [at],
                linestyle="none",
                marker=_beyond(entry["estimate"], limits) or shape,
                markersize=6 if own else 4.5,
                color=colour,
                markerfacecolor=colour if entry["primary"] else "white",
                markeredgewidth=1.2,
                label=text(entry["marker"]),
                gid="estimate",
            )
        if limits is not None:
            axis.set_xlim(*limits)
        axis.set_title(text(panel))
        axis.set_xlabel(text("ratio" if ratio else "difference"))
    axes[0].set_yticks(ticks, labels)
    axes[0].set_ylim(y - 0.5, -0.75)  # the first row on top
    # One legend above, in marker order: each level filled in its colour and shape, whatever the
    # fill of its first estimate drawn (fill marks the primary measure)
    from matplotlib.lines import Line2D

    keys = [
        Line2D([], [], linestyle="none", marker=SHAPES[index % len(SHAPES)], markersize=6,
               color=colours[index % len(colours)], markeredgewidth=1.2)
        for index in range(len(markers))
    ]  # fmt: skip
    if keys:
        container.legend(keys, [text(marker) for marker in markers], loc="outside upper center",
                         ncols=len(keys))  # fmt: skip


def _number(value: float, nd: int = 3, sign: bool = False) -> str:
    """A number as a figure prints it: `fmt`'s, with a minus sign where it has a hyphen, as the
    tick labels have."""
    return fmt(value, nd, sign).replace("-", "\u2212")


def _beyond(value: float, limits: tuple[float, float] | None) -> str | None:
    """The arrowhead of a value beyond the limits, pointing out; None within them."""
    if limits is None or limits[0] <= value <= limits[1]:
        return None
    return "<" if value < limits[0] else ">"


# Lengths


def _by_region(points: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
    """The points of each region, in the order met: a line is drawn per region, never across."""
    held: dict[str, list[Mapping[str, Any]]] = {}
    for point in points:
        held.setdefault(point["region"], []).append(point)
    return list(held.values())


def _lengths(figure: LengthsFigure, data: Mapping[str, Any], container: Any, text: _Text) -> None:
    if figure.series == "configuration":
        if figure.reference is not None:
            _small_multiples(figure, data, container, text)
        else:
            _by_configuration(figure, data, container, text)
        return
    panels = data["panels"]
    strip = any(panel["failures"] for panel in panels)
    columns = 2 if figure.layout == "grid" else len(panels)
    per = 2 if strip else 1  # an accuracy axis, over its failures
    blocks = -(-len(panels) // columns)
    grid = container.add_gridspec(
        blocks * per, columns, height_ratios=([2, 1] if strip else [1]) * blocks
    )
    tops: list[Any] = []
    bottoms: list[Any] = []
    for index in range(len(panels)):
        block, column = divmod(index, columns)
        root = tops[0] if tops else None
        top = container.add_subplot(grid[block * per, column], sharex=root, sharey=root)
        _plain(top)
        tops.append(top)
        if strip:
            below = bottoms[0] if bottoms else None
            bottom = container.add_subplot(
                grid[block * per + 1, column], sharex=tops[0], sharey=below
            )
            _plain(bottom)
            bottom.set_ylim(0, 1)
            bottoms.append(bottom)
            top.tick_params(labelbottom=False)
        if column:
            top.tick_params(labelleft=False)
            if strip:
                bottoms[-1].tick_params(labelleft=False)
    for index, (axis, panel) in enumerate(zip(tops, panels, strict=True)):
        if panel["shade"]:
            low, high = panel["shade"]
            axis.axvspan(low - 0.5, high + 0.5, color=GRID, alpha=0.5, linewidth=0, gid="shade")
        for series in panel["series"]:
            _length_series(figure, axis, series, text)
        axis.set_title(text(panel["title"]))
        if index % columns == 0:
            axis.set_ylabel(text(figure.y_label or "accuracy"))
        if strip:
            _failure_bars(bottoms[index], panel["failures"], text)
            if index % columns == 0:
                bottoms[index].set_ylabel(text("failures"))
    if data.get("x") and tops:
        low, high = data["x"]
        _length_ticks(tops[0], figure, low, high)
    for axis, panel in zip(tops, panels, strict=True):
        if panel["shade"]:
            _shade_label(axis, panel["shade"], text)
    container.supxlabel(text("L"))
    _figure_legend(container, tops + bottoms)


def _length_ticks(axis: Any, figure: LengthsFigure, low: int, high: int) -> None:
    """The L axis from half a step before `low` to half after `high`: a labelled tick at each of
    `x_ticks` in view and a minor tick at every other L, or a labelled tick at every L."""
    axis.set_xlim(low - 0.5, high + 0.5)
    every = range(low, high + 1)
    if figure.x_ticks is None:
        axis.set_xticks(every)
        return
    labelled = [x for x in figure.x_ticks if low <= x <= high]
    axis.set_xticks(labelled)
    axis.set_xticks([x for x in every if x not in labelled], minor=True)


def _length_series(
    figure: LengthsFigure, axis: Any, series: Mapping[str, Any], text: _Text
) -> None:
    """One series of a panel: a thin, faint line per run, the mean with its band, or a
    split's dashed line; a line per region, never across two."""
    kind, label = series["kind"], series["label"]
    if kind == "run":
        style: dict[str, Any] = {
            "color": PALETTE["run"],
            "linewidth": 0.6,
            "alpha": 0.3,
            "label": text("run"),
        }
    elif kind == "split":  # a value of the pair's entry: a number, after its label
        style = {
            "color": PALETTE["categories"][1],
            "linewidth": 1.0,
            "linestyle": "--",
            "marker": "o",
            "markersize": 2.5,
            "label": f"{text(figure.split_label)} {label}" if figure.split_label else str(label),
        }
    else:
        style = {
            "color": PALETTE["mean"],
            "linewidth": 1.4,
            "marker": "o",
            "markersize": 3.5,
            "label": text(label),
        }
    for points in _by_region(series["points"]):
        xs = [point["x"] for point in points]
        axis.plot(xs, [point["y"] for point in points], gid=kind, **style)
        banded = [point for point in points if point["low"] is not None]
        if kind == "mean" and banded:
            axis.fill_between(
                [point["x"] for point in banded],
                [point["low"] for point in banded],
                [point["high"] for point in banded],
                color=style["color"],
                alpha=0.15,
                linewidth=0,
                gid="band",
            )


def _shade_label(axis: Any, shade: Sequence[int], text: _Text) -> None:
    """The shaded range's label, centred on the part of it in view, at its foot: at its top it
    would sit on lines near 1, where the range's accuracies are."""
    low, high = shade
    left, right = axis.get_xlim()
    middle = (max(low - 0.5, left) + min(high + 0.5, right)) / 2
    axis.text(
        middle,
        0.03,
        text("shade"),
        transform=axis.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8,
        color=MUTED,
        gid="shade label",
    )


def _by_configuration(
    figure: LengthsFigure, data: Mapping[str, Any], container: Any, text: _Text
) -> None:
    """One mean line per configuration, a grey and a marker shape each, in a row of panels."""
    panels = data["panels"]
    axes = _new(container, 1, len(panels), sharex=True, sharey=True)[0]
    order = list(figure.configurations)
    categories = PALETTE["categories"]
    for column, (axis, panel) in enumerate(zip(axes, panels, strict=True)):
        if panel["shade"]:
            low, high = panel["shade"]
            axis.axvspan(low - 0.5, high + 0.5, color=GRID, alpha=0.5, linewidth=0, gid="shade")
        for series in panel["series"]:
            index = order.index(series["label"])
            style = {
                "color": categories[index % len(categories)],
                "linewidth": 1.2,
                "marker": SHAPES[index % len(SHAPES)],
                "markersize": 3.5,
                "label": text(series["label"]),
            }
            for points in _by_region(series["points"]):
                axis.plot(
                    [point["x"] for point in points],
                    [point["y"] for point in points],
                    gid="mean",
                    **style,
                )
        axis.set_title(text(panel["title"]))
        if column == 0:
            axis.set_ylabel(text(figure.y_label or "accuracy"))
        if data.get("x"):
            low, high = data["x"]
            _length_ticks(axis, figure, low, high)
    container.supxlabel(text("L"))
    _figure_legend(container, list(axes))


def _small_multiples(
    figure: LengthsFigure, data: Mapping[str, Any], container: Any, text: _Text
) -> None:
    """A row per configuration but the reference, in the declared order, a column per panel:
    in each panel the reference's mean and band in grey, under its row's
    configuration's in the accent; each row labelled on its left, the levels titled on the top
    row, all panels sharing x and y; no legend."""
    panels = data["panels"]
    held = {series["label"] for panel in panels for series in panel["series"]}
    names = [name for name in figure.configurations if name != figure.reference and name in held]
    grid = _new(container, len(names), len(panels), sharex=True, sharey=True)
    for row, name in enumerate(names):
        for column, panel in enumerate(panels):
            axis = grid[row][column]
            if panel["shade"]:
                low, high = panel["shade"]
                axis.axvspan(low - 0.5, high + 0.5, color=GRID, alpha=0.5, linewidth=0, gid="shade")
            by_label = {series["label"]: series for series in panel["series"]}
            for label, colour, line in (
                (figure.reference, PALETTE["reference"], "--"),
                (name, PALETTE["accent"], "-"),
            ):
                for points in _by_region(by_label[label]["points"]) if label in by_label else []:
                    xs = [point["x"] for point in points]
                    axis.plot(xs, [point["y"] for point in points], color=colour, linewidth=1.2,
                              linestyle=line, marker="o", markersize=2.5, gid="mean")  # fmt: skip
                    banded = [point for point in points if point["low"] is not None]
                    if banded:
                        axis.fill_between(
                            [point["x"] for point in banded],
                            [point["low"] for point in banded],
                            [point["high"] for point in banded],
                            color=colour,
                            alpha=0.15,
                            linewidth=0,
                            gid="band",
                        )
            if row == 0:
                axis.set_title(text(panel["title"]))
        grid[row][0].set_ylabel(text(name))
    if data.get("x"):
        low, high = data["x"]
        _length_ticks(grid[0][0], figure, low, high)
    if figure.bounds is not None:  # y over the bounds whatever the data reach
        bottom, top = figure.bounds
        margin = (top - bottom) / 20
        grid[0][0].set_ylim(bottom - margin, top + margin)
    container.supylabel(text(figure.y_label or "accuracy"))
    container.supxlabel(text("L"))


def _failure_colours(names: Sequence[str]) -> dict[str, str]:
    """The named failures take the failure hues in order; what is left of them is `rest`."""
    hues = PALETTE["failures"]
    named = [name for name in names if name != "incorrect"]
    colours = {name: hues[index % len(hues)] for index, name in enumerate(named)}
    colours["incorrect"] = PALETTE["rest"]
    return colours


def _failure_bars(axis: Any, failures: Sequence[Mapping[str, Any]], text: _Text) -> None:
    """Each L's failures as stacked bars, in the data's order of parts, from 0."""
    names = list(dict.fromkeys(name for failure in failures for name in failure["parts"]))
    colour_of = _failure_colours(names)
    for failure in failures:
        bottom = 0.0
        for name, rate in failure["parts"].items():
            axis.bar(
                failure["x"],
                rate,
                bottom=bottom,
                width=0.7,
                color=colour_of[name],
                edgecolor="white",
                linewidth=0.6,
                label=text(name),
                gid=f"failure:{name}",
            )
            bottom += rate


# Families, scatter, curves


def _families(
    figure: FamiliesFigure, data: Mapping[str, Any], canvas: Any, text: _Text, delta: float
) -> None:
    if figure.show == "heatmap":
        _heatmap(figure, data, canvas, text, delta)
        return
    panels = data["panels"]
    names = list(figure.configurations)
    rows = [list(dict.fromkeys((r["region"], r["family"]) for r in p["rows"])) for p in panels]
    # one column, each panel as tall as its rows: a panel's labels on its left, never over
    # another panel
    axes = _new(canvas, len(panels), 1, sharex=True, height_ratios=[len(r) or 1 for r in rows])
    step = 0.8 / len(names)
    categories = PALETTE["categories"]
    for axis, panel, slots in zip(axes[:, 0], panels, rows, strict=True):
        for row in panel["rows"]:
            index = names.index(row["configuration"])
            at = slots.index((row["region"], row["family"])) + (index - (len(names) - 1) / 2) * step
            colour = categories[index % len(categories)]
            axis.plot(
                [row["reference"]],
                [at],
                linestyle="none",
                marker="|",
                markersize=9,
                color=colour,
                gid="reference",
            )
            axis.plot(
                [row["accuracy"]],
                [at],
                linestyle="none",
                marker=SHAPES[index % len(SHAPES)],
                markersize=5,
                color=colour,
                label=text(row["configuration"]),
                gid="accuracy",
            )
        # a family's name on one line: a column has the width a heatmap's columns lack
        names_of = [(text(region), text(family).replace("\n", " ")) for region, family in slots]
        _grouped_ticks(axis, names_of)
        axis.set_ylim(len(slots) - 0.5, -0.5)
        axis.set_title(text(panel["title"]))
    axes[-1][0].set_xlabel(text("accuracy"))
    _legend(axes[0][0], loc="center left", bbox_to_anchor=(1.0, 0.5))  # beside, never over


def _heatmap(
    figure: FamiliesFigure, data: Mapping[str, Any], canvas: Any, text: _Text, delta: float
) -> None:
    """The differences as one grid: a row per configuration, in the declared order; a column
    per region (in `finals`' order), panel and family, each region's label over its group, a
    line between groups. A cell is coloured by its estimate on the diverging map from `limits`,
    its value written by `fmt` (2 decimals, signed), in bold where its interval's low end is at
    or below -delta (within `_ROUNDING` of it counts as at it, as the δ rule's; no outline), and
    left blank without an estimate."""
    import numpy as np
    from matplotlib.transforms import ScaledTranslation

    names = list(figure.configurations)
    columns: list[tuple[str, Any, str]] = []  # (region, panel, family)
    cells: dict[tuple[tuple[str, Any, str], str], Mapping[str, Any]] = {}
    for region in figure.finals:
        for panel in data["panels"]:
            for row in panel["rows"]:
                if row["region"] == region:
                    column = (region, panel["title"], row["family"])
                    if column not in columns:
                        columns.append(column)
                    cells[column, row["configuration"]] = row["difference"]
    low, high = figure.limits
    dark = 0.6 * max(abs(low), abs(high))  # beyond it, a cell's colour is dark: white text
    values = np.full((len(names), len(columns)), np.nan)
    axis = canvas.subplots()
    for place, name in enumerate(names):
        for index, column in enumerate(columns):
            difference = cells.get((column, name))
            if difference is None or difference["estimate"] is None:
                continue
            estimate = difference["estimate"]
            values[place, index] = estimate
            reaches = difference["low"] is not None and difference["low"] <= -delta + _ROUNDING
            axis.text(
                index,
                place,
                _number(estimate, 2, sign=True),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(estimate) > dark else INK,
                fontweight="bold" if reaches else "normal",
                gid="value",
            )
    axis.imshow(np.ma.masked_invalid(values), cmap=DIVERGING, vmin=low, vmax=high, aspect="auto")
    axis.set_yticks(range(len(names)), [text(name) for name in names])
    axis.set_xticks(range(len(columns)), [text(family) for _, _, family in columns], rotation=90)
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    groups: dict[str, list[int]] = {}
    for index, (region, _, _) in enumerate(columns):
        groups.setdefault(region, []).append(index)
    for places in list(groups.values())[1:]:  # a line before each region but the first
        axis.axvline(places[0] - 0.5, color=INK, linewidth=1.5, zorder=4, gid="gap")
    # With panels (operations), each panel's label over its columns in each region, the
    # region's label above them, and a white line between two panels
    panels: dict[tuple[str, Any], list[int]] = {}
    for index, (region, panel, _) in enumerate(columns):
        panels.setdefault((region, panel), []).append(index)
    by_panel = len({panel for _, panel in panels}) > 1
    if by_panel:
        for (_, panel), places in panels.items():
            axis.text(
                sum(places) / len(places),
                1.02,
                text(panel),
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=8,
                color=MUTED,
                gid="panel",
            )
        starts = {places[0] for places in groups.values()}  # a region's gap is drawn above
        for places in panels.values():
            if places[0] not in starts:
                axis.axvline(places[0] - 0.5, color="white", linewidth=2.0, zorder=2,
                             gid="panel gap")  # fmt: skip
    for region, places in groups.items():
        axis.text(
            sum(places) / len(places),
            1.02,
            text(region),
            transform=axis.get_xaxis_transform()
            + ScaledTranslation(0, 12 / 72 if by_panel else 0, canvas.dpi_scale_trans),
            ha="center",
            va="bottom",
            fontsize=9,
            gid="region",
        )


def _grouped_ticks(
    axis: Any, items: Sequence[tuple[str, str]], *, at: Sequence[float] = ()
) -> None:
    """Y tick labels in two levels: each item's own label at its row (at `at`, or 0, 1, ...),
    and each group's label once, at its rows' middle, set further left."""
    places = list(at) or list(range(len(items)))
    axis.set_yticks(places, [item for _, item in items])
    groups: dict[str, list[float]] = {}
    for (group, _), place in zip(items, places, strict=True):
        groups.setdefault(group, []).append(place)
    middles = [sum(held) / len(held) for held in groups.values()]
    axis.set_yticks(middles, list(groups), minor=True)
    # A group of one item has its label at that item's row: keep both ticks there
    axis.yaxis.remove_overlapping_locs = False
    widest = max((len(line) for _, item in items for line in item.split("\n")), default=0)
    axis.tick_params(axis="y", which="minor", length=0, pad=4 + 4.2 * widest)


def _series_order(panels: Sequence[Mapping[str, Any]]) -> dict[Any, int]:
    labels = dict.fromkeys(series["label"] for panel in panels for series in panel["series"])
    return {label: index for index, label in enumerate(labels)}


def _scatter(figure: ScatterFigure, data: Mapping[str, Any], canvas: Any, text: _Text) -> None:
    """A hollow 5 pt marker per run, a shape and a grey per colour level, the panels sharing x
    and y; the x axis at `x_ticks`, written in units of `x_unit`; one x label and one legend for
    the figure."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    panels = data["panels"]
    axes = _new(canvas, 1, len(panels), sharex=True, sharey=True)[0]
    order = _series_order(panels)
    categories = PALETTE["categories"]
    for axis, panel in zip(axes, panels, strict=True):
        for series in panel["series"]:
            index = order[series["label"]]
            grey = categories[index % len(categories)]
            axis.plot(
                [point["x"] for point in series["points"]],
                [point["y"] for point in series["points"]],
                linestyle="none",
                marker=SHAPES[index % len(SHAPES)],
                markersize=5,
                color=grey,
                markeredgecolor=grey,
                markerfacecolor="none",
                markeredgewidth=0.9,
                label=None if series["label"] is None else text(series["label"]),
                gid="point",
            )
        axis.set_title("" if panel["title"] is None else text(panel["title"]))
    first = axes[0]  # the panels share its x axis: its scale, ticks and formats
    if data["log_x"]:
        first.set_xscale("log")
    if figure.x_ticks is not None:
        first.xaxis.set_major_locator(FixedLocator(list(figure.x_ticks)))
        first.xaxis.set_minor_formatter(NullFormatter())
    if figure.x_unit is not None:
        unit = figure.x_unit
        first.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / unit:g}"))
    first.set_ylabel(text(figure.y_label or figure.y))
    canvas.supxlabel(text(figure.x_label or figure.x))
    _figure_legend(canvas, list(axes))


def _curve_grid(
    figure: CurvesFigure, container: Any, panels: Sequence[Mapping[str, Any]], text: _Text
) -> list[Any]:
    """Each panel's axis, all sharing x and y: one row of panels, each titled; or,
    for panels by configuration, each configuration's panels starting a row and filling rows
    of `columns` (the number of levels by default) in order, the axes after a row's last
    hidden; each row labelled with its configuration on its left; a panel titled with its
    level only where no panel above it in its column has that level; tick labels on each row's
    first panel and each column's last shown one."""
    if not figure.configurations:
        axes = _new(container, 1, max(1, len(panels)), sharex=True, sharey=True)[0]
        for axis, panel in zip(axes, panels, strict=False):
            axis.set_title("" if panel["title"] is None else text(panel["title"]))
        return list(axes[: len(panels)])
    columns = figure.columns or len(dict.fromkeys(panel["level"] for panel in panels))
    places: list[tuple[int, int]] = []
    for index, panel in enumerate(panels):
        same = index and panel["configuration"] == panels[index - 1]["configuration"]
        if same and places[-1][1] + 1 < columns:
            places.append((places[-1][0], places[-1][1] + 1))
        else:
            places.append((places[-1][0] + 1 if places else 0, 0))
    rows = places[-1][0] + 1 if places else 1
    grid = _new(container, rows, columns, sharex=True, sharey=True)
    for row in range(rows):
        for column in range(columns):
            grid[row][column].set_visible((row, column) in places)
    above: dict[int, set[Any]] = {}  # the levels of the panels placed so far, by column
    for (row, column), panel in zip(places, panels, strict=True):
        axis = grid[row][column]
        seen = above.setdefault(column, set())
        if panel["level"] is not None and panel["level"] not in seen:
            axis.set_title(text(panel["level"]))
        seen.add(panel["level"])
        if column == 0:
            axis.set_ylabel(text(panel["configuration"]))
            axis.tick_params(labelleft=True)
        if not any((below, column) in places for below in range(row + 1, rows)):
            axis.tick_params(labelbottom=True)
    return [grid[row][column] for row, column in places]


def _segment_lines(figure: CurvesFigure, axis: Any, segments: Sequence[Mapping[str, Any]]) -> None:
    """Each stage's segment in its stage's hue and line style, by its unit's place in
    `stage_curves`; a segment of one point with a small marker, so it shows."""
    units = list(figure.stage_curves)
    for segment in segments:
        place = units.index(segment["unit"])
        axis.plot(
            [point["x"] for point in segment["points"]],
            [point["y"] for point in segment["points"]],
            color=PALETTE["stages"][place],
            linestyle=STAGE_LINES[place],
            linewidth=0.8,
            alpha=0.5,
            marker="o" if len(segment["points"]) == 1 else "None",
            markersize=2,
            gid="segment",
        )


def _stage_legend(
    figure: CurvesFigure, container: Any, panels: Sequence[Mapping[str, Any]], text: _Text
) -> None:
    """One legend above the panels, in `stage_curves`' order: a key per stage with a segment
    anywhere, then the solid line's, named by `y`'s test."""
    from matplotlib.lines import Line2D

    shown = {
        segment["unit"]
        for panel in panels
        for series in panel["series"]
        for segment in series["segments"]
    }
    if not shown:
        return
    keys, labels = [], []
    for place, unit in enumerate(figure.stage_curves):
        if unit in shown:
            keys.append(Line2D([], [], color=PALETTE["stages"][place],
                               linestyle=STAGE_LINES[place], linewidth=0.8))  # fmt: skip
            labels.append(text(unit))
    keys.append(Line2D([], [], color=PALETTE["mean"], linestyle="-", linewidth=0.8))
    labels.append(text(figure.y.partition(".")[0]))
    container.legend(keys, labels, loc="outside upper center", ncols=len(keys))


def _curves(figure: CurvesFigure, data: Mapping[str, Any], container: Any, text: _Text) -> None:
    """Each run's curve, thin and faint, a stage's end a tick up from the x axis;
    at most five x ticks, written in units of `x_unit`; one x label for the figure."""
    from matplotlib.markers import TICKUP
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    panels = data["panels"]
    placed = _curve_grid(figure, container, panels, text)
    order = _series_order(panels)
    categories = PALETTE["categories"]
    for axis, panel in zip(placed, panels, strict=True):
        for series in panel["series"]:
            index = order[series["label"]]
            colour = (
                PALETTE["mean"] if series["label"] is None else categories[index % len(categories)]
            )
            axis.plot(
                [point["x"] for point in series["points"]],
                [point["y"] for point in series["points"]],
                color=colour,
                linewidth=0.8,
                alpha=0.5,
                gid="curve",
                label=None if series["label"] is None else text(series["label"]),
            )
            for mark in series["marks"]:
                axis.plot(
                    [mark["x"]],
                    [0],
                    transform=axis.get_xaxis_transform(),
                    linestyle="none",
                    marker=TICKUP,
                    markersize=4,
                    markeredgewidth=0.8,
                    color=colour,
                    gid="mark",
                )
            if figure.stage_curves:
                _segment_lines(figure, axis, series["segments"])
        if not figure.stage_curves:  # with stages, one legend for the figure
            _legend(axis, loc="best")
    if figure.stage_curves:
        _stage_legend(figure, container, panels, text)
    if placed:  # every axis shares the first's x and y, its ticks and limits
        first = placed[0]
        if figure.x_range is not None:
            first.set_xlim(*figure.x_range)
        if figure.y_range is not None:
            first.set_ylim(*figure.y_range)
        first.xaxis.set_major_locator(MaxNLocator(nbins=4))
        if figure.x_unit is not None:
            unit = figure.x_unit
            first.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / unit:g}"))
        measure = text(figure.y_label or figure.y)
        if figure.configurations:  # each row's label is its configuration's
            container.supylabel(measure)
        else:
            first.set_ylabel(measure)
    container.supxlabel(text(figure.x_label or "training problems"))


# The strip


def _strip(figure: StripFigure, data: Mapping[str, Any], canvas: Any, text: _Text) -> None:
    """A dot per run: a row per configuration and level, the levels labelled at their rows and
    each configuration beside its group, every other group banded and a line between groups; a
    row's dots spread evenly over its height in run order, so equal values stay apart; a dashed
    line at `reference`; the panels sharing y."""
    panels = data["panels"]
    rows = list(
        dict.fromkeys(
            (row["configuration"], row["level"]) for panel in panels for row in panel["rows"]
        )
    )
    axes = _new(canvas, 1, len(panels), sharey=True)[0]
    groups: dict[str, list[int]] = {}
    for place, (name, _) in enumerate(rows):
        groups.setdefault(name, []).append(place)
    for axis, panel in zip(axes, panels, strict=True):
        for places in list(groups.values())[1::2]:  # every other configuration's rows banded
            axis.axhspan(
                places[0] - 0.5, places[-1] + 0.5, color=BAND, linewidth=0, zorder=0, gid="band"
            )
        for places in list(groups.values())[1:]:  # a line between groups
            axis.axhline(places[0] - 0.5, color=MUTED, linewidth=0.6, zorder=1, gid="separator")
        for row in panel["rows"]:
            place = rows.index((row["configuration"], row["level"]))
            count = len(row["values"])
            heights = [
                place - 0.3 + 0.6 * index / (count - 1) if count > 1 else place
                for index in range(count)
            ]
            axis.plot(
                [value["value"] for value in row["values"]],
                heights,
                linestyle="none",
                marker="o",
                markersize=3,
                color=PALETTE["mean"],
                alpha=0.7,
                gid="run",
            )
        if data["reference"] is not None:
            axis.axvline(
                data["reference"], color=MUTED, linestyle="--", linewidth=0.8, gid="reference"
            )
        axis.set_title(text(panel["title"]))
        if figure.x_range is not None:
            axis.set_xlim(*figure.x_range)
        axis.tick_params(axis="y", which="minor", length=0)  # the groups' labels: no tick
    _grouped_ticks(axes[0], [(text(name), text(level)) for name, level in rows])
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    if figure.x_label is not None:
        canvas.supxlabel(text(figure.x_label))
