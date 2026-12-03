"""The figures' shared style, which `evidence/drawing.py` draws inside.

- `STYLE`: the figures drawn at the paper's text width in its font, TeX Gyre Termes (a Times
  clone), labels at 9 pt and ticks at 8 pt, the fonts embedded in the PDF (Type 42).
- `styled()` applies it, first registering TeX Gyre Termes and FreeSerif: from matplotlib's
  own font list (a system install, such as Debian's `fonts-texgyre` and `fonts-freefont-otf`)
  or, failing that, from TeX Live's files (`kpsewhich`). Where neither has one, drawing stops
  with an error naming it: a figure is never drawn in matplotlib's DejaVu. FreeSerif, a Times
  design too, gives only the glyphs Termes lacks: a mathematical italic capital and a subscript
  digit, so a label writes D-sub-1 as text, its subscript at the label's size (mathtext's are
  70% of it, below 7.5 pt).
- `fmt` writes every number a figure prints: fixed decimals, and a value that rounds to zero
  unsigned.
- `PALETTE` gives each colour one meaning, the same in every figure; a categorical colour always
  comes with a marker shape or line style (`SHAPES`).

matplotlib is imported only when drawing.
"""

import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

__all__ = [
    "FALLBACK",
    "FONT",
    "PALETTE",
    "SHAPES",
    "STAGE_LINES",
    "STYLE",
    "fmt",
    "font_files",
    "styled",
]

FONT = "TeX Gyre Termes"
FALLBACK = "FreeSerif"  # the glyphs FONT lacks (module docstring)
_FILES = {
    FONT: [f"texgyretermes-{face}.otf" for face in ("regular", "bold", "italic", "bolditalic")],
    FALLBACK: ["FreeSerif.otf"],
}
_PACKAGES = {
    FONT: "Debian: fonts-texgyre; or TeX Live's tex-gyre",
    FALLBACK: "Debian: fonts-freefont-otf; or TeX Live's gnu-freefont",
}

STYLE: dict[str, Any] = {
    "figure.figsize": (6.05, 3.0),  # the paper's text width, 436 pt
    "figure.constrained_layout.use": True,
    "savefig.format": "pdf",
    "pdf.fonttype": 42,
    "font.family": ["serif", FALLBACK],  # the serif font, then the glyphs it lacks
    "font.serif": [FONT, "Nimbus Roman", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    # A figure's own labels and title (a combined figure's block labels) at the axes' 9 pt,
    # not matplotlib's "large"
    "figure.labelsize": 9,
    "figure.titlesize": 9,
    "legend.frameon": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
}

# Frame colours: text, axes, grid lines and the light band behind alternate rows.
INK, MUTED, GRID, BAND = "#1a1a19", "#6b6a63", "#e2e1dc", "#f7f7f7"

# One meaning per colour.
PALETTE: dict[str, Any] = {
    "mean": INK,  # the one configuration's mean
    "run": "#9c9b94",  # a single run
    "reference": "#7b7a74",  # the reference configuration, in small multiples
    "accent": "#2a78d6",  # the configuration compared with the reference
    # a forest's marker levels (the paper's operations); four, for two rounds' forests drawn
    # together
    "levels": ("#6250d6", "#13a06c", "#9b2335", "#0e5a8a"),
    "failures": ("#eb6834", "#d99a00"),  # the named failures, in their order
    "rest": "#4f4e49",  # what is left of the failures
    "categories": ("#2e2e2b", "#6f6e68", "#94938c"),  # categories told apart by shape
    "stages": ("#c2378c", "#1f9aa6", "#8c5a2b"),  # a curriculum's stages
}
DIVERGING = "RdBu"  # a signed difference, centred at 0
SHAPES = ("o", "s", "^", "D", "v", "P", "X", "*")
# Each stage hue's line style, in its order
STAGE_LINES: tuple[Literal[":", "-.", "--"], ...] = (":", "-.", "--")

_registered = False


def font_files(family: str = FONT) -> list[Path]:
    """The family's files: those matplotlib already knows, or TeX Live's."""
    from matplotlib import font_manager

    known = [
        Path(entry.fname) for entry in font_manager.fontManager.ttflist if entry.name == family
    ]
    if known:
        return known
    if shutil.which("kpsewhich") is None:
        return []
    found = []
    for name in _FILES[family]:
        located = subprocess.run(
            ["kpsewhich", name],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if located:
            found.append(Path(located))
    return found


def _register() -> None:
    global _registered
    if _registered:
        return
    from matplotlib import font_manager

    for family in (FONT, FALLBACK):
        files = font_files(family)
        if not files:
            raise FileNotFoundError(
                f"the figures are drawn in {family}, which neither matplotlib nor TeX Live has "
                f"here: install it ({_PACKAGES[family]})"
            )
        known = {entry.fname for entry in font_manager.fontManager.ttflist}
        for path in files:
            if str(path) not in known:
                font_manager.fontManager.addfont(str(path))
    _registered = True


@contextmanager
def styled() -> Iterator[None]:
    """Draw inside the shared style (module docstring)."""
    import matplotlib

    _register()
    with matplotlib.rc_context(cast(Any, STYLE)):
        yield


def fmt(x: float, nd: int = 3, sign: bool = False) -> str:
    """Fixed decimals; values that round to zero print as unsigned 0."""
    if abs(x) < 0.5 * 10**-nd:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
