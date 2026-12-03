"""The paper's two result figures, and the further outputs, copied from the analysis outputs to
results/. Run from the repository's root, after `build_records`:

    python -m analysis.figures

- results/figures/results-length.pdf, the paper's figure of accuracy against operand length for
  the main configuration: the baseline's figures/results-length.pdf;
- results/figures/results-length-by-variation.pdf, by configuration: the redesign's;
- results/further/<round>/: each round's further tables and figures, the report files
  (report/*.json, *.csv, *.md), the baseline's factor contrasts (tables.json) and every figure's
  PDF but the paper's two.

Not copied: the per-run records and curves (shipped in records/<round>/) and the large per-problem
and stored-checkpoint results (problems.json, stored.json), which `build_records` rebuilds in
outputs/analysis/<round>/.
"""

import shutil
from pathlib import Path

from analysis.common import OUTPUTS, RESULTS

PAPER = {  # each figure of the paper, from its round's figures
    "results-length": "baseline",
    "results-length-by-variation": "redesign",
}
ROUNDS = ("baseline", "redesign", "control")
FURTHER = ("report/*.json", "report/*.csv", "report/*.md", "tables.json", "figures/*.pdf")


def main() -> None:
    figures = RESULTS / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for name, round_ in PAPER.items():
        shutil.copyfile(OUTPUTS / round_ / "figures" / f"{name}.pdf", figures / f"{name}.pdf")
        print(f"wrote {(figures / f'{name}.pdf').as_posix()}")
    shutil.rmtree(RESULTS / "further", ignore_errors=True)  # what an earlier run copied
    for round_ in ROUNDS:
        source = OUTPUTS / round_
        for pattern in FURTHER:
            for path in sorted(source.glob(pattern)):
                if path.parent.name == "figures" and path.stem in PAPER:
                    continue  # in results/figures/
                target = RESULTS / "further" / round_ / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        copied = sum(1 for _ in Path(RESULTS / "further" / round_).rglob("*.*"))
        print(f"wrote results/further/{round_}/: {copied} files")


if __name__ == "__main__":
    main()
