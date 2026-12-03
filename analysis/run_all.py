"""Check the paper with one command, from the repository's root:

    python -m analysis.run_all

In order: `build_records` (unpack the collected runs, run every analysis command into
outputs/analysis/, compare the rebuilt per-run records and curves with the shipped copies), each
table script of `analysis.tables` (results/tables/), `figures` (results/figures/ and
results/further/), and `check_paper_numbers` (every printed number against results/tables/). It
stops at the first step that fails, and exits with 1 if a step fails or a printed number
disagrees. The model costs are not recomputed: `python -m analysis.build_records --model-costs`
does that (PyTorch, about 11 minutes).
"""

import importlib
import sys
import time

from analysis import build_records, check_paper_numbers, figures
from analysis.common import utf8_output
from analysis.tables import TABLES


def main() -> int:
    utf8_output()
    started = time.monotonic()
    if build_records.main([]) != 0:
        return 1
    for name in TABLES:
        importlib.import_module(f"analysis.tables.{name}").main()
    figures.main()
    checked = check_paper_numbers.main()
    print(f"run_all: {time.monotonic() - started:.0f} s")
    return checked


if __name__ == "__main__":
    sys.exit(main())
