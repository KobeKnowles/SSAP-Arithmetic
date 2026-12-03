"""The paper's table of the configurations and their search: for each configuration, its search
runs, the learning rate the search selected and the search's GPU-hours, then their totals; with
what the caption gives, the rates every configuration searched, the rate beyond the range a
configuration ran when its best lay at an end, and the widths and working-memory blocks the main
configuration crossed them with and selected. From the search's records, records/search/*.json
(`python -m ssap_arithmetic.study.search table` prints the same).
"""

from collections.abc import Iterable

from analysis.common import CONFIGURATIONS, RECORDS, load, write_table

LABEL = "search"
HEADER = [
    "Configuration",
    "Search runs",
    "Selected rate",
    "GPU-h",
    "Rates searched",
    "Rate beyond the range",
    "Widths searched",
    "Blocks searched",
    "Selected width",
    "Selected blocks",
]


def _listed(values: Iterable[str]) -> str:
    """Each value once, in increasing order."""
    return ", ".join(sorted(set(values), key=int))


def main() -> None:
    rows = []
    runs, hours = 0, 0.0
    for name, shown in CONFIGURATIONS.items():
        record = load(RECORDS / "search" / f"{name}.json")
        settings, selected = record["settings"], record["selected"]
        rows.append(
            [
                shown,
                record["executions"],
                selected["learning_rate"],
                record["gpu_hours"],
                ", ".join(record["rule"]["rates"]),
                record["edge_rates"],
                _listed(s["width"] for s in settings) if name == "main" else None,
                _listed(s["blocks"] for s in settings) if name == "main" else None,
                selected["width"],
                selected["blocks"],
            ]
        )
        runs += record["executions"]
        hours += record["gpu_hours"]
    rows.append(["Total", runs, None, hours, None, None, None, None, None, None])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
