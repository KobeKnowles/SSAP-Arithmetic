"""The numbers the paper's text gives outside its tables, each from the output it rests on: a row
for each statement and item, with its value at full precision and its source. Sums, ratios and
counts the text states are computed here from the outputs they come from; no output stores them.

The sources are the analysis outputs (outputs/analysis/<round>/report/, copied to
results/further/<round>/), the sets' part manifests (data/<part>/manifest.json), and the shipped
records: the search's (records/search/), the model costs (records/baseline/model-costs.json) and
the trace check's two outputs (records/control/traces-l8.json and teacher-offsets.json).
"""

import math
from collections.abc import Iterable, Mapping
from typing import Any

from ssapling.core import load_config

from analysis.common import (
    CONFIGURATIONS,
    DATA,
    OPERATIONS,
    RECORDS,
    load,
    report,
    write_table,
)
from ssap_arithmetic.evaluate.uncertainty import t_quantile

LABEL = "prose"
HEADER = ["Statement", "Item", "Value", "Source"]
REDESIGN = ("addition", "subtraction")
VIEWS = ("5x5 view", "13x13 view")  # the variations that change the field of view


Row = list[Any]


def _by(entries: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Report entries by configuration and operation."""
    return {(entry["configuration"], entry["level"]): entry for entry in entries}


def _moves(agent: Mapping[str, Any]) -> bool:
    """Whether a traced agent moves its body on any problem: an opening walk or a later move."""
    return any(
        moves > 0
        for held in agent["by_length"].values()
        for outcome in held.values()
        for moves in (*outcome["walks"], *outcome["later"])
    )


def runs() -> list[Row]:
    """The runs completed and excluded, and the control's continuations."""
    baseline = report("baseline", "accounting.json")
    redesign = report("redesign", "redesign.json")
    control = report("control", "control.json")
    statement = "Runs completed"
    return [
        [
            statement,
            "baseline",
            sum(e["counted"] for e in baseline),
            "further/baseline/report/accounting.json",
        ],
        [
            statement,
            "redesign",
            sum(e["counted"] for e in redesign["accounting"]),
            "further/redesign/report/redesign.json: accounting",
        ],
        [
            statement,
            "control",
            sum(e["counted"] for e in control["accounting"]),
            "further/control/report/control.json: accounting",
        ],
        [
            statement,
            "continuations",
            sum(len(held["rows"]) for held in control["trained_longer"].values()),
            "further/control/report/control.json: trained_longer",
        ],
        [
            "Baseline runs excluded and run again",
            "runs",
            sum(len(e["invalidated"]) for e in baseline),
            "further/baseline/report/accounting.json: invalidated",
        ],
    ]


def baseline() -> list[Row]:
    """The baseline: the cost ratio, the main configuration by length, the variations' longest
    reach, the checks on reporting choices the text names, and the variations' cost."""
    main = {entry["level"]: entry for entry in report("baseline", "results-main.json")}
    steps = {name: main[name]["costs"]["processed_steps"]["mean"] for name in OPERATIONS}
    rows: list[Row] = [
        [
            "Processed steps of one run, division over addition",
            "ratio of the means",
            steps["division"] / steps["addition"],
            "results-main: Steps (M)",
        ]
    ]
    for name, lengths in (
        ("addition", (6, 7, 8)),
        ("subtraction", (6, 7, 8)),
        ("multiplication", (6,)),
        ("division", (6,)),
    ):
        for length in lengths:
            mean = main[name]["at_lengths"]["longer-length"][str(length)]["mean"]
            rows.append(
                [
                    "Main configuration by length, baseline",
                    f"{name}, L = {length}",
                    mean,
                    "results-length: Mean",
                ]
            )
    configurations = report("baseline", "configurations.json")
    longest = max(
        entry["statement"]["accuracy"]["longer-length"]["mean"]
        for entry in configurations
        if entry["level"] in ("multiplication", "division")
    )
    rows.append(
        [
            "Longer-length accuracy on multiplication and division",
            "largest, every configuration",
            longest,
            "results-configurations: Longer-length",
        ]
    )
    choices = {
        entry["choice"]: entry["by_kind"]["accuracy"]
        for entry in report("baseline", "reporting-choices.json")
    }
    stopping = [
        counts for choice, counts in choices.items() if choice.startswith("stricter stopping rule")
    ]
    rows += [
        ["Stricter stopping rules", "rules", len(stopping), "reporting-choices"],
        [
            "Stricter stopping rules",
            "moving accuracy by more than δ on all four operations",
            sum(counts["narrowed"] == sum(counts.values()) == 4 for counts in stopping),
            "reporting-choices",
        ],
    ]
    variations = [entry for entry in configurations if entry["configuration"] != "main"]
    rows += [
        [
            "Variations of the baseline",
            "runs",
            sum(e["statement"]["n"] for e in variations),
            "further/baseline/report/configurations.json",
        ],
        [
            "Variations of the baseline",
            "GPU-hours",
            sum(e["hours"]["total"] for e in variations),
            "further/baseline/report/configurations.json",
        ],
    ]
    return rows


def redesign() -> list[Row]:
    """The redesign: accuracy by length, the 13x13 view's walks, the variations that keep the 9x9
    view, the 5x5 view's steps and scope, the scope of 64 latents on addition, the newly drawn
    test problems, the first holdout, and the predictions record."""
    made = report("redesign", "redesign.json")
    configurations = _by(made["configurations"])
    main = made["main_redesign"]
    tests = {(t["configuration"], t["level"], t["split"]): t for t in made["by_length"]["tests"]}
    rows: list[Row] = []
    for name in REDESIGN:
        test = tests["5x5 view", name, 8]
        rows += [
            ["Redesign at L = 8", f"5x5 view, {name}", test["means"]["variation"], "predictions"],
            ["Redesign at L = 8", f"main, {name}", test["means"]["main"], "predictions"],
        ]
    for name in REDESIGN:
        test = tests["13x13 view", name, 7]
        rows += [
            ["Redesign at L = 7", f"main, {name}", test["means"]["main"], "predictions"],
            ["Redesign at L = 7", f"13x13 view, {name}", test["means"]["variation"], "predictions"],
        ]
    traced = [agent for trace in made["traces"] for agent in trace["agents"]]
    moved = sum(_moves(agent) for agent in traced)
    rows += [
        [
            "The 13x13 view's agents on the longer-length test problems",
            "agents traced",
            len(traced),
            "further/redesign/report/redesign.json: traces",
        ],
        [
            "The 13x13 view's agents on the longer-length test problems",
            "agents that move their body",
            moved,
            "further/redesign/report/redesign.json: traces",
        ],
    ]
    for name in REDESIGN:
        rows += [
            [
                "Redesign at L = 6",
                f"13x13 view, {name}",
                configurations["13x13 view", name]["at_lengths"]["longer-length"]["6"]["mean"],
                "results-length-by-variation: Mean",
            ],
            [
                "Redesign at L = 6",
                f"main, {name}",
                main[name]["at"]["6"]["mean"],
                "results-length-by-variation: Mean",
            ],
        ]
    kept = [
        configurations[name, level]["statement"]["accuracy"]["longer-length"]["mean"]
        for name in CONFIGURATIONS
        for level in REDESIGN
        if name != "main" and name not in VIEWS
    ]
    rows += [
        [
            "Variations that keep the 9x9 view, longer-length accuracy",
            "least",
            min(kept),
            "results-configurations-redesign",
        ],
        [
            "Variations that keep the 9x9 view, longer-length accuracy",
            "greatest",
            max(kept),
            "results-configurations-redesign",
        ],
    ]
    for name in REDESIGN:
        rows.append(
            [
                "Main configuration's longer-length accuracy, redesign",
                name,
                main[name]["accuracy"]["mean"],
                "results-configurations-redesign",
            ]
        )
    against = {(e["variation"], e["level"]): e for e in made["against_main"]}
    for name in REDESIGN:
        rows.append(
            [
                "The 5x5 view's processed steps over the main configuration's",
                name,
                1 / against["5x5 view", name]["cost"]["estimate"],
                "further/redesign/report/redesign.json: against_main, cost, inverted",
            ]
        )
    for name in REDESIGN:
        rows.append(
            [
                "The 5x5 view's scope",
                name,
                configurations["5x5 view", name]["statement"]["scope"],
                "results-configurations-redesign",
            ]
        )
    compared = next(
        c
        for c in made["comparisons"]
        if c["configuration"] == "64 latents" and c["level"] == "addition"
    )
    at_six = next(length for length in compared["lengths"] if length["split"] == 6)
    statement = "64 latents on addition at L = 6, its accuracy less the main configuration's"
    rows += [  # the report's difference is main less the variation: its sign turned
        [
            statement,
            "difference",
            -at_six["estimate"],
            "further/redesign/report/redesign.json: comparisons",
        ],
        [statement, "low", -at_six["high"], "further/redesign/report/redesign.json: comparisons"],
        [statement, "high", -at_six["low"], "further/redesign/report/redesign.json: comparisons"],
    ]
    baseline_main = {entry["level"]: entry for entry in report("baseline", "results-main.json")}
    moved_by = max(
        abs(
            main[name]["accuracy"]["mean"]
            - baseline_main[name]["statement"]["accuracy"]["longer-length"]["mean"]
        )
        for name in REDESIGN
    )
    rows.append(
        [
            "Newly drawn test problems",
            "largest change in the main configuration's longer-length accuracy",
            moved_by,
            "results-main and results-configurations-redesign: Longer-length",
        ]
    )
    holdout = "holdout-1"
    for name in REDESIGN:
        rows.append(
            [
                "First holdout",
                f"5x5 view, {name}",
                configurations["5x5 view", name]["statement"]["accuracy"][holdout]["mean"],
                "further/redesign/report/redesign.json: configurations",
            ]
        )
    others = [
        entry["statement"]["accuracy"][holdout]["mean"]
        for (name, level), entry in configurations.items()
        if name != "5x5 view"
    ] + [baseline_main[name]["statement"]["accuracy"][holdout]["mean"] for name in REDESIGN]
    rows.append(
        [
            "First holdout",
            "largest of every other configuration, addition and subtraction",
            max(others),
            "further/redesign/report/redesign.json, further/baseline/report/results-main.json",
        ]
    )
    before = made["tested_before_predictions"]
    rows += [
        [
            "Runs tested before the predictions were recorded",
            "runs",
            before["count"],
            "further/redesign/report/redesign.json",
        ],
        [
            "Runs tested before the predictions were recorded",
            "of",
            before["of"],
            "further/redesign/report/redesign.json",
        ],
        [
            "Runs tested before the predictions were recorded",
            "5x5 view",
            before["by_configuration"]["5x5 view"]["count"],
            "further/redesign/report/redesign.json",
        ],
    ]
    return rows


def control() -> list[Row]:
    """The control: the in-range accuracy its caption and text give."""
    configurations = report("control", "control.json")["configurations"]
    return [
        [
            "Control, in-range accuracy",
            f"{cell}, {name}",
            configurations[name][cell]["statement"]["accuracy"]["in-range"]["mean"],
            "control-by-length: In-range",
        ]
        for cell in ("9x9 view at 1e-4", "5x5 view at 3e-4")
        for name in REDESIGN
    ]


def traces() -> list[Row]:
    """The trace check at L = 8 (records/control/traces-l8.json, teacher-offsets.json)."""
    tables = load(RECORDS / "control" / "traces-l8.json")["tables"]
    cross = load(RECORDS / "control" / "teacher-offsets.json")["cross"]
    rows: list[Row] = []
    statement = "Trace check, the main configuration's unsolved problems"
    missed = sum(cross[name]["missed"] for name in REDESIGN)
    new = sum(cross[name]["at new offsets"] for name in REDESIGN)
    for name in REDESIGN:
        pooled = tables["main"][name]["pooled"]
        unsolved, walk = pooled["counts"]["unsolved"], pooled["walk"]
        rows += [
            [statement, f"{name}: unsolved", unsolved, "records/control/traces-l8.json"],
            [
                statement,
                f"{name}: walk equal to the teacher's",
                walk["equal"],
                "records/control/traces-l8.json",
            ],
            [
                statement,
                f"{name}: share whose walk equals the teacher's",
                walk["equal"] / unsolved,
                "records/control/traces-l8.json",
            ],
            [
                statement,
                f"{name}: walk longer than the teacher's",
                walk["longer"],
                "records/control/traces-l8.json",
            ],
        ]
    rows += [
        [statement, "first missed milestones", missed, "records/control/teacher-offsets.json"],
        [
            statement,
            "first missed milestones at new offsets",
            new,
            "records/control/teacher-offsets.json",
        ],
        [statement, "share at new offsets", new / missed, "records/control/teacher-offsets.json"],
        [
            statement,
            "subtraction: every milestone matched",
            cross["subtraction"]["all reached"],
            "records/control/teacher-offsets.json",
        ],
    ]
    for name in REDESIGN:
        counts = tables["5x5"][name]["pooled"]["counts"]
        rows += [
            [
                "Trace check, the 5x5 view's unsolved problems",
                f"{name}: unsolved",
                counts["no move due"] + counts["a"] + counts["b"] + counts["c"],
                "records/control/traces-l8.json",
            ],
            [
                "Trace check, the 5x5 view's unsolved problems",
                f"{name}: the first body move made, departing later",
                counts["b"],
                "records/control/traces-l8.json",
            ],
        ]
    return rows


def sensitivity() -> list[Row]:
    """The sensitivity of the verdicts to δ and to the threshold (control's
    report/sensitivity.json), against the reported setting."""
    made = report("control", "sensitivity.json")

    def at(
        rows: Iterable[Mapping[str, Any]], delta: float, reaching: float
    ) -> list[Mapping[str, Any]]:
        return [row for row in rows if row["delta"] == delta and row["reaching"] == reaching]

    statement = "Sensitivity to δ"
    scopes = at(made["scopes"], 0.02, 0.99) + at(made["scopes"], 0.10, 0.99)
    in_range = ("baseline families", "baseline agreement")
    return [
        [
            statement,
            "δ = 0.02: scopes that shrink",
            sum(r["new"] < r["reported"] for r in at(made["scopes"], 0.02, 0.99)),
            "further/control/report/sensitivity.json: scopes",
        ],
        [
            statement,
            "δ = 0.02: verdicts against 0.99 that fail",
            sum(r["reported"] and not r["new"] for r in at(made["against"], 0.02, 0.99)),
            "further/control/report/sensitivity.json: against",
        ],
        [
            statement,
            "δ = 0.02: family and agreement verdicts that fail",
            sum(r["reported"] and not r["new"] for r in at(made["families"], 0.02, 0.99)),
            "further/control/report/sensitivity.json: families",
        ],
        [
            statement,
            "δ = 0.02: of them, the main configuration's in range",
            sum(
                r["reported"] and not r["new"] and r["table"] in in_range
                for r in at(made["families"], 0.02, 0.99)
            ),
            "further/control/report/sensitivity.json: families",
        ],
        [
            statement,
            "δ = 0.10: scopes that widen",
            sum(r["new"] > r["reported"] for r in at(made["scopes"], 0.10, 0.99)),
            "further/control/report/sensitivity.json: scopes",
        ],
        [
            statement,
            "δ = 0.10: family and agreement verdicts that hold",
            sum(r["new"] and not r["reported"] for r in at(made["families"], 0.10, 0.99)),
            "further/control/report/sensitivity.json: families",
        ],
        [
            statement,
            "δ = 0.05, threshold 0.95: verdicts and scopes that change",
            sum(len(at(made[key], 0.05, 0.95)) for key in ("against", "scopes", "families")),
            "further/control/report/sensitivity.json",
        ],
        [
            statement,
            "scopes that change at δ = 0.02 or 0.10",
            len(scopes),
            "further/control/report/sensitivity.json: scopes",
        ],
        [
            statement,
            "largest change of a scope, in lengths",
            max(abs(r["new"] - r["reported"]) for r in scopes),
            "further/control/report/sensitivity.json: scopes",
        ],
    ]


def sets() -> list[Row]:
    """The sets' sizes, from their part manifests."""

    def size(part: str, name: str, prefix: str) -> int:
        held = load(DATA / part / "manifest.json")["tasks"][name]["collections"]
        return sum(
            sum(group.values())
            for collection, made in held.items()
            if collection.startswith(prefix)
            for group in made["groups"].values()
        )

    statement = "Problems in each set"
    rows: list[Row] = [
        [
            statement,
            "in-range test set, four operations",
            sum(size("baseline", n, "in-range") for n in OPERATIONS),
            "data/baseline/manifest.json",
        ],
        [
            statement,
            "longer-length test set, four operations",
            sum(size("baseline", n, "longer-length") for n in OPERATIONS),
            "data/baseline/manifest.json",
        ],
        [
            statement,
            "first holdout, four operations",
            sum(size("holdout-1", n, "holdout") for n in OPERATIONS),
            "data/holdout-1/manifest.json",
        ],
        [
            statement,
            "second holdout",
            sum(size("holdout-2", n, "holdout") for n in REDESIGN),
            "data/holdout-2/manifest.json",
        ],
    ]
    for name in OPERATIONS:
        rows.append(
            [
                statement,
                f"validation set, {name}",
                size("baseline", name, "validation"),
                "data/baseline/manifest.json",
            ]
        )
    return rows


def costs() -> list[Row]:
    """GPU-hours by round, the agent's size and the intervals' half-width."""
    search = [load(path)["gpu_hours"] for path in sorted((RECORDS / "search").glob("*.json"))]
    configurations = report("baseline", "configurations.json")
    control = report("control", "control.json")["hours"]
    factors = load_config("configs/main.yaml")["factors"]
    sizes = {
        row["parameters"]
        for row in load(RECORDS / "baseline" / "model-costs.json")
        if {k: v for k, v in row["configuration"].items() if k != "operation"} == dict(factors)
    }
    statement = "GPU-hours"
    return [
        [statement, "search", sum(search), "records/search/*.json"],
        [
            statement,
            "baseline, main configuration",
            sum(e["hours"]["total"] for e in configurations if e["configuration"] == "main"),
            "further/baseline/report/configurations.json",
        ],
        [
            statement,
            "baseline, variations",
            sum(e["hours"]["total"] for e in configurations if e["configuration"] != "main"),
            "further/baseline/report/configurations.json",
        ],
        [
            statement,
            "redesign",
            report("redesign", "redesign.json")["hours"],
            "further/redesign/report/redesign.json: hours",
        ],
        [
            statement,
            "control",
            sum(
                hours
                for cells in control.values()
                for devices in cells.values()
                for hours in devices.values()
            ),
            "further/control/report/control.json: hours",
        ],
        [
            "The agent's parameters, in millions",
            "main configuration",
            sizes.pop() / 1e6 if len(sizes) == 1 else None,
            "records/baseline/model-costs.json",
        ],
        [
            "An interval's half-width over 10 runs",
            "standard deviations",
            t_quantile(0.975, 9) / math.sqrt(10),
            "Student's t, 9 degrees of freedom",
        ],
    ]


def main() -> None:
    rows = (
        runs() + baseline() + redesign() + control() + traces() + sensitivity() + sets() + costs()
    )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
