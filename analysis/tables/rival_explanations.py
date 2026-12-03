"""The outcome column of the paper's table of interpretations and their rival explanations,
derived from the results: a row for each measure an outcome rests on.

- Solves unseen problems: the operations on which in-range accuracy holds against 0.99, and the
  in-range accuracy of each on which it does not (the baseline's report/results-main.json);
- accuracy holds on longer problems, against rules tied to digit positions: the scope of the
  accuracy claim on each operation, given once where all are equal (results-main.json);
- accuracy holds on longer problems, against a competence limited to the body movement the
  demonstrations contain: whether every prediction about the field of view is borne out (the
  redesign's report/redesign.json, `by_length`);
- accuracy holds on each structural family: the families that hold on the in-range test set,
  of those tested there (the baseline's report/families-in-range.json);
- written work follows the taught procedure: the least teacher agreement over the operations
  (results-main.json).
"""

from typing import Any

from analysis.common import report, write_table

LABEL = "rival-explanations"
HEADER = ["Interpretation", "Measure", "Value", "Rival explanation"]
UNSEEN = "Solves unseen problems"
LONGER = "Accuracy holds on longer problems"
POSITIONS = "Rules tied to the digit positions seen in training"
MOVEMENT = "A competence limited to the body movement that the demonstrations contain"


def main() -> None:
    main_results = report("baseline", "results-main.json")
    holds = {
        entry["level"]: next(
            row["holds"] for row in entry["interpretations"] if row["row"] == "unseen"
        )
        for entry in main_results
    }
    rows: list[list[Any]] = [
        [
            UNSEEN,
            "Holds against 0.99 on",
            ", ".join(n for n, held in holds.items() if held),
            "Recall of training problems",
        ]
    ]
    for entry in main_results:
        if not holds[entry["level"]]:
            accuracy = entry["statement"]["accuracy"]["in-range"]["mean"]
            rows.append(
                [
                    UNSEEN,
                    f"In-range accuracy, {entry['level']}",
                    accuracy,
                    "Recall of training problems",
                ]
            )
    scopes = {entry["level"]: entry["statement"]["scope"] for entry in main_results}
    if len(set(scopes.values())) == 1:
        rows.append([LONGER, "Scope, every operation", next(iter(scopes.values())), POSITIONS])
    else:
        for name, scope in scopes.items():
            rows.append([LONGER, f"Scope, {name}", scope, POSITIONS])
    tests = report("redesign", "redesign.json")["by_length"]["tests"]
    borne = "yes" if all(test["holds"] for test in tests) else "no"
    rows.append([LONGER, "Every prediction borne out", borne, MOVEMENT])
    families = [
        entry
        for entry in report("baseline", "families-in-range.json")
        if entry["collection"] == "in-range"
    ]
    held = sum(entry["holds"] is True for entry in families)
    rows.append(
        [
            "Accuracy holds on each structural family",
            "Families that hold",
            f"{held} of {len(families)}",
            "A step of the written calculation is skipped",
        ]
    )
    agreement = min(entry["agreement"]["in-range"]["mean"] for entry in main_results)
    rows.append(
        [
            "Written work follows the taught procedure",
            "Least teacher agreement",
            agreement,
            "Correct answers come from different written work",
        ]
    )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
