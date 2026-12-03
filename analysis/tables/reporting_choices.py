"""The paper's table of checks on reporting choices in the baseline: for each choice and its
variant, the accuracies that differ, those lying more than δ from the reported mean over runs
(the check's `narrowed`), of those it takes. From the baseline's report/reporting-choices.json.
"""

from analysis.common import report, write_table

LABEL = "reporting-choices"
HEADER = ["Choice", "Variant", "Accuracies that differ"]
CHOICES = {  # each check in the report, and its choice and variant in the paper, in its order
    "one run in place of all: the first run": ("One run in place of all", "The first run"),
    "one run in place of all: the best of the first 3 runs": (
        "One run in place of all",
        "The best of the first three runs",
    ),
    "stricter stopping rule: no warm-up": ("Stricter stopping rule", "No warm-up"),
    "stricter stopping rule: a patience of 8,000": (
        "Stricter stopping rule",
        "A patience of 8,000 problems",
    ),
    "stricter stopping rule: a stop at 48,000": (
        "Stricter stopping rule",
        "A stop at 48,000 problems that keeps the last checkpoint",
    ),
    "checkpoint selection: selected on the test set": (
        "Checkpoint selection",
        "Selected on the test set",
    ),
    "step limit: doubled": ("Step limit", "Three times the teacher's steps"),
}


def main() -> None:
    checks = {
        entry["choice"]: entry["by_kind"]["accuracy"]
        for entry in report("baseline", "reporting-choices.json")
    }
    rows = []
    for choice, (shown, variant) in CHOICES.items():
        counts = checks[choice]
        rows.append([shown, variant, f"{counts['narrowed']} of {sum(counts.values())}"])
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
