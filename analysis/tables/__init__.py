"""One script for each of the paper's tables and result figures: each writes
results/tables/<label>.csv, its rows and columns those of the paper's table, from the analysis
outputs and the shipped records. Run one alone from the repository's root, for example

    python -m analysis.tables.results_main

`TABLES` lists them in the paper's order; `prose` comes last, the numbers the paper's text gives.
"""

TABLES = (
    "rival_explanations",
    "results_main",
    "results_length",
    "results_by_length_control",
    "structural_families",
    "teacher_trajectory",
    "teacher_moves",
    "training_settings",
    "search",
    "reporting_choices",
    "results_configurations",
    "families_in_range",
    "results_length_by_variation",
    "results_configurations_redesign",
    "predictions",
    "control_comparisons",
    "control_by_length",
    "second_holdout",
    "prose",
)
