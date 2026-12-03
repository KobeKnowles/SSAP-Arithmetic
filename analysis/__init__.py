"""Checking the paper: every table and figure rebuilt from the shipped records, and every printed
number compared with them. Run from the repository's root:

    python -m analysis.run_all

`run_all` runs, in order, `build_records` (the analysis outputs, in outputs/analysis/), each
table script in `analysis.tables` (results/tables/), `figures` (results/figures/ and
results/further/) and `check_paper_numbers`. Formatting and arithmetic over stored outputs only:
nothing here trains or tests an agent.
"""
