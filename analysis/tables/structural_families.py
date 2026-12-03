"""The paper's table of structural families: for each operation, its families as the code defines
them (src/ssap_arithmetic/bundles/arithmetic/families.py, `FAMILIES`), each with its name in the
records and the definition its function states. Definitions only: the paper's wording is set
beside the code's to be read, and no number is checked.
"""

import inspect

from analysis.common import FAMILIES, operation, write_table
from ssap_arithmetic.bundles.arithmetic.families import FAMILIES as DEFINED

LABEL = "structural-families"
HEADER = ["Operation", "Family", "Name in the records", "Function", "The function's definition"]
OPERATIONS = {"+": "addition", "-": "subtraction", "*": "multiplication", "/": "division"}


def main() -> None:
    rows = []
    for symbol, families in DEFINED.items():
        for name, belongs in families:
            stated = " ".join((inspect.getdoc(belongs) or "").split("\n\n")[0].split())
            rows.append(
                [operation(OPERATIONS[symbol]), FAMILIES[name], name, belongs.__name__, stated]
            )
    write_table(LABEL, HEADER, rows)


if __name__ == "__main__":
    main()
