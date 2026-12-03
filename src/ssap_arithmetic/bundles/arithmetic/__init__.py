"""The arithmetic bundles: addition, subtraction, multiplication and division.

- `problems`: problems, references, source keys, descriptors and generation.
- `families`: the structural families, from the digits alone.
- `answers`: reading answer fields, and exact scoring.
- `task`: `ArithmeticTask`, which each operation's bundle subclasses.
"""

from .task import ArithmeticTask

__all__ = ["ArithmeticTask"]
