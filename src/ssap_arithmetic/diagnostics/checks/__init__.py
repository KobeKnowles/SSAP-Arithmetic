"""The checks, each a question answered with a verdict. Importing this registers them: the
assessment checks (no-learning-in-assessment, order-independence, assessment-settings and the
step-limit check, assessment-budget) and the data checks (collection-access and
protected-sources). A run's guards are four of them: every one but assessment-settings and
assessment-budget.
"""

from . import assessment, data

__all__ = ["assessment", "data"]
