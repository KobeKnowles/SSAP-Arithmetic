"""The diagnostic checks a run's guards run, and their reports. Before training, a run checks
that training never draws a held-out source (`protected-sources`), and that testing never
learns and doesn't depend on the order of the problems (`no-learning-in-assessment`,
`order-independence`); after its final tests, that it opened only its own collections, and a
holdout only for its purpose (`collection-access`).

Not its responsibility: training, or the SSAP records.

May import: every area except train, evidence and bundles.
"""

from . import checks, registry
from .registry import DiagnosticsRegistry
from .reports import Report, Table
from .run import diagnose

__all__ = [
    "DiagnosticsRegistry",
    "Report",
    "Table",
    "checks",
    "diagnose",
    "registry",
]
