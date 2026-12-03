"""The registry of subjects and checks.

Two SSAPling registries:
- subjects: what can be checked, each built from its settings;
- checks: a question about a subject, answered with a report.

Checks run in the order they were registered. `REGISTRY` holds everything in
`diagnostics.checks`.
"""

from collections.abc import Callable, Mapping
from typing import Any

from ssapling.core import Registry

from .reports import Report

Check = Callable[[Any], Report]


class DiagnosticsRegistry:
    """Subjects and the checks on them."""

    def __init__(self) -> None:
        self.subjects: Registry[Callable[..., Any]] = Registry("diagnostic subject")
        self.checks: Registry[Check] = Registry("diagnostic check")
        self._order: list[str] = []  # the checks, as registered
        self._subject_of: dict[str, str] = {}

    def subject[F: Callable[..., Any]](
        self, name: str, *, settings: type | None
    ) -> Callable[[F], F]:
        """Register a subject: a function that builds it, from `config` when it has settings."""

        def register(build: F) -> F:
            self.subjects.register(name, build, settings=settings)
            return build

        return register

    def check[F: Check](self, name: str, *, subject: str) -> Callable[[F], F]:
        """Register a check on `subject`. Its docstring's first line is its question."""

        def register(function: F) -> F:
            self.checks.register(name, function)
            self._order.append(name)
            self._subject_of[name] = subject
            return function

        return register

    def checks_for(self, subject: str) -> list[str]:
        """The checks on `subject`, in the order they were registered."""
        return [name for name in self._order if self._subject_of[name] == subject]

    def build(self, subject: str, settings: Mapping[str, Any] | None = None) -> Any:
        """The subject, built from `settings`.

        Raises:
            ConfigError: The settings are invalid; it names each problem.
        """
        return self.subjects.create(subject, settings)


REGISTRY = DiagnosticsRegistry()
