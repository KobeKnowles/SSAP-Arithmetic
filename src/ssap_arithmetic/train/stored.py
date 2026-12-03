"""Stored parameters: the stage `store_parameters`.

The paper's checks on reporting choices need every evaluation's agent, not only the best one:
each run of the main configuration stores its parameters at every evaluation, so that the
stricter stopping rules and the selection on the test set can be replayed after training.
`store_parameters` runs after a validation's assessments, and saves the store document
`parameters/<stage>` (write-once, named through the run's session as a best snapshot is, so a
resumed run that monitors a stage again keeps both):

    {"unit": "all", "episodes": 8000, "aggregate": "validation.exact_equal", "value": 0.42,
     "costs": <the cost ledger's costs()>, "parameters": <the model's export_parameters()>}

- `episodes` is the run's episodes counter: the training problems drawn so far, which numbers
  the evaluation (the curve's points have it too);
- `value` is the aggregate's latest published value, None when it is undefined;
- `costs` are the ledger's at that moment: what training had cost when this agent existed;
- `parameters` are what the model's learning changes, without its optimiser's state, so a stored
  set can be tested but not trained on.

It is a record, not a checkpoint: it marks nothing in the ledger, publishes nothing, and nothing
is ever restored from it during the run. Before the run it refuses a model with no
`export_parameters`, and an aggregate whose assessment the run doesn't have.
"""

from dataclasses import dataclass

from ssapling.core import Execution, setting
from ssapling.train import RunContext

__all__ = ["StoreParameters", "StoreParametersSettings"]


@dataclass(frozen=True)
class StoreParametersSettings:
    """Settings for the store_parameters stage."""

    unit: str = setting(min_length=1, description="The unit being monitored, by name.")
    aggregate: str = setting(
        min_length=1,
        description="The value stored beside the parameters, ROLE.NAME: the unit's select.",
    )
    ledger: str = setting("ledger", min_length=1, description="The cost ledger's role.")

    def validate(self) -> None:
        role, _, name = self.aggregate.partition(".")
        if not role or not name:
            raise ValueError(
                "aggregate is ROLE.NAME, an assessment's aggregate such as "
                f"validation.exact_equal; got {self.aggregate!r}"
            )


class StoreParameters:
    """Stores the model's parameters at a validation (module docstring)."""

    Settings = StoreParametersSettings

    def __init__(self, config: StoreParametersSettings) -> None:
        self.config = config
        self.role = config.aggregate.partition(".")[0]
        self.requires = ("model", "store", config.ledger)
        self.reads = (self.role,)
        self.publishes = ()

    def check(self, context: RunContext) -> None:
        model = context.components["model"]
        if not callable(getattr(model, "export_parameters", None)):
            raise ValueError(
                f"the model, {type(model).__name__}, has no export_parameters, which "
                "store_parameters saves"
            )
        if self.role not in context.components:
            raise ValueError(
                f"the aggregate {self.config.aggregate!r} needs the assessment {self.role!r}, "
                "which the run does not have"
            )

    async def run(self, context: RunContext) -> None:
        parts = context.components
        name = context.output_name(f"parameters/{context.counters['stages']}")
        parts["store"].save_document(
            name,
            {
                "unit": self.config.unit,
                "episodes": context.counters["episodes"],
                "aggregate": self.config.aggregate,
                "value": context.read(self.config.aggregate),
                "costs": parts[self.config.ledger].costs(),
                "parameters": await Execution().call(parts["model"].export_parameters),
            },
        )
