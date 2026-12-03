"""The curriculum controller: one readable controller under SSAPling's controller contract, of
which D0, the main curriculum, and D1, the staged curriculum, are two configurations (the paper's,
in configs/shared/curricula.yaml); its other rules, below, are off unless set.

A curriculum is a list of **units**, trained in order. Each unit names its band in the training
stream, its training phases, the assessments of each validation, the aggregate its best is kept
on, its exit rules and its cap, in training problems. The controller decides six kinds of entry,
all known before the run (`procedure()`, which the run is given as its list, so SSAPling checks
every one of them before any stage runs):

- a training chunk: the current phase's training stage, with `problems` at most `chunk` and the
  unit's mix (the current band its `share`, the rest split over the earlier units' bands);
- `assess` of each of the unit's `monitor` assessments, then `track_best` of its `select`
  aggregate, under the name `best-<unit>`, so every unit keeps its own best; with `store`,
  then `store_parameters` of the unit and that aggregate (the main configuration's runs store
  their parameters at every evaluation; a confirmation and a retest store nothing);
- `restore_best` of `best-<unit>` at the unit's end;
- SSAPling's `learn_operation` with operation `night_cycle`, the model's night;
- SSAPling's `checkpoint`.

At every decision, the rules run in this order (the further rules' parts, each off by default, in
brackets):

1. raise `last_error`: every entry was checked before the run, so a refusal is not chosen around
   [then, right after a unit's restore, its checkpoint];
2. continue a validation chain to its end [at its end, a phase whose `mastery` the `select` value
   reaches gives way to the next];
3. [after a retest, step its unit back, or end a step back; then, unless stepped back,] exit the
   unit, restoring its best: diverged (a training stage published `divergence`, refusing an
   update whose loss isn't finite; the unit ends at once, with nothing monitored after the
   refusal, and training ends), then mastery (the latest `select` value reaches `mastery` [and,
   for a unit with `confirm`, its confirmation does too: see below]), then patience (`patience`
   evaluations after the warm-up without improvement; with a `progress_limit`, only once the
   best is above zero), then without progress (with a `progress_limit`, reached at a validation
   with the best not above zero), then the cap (`cap` is spent and its last training monitored;
   the reason is "budget"; a unit with no cap has patience, and never ends at a cap). With
   `on_cap: terminate`, an exit at the cap ends training; otherwise training goes on to the next
   unit. A unit that ends without progress, or diverged with its best not above zero or with no
   validation yet, keeps its latest state: no restore (`restored`). After the last unit's end
   the controller decides None: it ends training itself;
4. night cycle, every `night` training problems over the run: a day;
5. checkpoint, every `checkpoint` training problems over the run;
6. [unless stepped back, retest a mastered unit whose retest is due;] monitor, once the unit's
   training problems reach the next multiple of `interval`, and once more when its cap is
   spent with training unmonitored [a stepped-back unit is monitored by a retest instead];
7. train a chunk [a stepped-back unit's `step_back` training].

Under D0, rule 3 is the paper's stopping rule: mastery when every validation problem is solved;
patience counted from the best evaluation or the end of the warm-up, whichever is later, once the
best is above zero; and the cap.

**What a call spent.** A training stage may spend more than it is asked, in whole batches or
whole blocks, so the controller counts, at its next decision, the problems the call spent: the
run's `episodes` counter's change. A unit's training call asks for `chunk`, or fewer if one of
the unit's due points is nearer: the next multiple of `interval`, the phase's end, `warm_up`,
`progress_limit` and `cap`. So a unit is monitored, its warm-up ends and its limit falls at the
first call end at or past each (the first update past it, for whole batches), and an evaluation
counts toward patience only if the call before it began at or past the warm-up. Checkpoints,
nights and retests, counted over the run, come at the first decision at or past their counts; a
stepped-back unit asks for `chunk`.

**The run's limit** (the paper's search runs each candidate for at most 60,000 problems). With
`limit`, the training problems of every unit together are capped: a unit's cap, and its progress
limit if it has one, fall no later than the point in the unit at which the run's total reaches
`limit` (a unit with no cap has that point as its cap), so the unit is monitored there and ends
by its own rules (mastery, patience, without progress or the cap); and a unit that ends with the
run's total at or past `limit`, whatever ended it, is the last: training ends. A stepped-back
unit's training counts toward the total, but isn't capped by it.

Further rules, which the paper's configurations don't use:

- **phases**: a phase gives way to the next after its `problems`, or at the end of a validation
  whose `select` value reaches its `mastery`, whichever comes first. The unit's best, patience,
  cap and own mastery span its phases.
- **review by drop**: the review share is split over the earlier units in proportion to
  1 + `drop_weight` x drop, the drop from a unit's best to its latest `select` value published
  after it ended.
- **spaced retests**: a unit that ended by mastery is assessed on its `select` assessment at each
  of `retests`, training problems over the run after its mastery.
- **step back**: a retest below mastery sends a unit with `step_back` back to that training, with
  its own mix, retested every `interval`, until it masters again (its retests start again) or its
  cap is spent (never retested again); then the interrupted unit goes on. No best is tracked or
  restored for it (a restore to its old best would undo later units).
- **unit checkpoints**: a checkpoint right after each unit's restore.

**Confirmed mastery**: a unit with `confirm` ROLE.NAME, whose latest `select` value reaches
`mastery`, first runs a confirmation, once per validation: `assess` of ROLE, then `track_best` of
ROLE.NAME as `best-<unit>-confirmed`. It ends by mastery only if that value reaches `mastery` too,
restoring `best-<unit>-confirmed` (the model just confirmed: an earlier confirmation was below
mastery, and only a strictly higher value improves a best); otherwise patience and the cap are
read as for any unit, on `select`'s own best. So a sample monitors the shortest problems, and
mastery rests on the full set. Whatever ends the unit, a restore is of `best-<unit>-confirmed`
once a confirmation has been taken, and of `best-<unit>` before: among evaluations with the
sample at 100 %, a strictly higher accuracy on the full set replaces the stored checkpoint.

Training problems are those the controller decides. Why each unit ended is in `outcomes`, and
each step back in `stepped_back`, which its exported state holds, so every checkpoint saves them.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from ssapling.core import setting, validate_settings
from ssapling.train import RunContext

__all__ = ["CurriculumController", "CurriculumSettings", "Phase", "Training", "Unit"]


@dataclass(frozen=True)
class Training:
    """A stage the units train with."""

    stage: str = setting(
        min_length=1,
        description="The registered training stage, which takes `problems` and `mix` settings.",
    )
    settings: dict[str, Any] = setting(
        default_factory=dict,
        description="Its settings, but for `problems` and `mix`, which the controller adds.",
    )


@dataclass(frozen=True)
class Phase:
    """One of a unit's training phases."""

    training: str = setting(min_length=1, description="The training it uses, by name.")
    problems: int | None = setting(
        None,
        ge=1,
        description="Its training problems; None, for the last phase only: the rest of the unit.",
    )
    mastery: float | None = setting(
        None,
        description=(
            "A value of the unit's `select` that moves it on to the next phase, at a validation. "
            "None: only its problems do."
        ),
    )


@dataclass(frozen=True)
class Unit:
    """A unit of the curriculum: a band, trained until one of its exits."""

    name: str = setting(
        min_length=1,
        description="Its band in the stream's bands; its best is published as best-<name>.",
    )
    train: list[Phase] = setting(min_length=1, description="Its training phases, in order.")
    monitor: list[str] = setting(
        min_length=1, description="The assessments of each validation, by role, in order."
    )
    select: str = setting(
        min_length=1,
        description="The aggregate its best is kept on: ROLE.NAME, with ROLE among `monitor`.",
    )
    cap: int | None = setting(
        None,
        ge=1,
        description="Its training problems at most. None: no cap; patience ends it.",
    )
    mastery: float | None = setting(
        None, description="A validation value that ends it, once reached. None: no mastery rule."
    )
    confirm: str | None = setting(
        None,
        description=(
            "An aggregate, ROLE.NAME, assessed only when `select` reaches `mastery`: mastery then "
            "ends the unit only if it reaches `mastery` too. None: `select` alone."
        ),
    )
    patience: int | None = setting(
        None,
        ge=1,
        description=(
            "Evaluations after the warm-up without improvement that end it. None: no patience rule."
        ),
    )
    warm_up: int = setting(
        0, ge=0, description="Its training problems before an evaluation counts toward patience."
    )
    progress_limit: int | None = setting(
        None,
        ge=1,
        description=(
            "Its training problems by which its best must be above zero: "
            "until then patience waits, and at the first validation past it with no progress the "
            "unit ends without progress, keeping its latest state. None: neither rule."
        ),
    )
    step_back: str | None = setting(
        None,
        description=(
            "The training, one of its phases', it trains with again when a retest after its "
            "mastery finds it below `mastery`. None: no step back."
        ),
    )

    def validate(self) -> None:
        role, dot, aggregate = self.select.partition(".")
        if not (role and dot and aggregate):
            raise ValueError(
                f"select is ROLE.NAME, an aggregate of one of its assessments; got {self.select!r}"
            )
        if role not in self.monitor:
            raise ValueError(
                f"select reads {role!r}, which unit {self.name!r} doesn't monitor "
                f"(monitor: {', '.join(self.monitor)})"
            )
        if self.confirm is not None:
            role, dot, aggregate = self.confirm.partition(".")
            if not (role and dot and aggregate):
                raise ValueError(
                    f"unit {self.name!r}: confirm is ROLE.NAME, an aggregate of an assessment; "
                    f"got {self.confirm!r}"
                )
            if self.mastery is None:
                raise ValueError(f"unit {self.name!r}: confirm needs a mastery, which it confirms")
        *earlier, last = self.train
        if last.problems is not None:
            raise ValueError(
                f"unit {self.name!r}: its last phase runs to its cap, so it has no problems"
            )
        if last.mastery is not None:
            raise ValueError(
                f"unit {self.name!r}: its last phase runs until the unit ends, so it has no "
                "mastery; the unit's own mastery ends it"
            )
        if any(phase.problems is None and phase.mastery is None for phase in earlier):
            raise ValueError(
                f"unit {self.name!r}: every phase but the last gives its problems or its mastery"
            )
        if self.step_back is not None and self.step_back not in [p.training for p in self.train]:
            raise ValueError(
                f"unit {self.name!r}: step_back {self.step_back!r} isn't one of its phases' "
                "trainings"
            )
        if self.step_back is not None and self.mastery is None:
            raise ValueError(
                f"unit {self.name!r}: step_back needs a mastery, which its retests are read against"
            )
        if self.cap is None and self.patience is None:
            raise ValueError(
                f"unit {self.name!r} has neither a cap nor patience, so nothing is sure to end it"
            )
        if self.cap is None and self.step_back is not None:
            raise ValueError(
                f"unit {self.name!r}: step_back needs a cap, which ends a step back that never "
                "masters again"
            )


@dataclass(frozen=True)
class CurriculumSettings:
    """The curriculum controller's settings."""

    units: list[Unit] = setting(min_length=1, description="The units, in the order listed.")
    training: dict[str, Training] = setting(
        description="The stages the units train with, by the names their phases use."
    )
    chunk: int = setting(
        ge=1,
        description=(
            "The most training problems a training decision asks for (fewer when a due point is "
            "nearer); a call may spend more, in whole batches or blocks, and is counted as spent."
        ),
    )
    interval: int = setting(
        ge=1, description="Training problems between validations; a multiple of chunk."
    )
    share: float = setting(
        1.0,
        gt=0,
        le=1,
        description=(
            "The current unit's share of each chunk; the rest is split over the earlier units. "
            "1: no review."
        ),
    )
    on_cap: Literal["advance", "terminate"] = setting(
        "advance",
        description=(
            "What a unit ended at its cap does: advance to the next unit, or terminate training."
        ),
    )
    checkpoint: int | None = setting(
        None,
        ge=1,
        description=(
            "Training problems between SSAPling checkpoints, over the run; a multiple of chunk. "
            "None: no checkpoints."
        ),
    )
    night: int | None = setting(
        None,
        ge=1,
        description=(
            "Training problems per day, over the run, each day ending in the model's night "
            "cycle; a multiple of chunk. None: no night cycle."
        ),
    )
    drop_weight: float = setting(
        0.0,
        ge=0,
        description=(
            "How much more an earlier unit is reviewed for each unit its select value has dropped "
            "since its best: its weight is 1 + drop_weight x drop. 0: an even split."
        ),
    )
    retests: list[int] = setting(
        default_factory=list,
        description=(
            "Training problems over the run, after a unit's mastery, at which it is retested: "
            "increasing multiples of chunk. Empty: no retests."
        ),
    )
    unit_checkpoints: bool = setting(
        False, description="Whether a checkpoint follows each unit's restore."
    )
    limit: int | None = setting(
        None,
        ge=1,
        description=(
            "Training problems over the run at most, every unit's together; a multiple of chunk: "
            "the unit it falls in is monitored there, ends by its own rules, and is the last. "
            "None: no limit."
        ),
    )
    store: bool = setting(
        False,
        description=(
            "Whether each validation also stores the model's parameters, with the stage "
            "store_parameters."
        ),
    )

    def validate(self) -> None:
        names = [unit.name for unit in self.units]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"each unit has its own name, and best; twice: {', '.join(twice)}")
        for unit in self.units:
            unknown = [p.training for p in unit.train if p.training not in self.training]
            if unknown:
                raise ValueError(
                    f"unit {unit.name!r}: no training {', '.join(unknown)}; the training is "
                    f"{', '.join(self.training) or 'none'}"
                )
        counts = [
            ("interval", self.interval),
            ("checkpoint", self.checkpoint),
            ("night", self.night),
            ("limit", self.limit),
        ]
        counts += [(f"{unit.name}'s cap", unit.cap) for unit in self.units]
        counts += [
            (f"{unit.name}'s phase {index} problems", phase.problems)
            for unit in self.units
            for index, phase in enumerate(unit.train)
        ]
        counts += [(f"retests[{index}]", count) for index, count in enumerate(self.retests)]
        for what, count in counts:
            if count is not None and count % self.chunk:
                raise ValueError(
                    f"{what} ({count}) must be a multiple of chunk ({self.chunk}), so every "
                    "training decision is a whole chunk"
                )
        pairs = zip([0, *self.retests], self.retests, strict=False)
        if any(later <= earlier for earlier, later in pairs):
            raise ValueError(f"retests must be increasing and above 0; got {self.retests}")


class CurriculumController:
    """Decides a run's curriculum, unit by unit (module docstring).

    Args:
        settings: The settings, or a mapping of them.

    Raises:
        ConfigError: Invalid settings, naming each problem.
    """

    def __init__(self, settings: CurriculumSettings | Mapping[str, Any]) -> None:
        self.settings = validate_settings(CurriculumSettings, settings)
        self.units = list(self.settings.units)  # in the order trained, as listed
        self.unit = 0  # the current unit; len(units) once training has ended
        self.trained = 0  # training problems decided in the current unit
        self.monitored = 0  # `trained` at the unit's last validation
        self.evaluations = 0  # the unit's validations
        self.after_warm_up = 0  # of them, those whose training call began at or past `warm_up`
        self.chain = 0  # entries of the current validation chain decided; 0: none running
        self.confirming = False  # the running chain is a confirmation
        self.confirmed = 0  # `evaluations` at the unit's last confirmation; 0: none
        self.since_checkpoint = 0  # training problems decided since the last checkpoint
        self.since_night = 0  # training problems spent since the last night: the day so far
        self.asked: int | None = None  # the episodes counter at the last training decision
        self.started = 0  # `trained` when the last training call began
        self.outcomes: list[dict[str, Any]] = []  # per ended unit, why and how it ended
        # the further rules
        self.phase = 0  # the current unit's phase
        self.phase_start = 0  # `trained` when it began
        self.total = 0  # training problems decided over the run
        self.saving = False  # a unit's checkpoint is due: its restore was just decided
        self.ended: dict[str, int] = {}  # each ended unit's stages counter at its end
        self.mastered: dict[str, list[int]] = {}  # unit: [total at its mastery, retests taken]
        self.retesting: str | None = None  # the unit the last decision retested
        self.back: dict[str, Any] | None = None  # the stepped-back unit: {unit, trained, monitored}
        self.stepped_back: list[dict[str, Any]] = []  # each step back: {unit, trained, recovered}

    def procedure(self) -> list[dict[str, Any]]:
        """Every entry the controller can decide, each once: the run's procedure list."""
        entries: list[dict[str, Any]] = []
        for index, unit in enumerate(self.units):
            for phase in unit.train:
                entries.append(self._chunk(index, phase, None))
            entries += [*self._chain(unit), _restore(unit)]
            if unit.confirm is not None:
                entries += [*self._chain(unit, confirming=True), _restore(unit, confirmed=True)]
        if self.settings.night is not None:
            entries.append(_night())
        if self.settings.checkpoint is not None or self.settings.unit_checkpoints:
            entries.append(_checkpoint())
        return [entry for i, entry in enumerate(entries) if entry not in entries[:i]]

    def decide(self, context: RunContext, last_error: Exception | None) -> dict[str, Any] | None:
        """The next entry, or None once training has ended (the module docstring's rules)."""
        if last_error is not None:  # 1
            raise last_error
        self._count(context)  # what the last training call spent
        if self.saving:  # 1: the unit's checkpoint
            self.saving = False
            return _checkpoint()
        if self.unit == len(self.units):
            return None
        unit = self.units[self.unit]
        if self.chain:  # 2
            entry = self._next_in_chain(unit)
            if not self.chain:  # the chain's last entry: all its assessments have run
                if self.confirming:
                    self.confirming = False
                else:
                    self._move_on(context, unit)
            return entry
        if self.retesting is not None:  # 3
            self._retested(context)
        if self.back is None:
            reason = self._exit(context, unit)
            if reason == "confirm":  # a confirmation, before mastery
                self.confirming, self.confirmed = True, self.evaluations
                return self._next_in_chain(unit)
            if reason is not None:
                ended = self._end(context, unit, reason)
                if ended is None:  # its latest state kept: the next decision at once
                    return self.decide(context, None)
                return ended
        day = self.settings.night  # 4
        if day is not None and self.since_night >= day:
            self.since_night = 0
            return _night()
        every = self.settings.checkpoint  # 5
        if every is not None and self.since_checkpoint >= every:
            self.since_checkpoint = 0
            return _checkpoint()
        if self.back is not None:  # 6 and 7, for the stepped-back unit
            return self._step_back(context)
        due = self._retest_due()  # 6
        if due is not None:
            return self._retest(due)
        unmonitored = self.trained - self.monitored
        interval = self.settings.interval
        reached = self.trained // interval > self.monitored // interval  # a multiple of interval
        cap = self._capped(unit.cap)
        spent = cap is not None and self.trained >= cap
        if reached or (spent and unmonitored > 0):
            self.monitored = self.trained
            self.evaluations += 1
            if self.started >= unit.warm_up:
                self.after_warm_up += 1
            return self._next_in_chain(unit)
        phase = unit.train[self.phase]  # 7
        if phase.problems is not None and self.trained - self.phase_start >= phase.problems:
            self.phase, self.phase_start = self.phase + 1, self.trained  # never past the last
            phase = unit.train[self.phase]
        self.asked, self.started = context.counters["episodes"], self.trained
        return self._chunk(self.unit, phase, context, self._ahead(unit, phase))

    def export_state(self) -> dict[str, Any]:
        """Where the curriculum is, and the outcomes so far: plain data, for a checkpoint."""
        return {
            "unit": self.unit,
            "trained": self.trained,
            "monitored": self.monitored,
            "evaluations": self.evaluations,
            "after_warm_up": self.after_warm_up,
            "chain": self.chain,
            "confirming": self.confirming,
            "confirmed": self.confirmed,
            "since_checkpoint": self.since_checkpoint,
            "since_night": self.since_night,
            "asked": self.asked,
            "started": self.started,
            "outcomes": [dict(outcome) for outcome in self.outcomes],
            "phase": self.phase,
            "phase_start": self.phase_start,
            "total": self.total,
            "saving": self.saving,
            "ended": dict(self.ended),
            "mastered": {name: list(taken) for name, taken in self.mastered.items()},
            "retesting": self.retesting,
            "back": None if self.back is None else dict(self.back),
            "stepped_back": [dict(step) for step in self.stepped_back],
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Return to what `export_state` saved."""
        self.unit, self.trained, self.monitored = (
            state["unit"],
            state["trained"],
            state["monitored"],
        )
        self.evaluations, self.after_warm_up = state["evaluations"], state["after_warm_up"]
        self.chain, self.since_checkpoint = state["chain"], state["since_checkpoint"]
        self.confirming, self.confirmed = state["confirming"], state["confirmed"]
        self.since_night, self.asked, self.started = (
            state["since_night"],
            state["asked"],
            state["started"],
        )
        self.outcomes = [dict(outcome) for outcome in state["outcomes"]]
        self.phase, self.phase_start, self.total = (
            state["phase"],
            state["phase_start"],
            state["total"],
        )
        self.saving, self.retesting = state["saving"], state["retesting"]
        self.ended = dict(state["ended"])
        self.mastered = {name: list(taken) for name, taken in state["mastered"].items()}
        self.back = None if state["back"] is None else dict(state["back"])
        self.stepped_back = [dict(step) for step in state["stepped_back"]]

    # The rules' parts

    def _exit(self, context: RunContext, unit: Unit) -> str | None:
        """Why the unit ends now, or None: diverged, then mastery, then patience, then the cap; or
        "confirm": `select` reached mastery, and this validation's confirmation is due."""
        if "divergence" in context.values:  # at once: nothing after the refusal is monitored
            return "diverged"
        if self.evaluations and unit.mastery is not None:
            value = context.read(unit.select)
            if value is not None and value >= unit.mastery:
                if unit.confirm is None:
                    return "mastery"
                if self.confirmed != self.evaluations:
                    return "confirm"
                confirmed = context.read(unit.confirm)
                if confirmed is not None and confirmed >= unit.mastery:
                    return "mastery"
        progressed = unit.progress_limit is None or _above_zero(self._best_value(context, unit))
        if self.evaluations and unit.patience is not None and progressed:
            since = context.read(_best(unit))["since"]
            if min(since, self.after_warm_up) >= unit.patience:
                return "patience"
        limit = None if unit.progress_limit is None else self._capped(unit.progress_limit)
        reached = limit is not None and self.trained >= limit and self.monitored == self.trained
        if self.evaluations and reached and not progressed:
            return "without_progress"
        cap = self._capped(unit.cap)
        spent = cap is not None and self.trained >= cap
        if spent and self.monitored == self.trained:
            return "budget"
        return None

    def _capped(self, point: int | None) -> int | None:
        """A point of the current unit, in its training problems (its cap or its progress
        limit), or the point at which the run's total reaches `limit`, whichever is nearer;
        `point` itself without a limit."""
        limit = self.settings.limit
        if limit is None:
            return point
        left = self.trained + limit - self.total
        return left if point is None else min(point, left)

    def _end(self, context: RunContext, unit: Unit, reason: str) -> dict[str, Any] | None:
        """End the unit: record its outcome, move on (or end training), restore its best, unless
        it keeps its latest state (`restored`): then None."""
        best = self._best_value(context, unit)
        ended = {"unit": unit.name, "reason": reason, "trained": self.trained, "best": best}
        self.outcomes.append(ended)
        self.ended[unit.name] = context.counters["stages"]
        if reason == "mastery":
            self.mastered[unit.name] = [self.total, 0]
        limit = self.settings.limit
        terminate = (
            reason == "diverged"
            or (reason == "budget" and self.settings.on_cap == "terminate")
            or (limit is not None and self.total >= limit)  # the run's limit
        )
        self.unit = len(self.units) if terminate else self.unit + 1
        self.trained = self.monitored = self.evaluations = self.after_warm_up = 0
        self.confirmed = self.started = 0
        self.phase = self.phase_start = 0
        self.saving = self.settings.unit_checkpoints
        if not restored(ended):
            return None
        return _restore(unit, confirmed=self._confirmed(context, unit))

    def _confirmed(self, context: RunContext, unit: Unit) -> bool:
        """Whether the unit's stored checkpoint is a confirmation's: it has `confirm`, and a
        confirmation has given its confirmed best a snapshot."""
        name = _best(unit, confirmed=True)
        if unit.confirm is None or context.values.get(name) is None:
            return False
        return context.read(name)["snapshot"] is not None

    def _best_value(self, context: RunContext, unit: Unit) -> float | None:
        """The unit's best so far: None before any evaluation gave it a value."""
        published = context.values.get(_best(unit))
        if published is None:
            return None
        value: float | None = context.read(_best(unit))["value"]
        return value

    def _next_in_chain(self, unit: Unit) -> dict[str, Any]:
        chain = self._chain(unit, confirming=self.confirming)
        entry = chain[self.chain]
        self.chain = (self.chain + 1) % len(chain)
        return entry

    def _chain(self, unit: Unit, *, confirming: bool = False) -> list[dict[str, Any]]:
        """A validation: each assessment, in order, then the unit's best; or a confirmation: the
        `confirm` role's assessment, then its best as best-<unit>-confirmed."""
        if confirming:
            assert unit.confirm is not None  # only a unit with confirm confirms
            best = {"aggregate": unit.confirm, "name": _best(unit, confirmed=True)}
            return [
                _assess(unit.confirm.partition(".")[0]),
                {"stage": "track_best", "settings": best},
            ]
        assess = [_assess(role) for role in unit.monitor]
        best = {"aggregate": unit.select, "name": _best(unit)}
        chain = [*assess, {"stage": "track_best", "settings": best}]
        if self.settings.store:  # this evaluation's parameters, after its best
            stored = {"unit": unit.name, "aggregate": unit.select}
            chain.append({"stage": "store_parameters", "settings": stored})
        return chain

    def _move_on(self, context: RunContext, unit: Unit) -> None:
        """At a validation's end: the phase gives way to the next if the `select` value reaches
        its mastery."""
        mastery = unit.train[self.phase].mastery  # the last phase has none (Unit.validate)
        if mastery is None:
            return
        value = context.read(unit.select)
        if value is not None and value >= mastery:
            self.phase, self.phase_start = self.phase + 1, self.trained

    def _count(self, context: RunContext) -> None:
        """The problems the last training call spent (the episodes counter's change since it
        was decided), counted toward the unit's, or the stepped-back unit's, training problems
        and the run's."""
        if self.asked is None:
            return
        spent = context.counters["episodes"] - self.asked
        self.asked = None
        if self.back is not None:
            self.back["trained"] += spent
        else:
            self.trained += spent
        self.since_checkpoint += spent
        self.since_night += spent
        self.total += spent

    def _ahead(self, unit: Unit, phase: Phase) -> int:
        """The problems a training call of `unit` asks for: `chunk`, or fewer if one of its due
        points is nearer (the next multiple of `interval`, the phase's end, the warm-up, the
        limit, the cap)."""
        interval = self.settings.interval
        points = [(self.trained // interval + 1) * interval, unit.warm_up]
        if phase.problems is not None:
            points.append(self.phase_start + phase.problems)
        capped = (
            None if unit.progress_limit is None else self._capped(unit.progress_limit),
            self._capped(unit.cap),
        )
        points += [p for p in capped if p is not None]
        ahead = [point - self.trained for point in points if point > self.trained]
        return min([self.settings.chunk, *ahead])

    def _chunk(
        self, index: int, phase: Phase, context: RunContext | None, problems: int | None = None
    ) -> dict[str, Any]:
        """A training decision of unit `index`'s `phase`: the phase's stage with its settings, its
        problems (a chunk unless given) and the unit's mix (with even review shares without
        `context`). What a call spent is counted at the next decision."""
        training = self.settings.training[phase.training]
        chunk = self.settings.chunk if problems is None else problems
        given = {"problems": chunk, "mix": self._mix(index, context)}
        return {"stage": training.stage, "settings": {**training.settings, **given}}

    def _mix(self, index: int, context: RunContext | None) -> list[dict[str, Any]]:
        """Unit `index`'s mix: its band `share`, the rest split over the earlier units' bands,
        each weighted 1 + drop_weight x its drop."""
        current = self.units[index].name
        earlier = self.units[:index]
        share = self.settings.share
        if not earlier or share == 1:
            return [{"band": current, "share": 1.0}]
        weights = [1 + self.settings.drop_weight * self._drop(unit, context) for unit in earlier]
        rest, total = 1 - share, sum(weights)
        return [
            {"band": current, "share": share},
            *(
                {"band": unit.name, "share": rest * weight / total}
                for unit, weight in zip(earlier, weights, strict=True)
            ),
        ]

    def _drop(self, unit: Unit, context: RunContext | None) -> float:
        """How far an ended unit's `select` value has fallen from its best, by its latest value
        published after its end: 0 without one, or if it hasn't fallen."""
        role = unit.select.partition(".")[0]
        published = None if context is None else context.values.get(role)
        if not self.settings.drop_weight or published is None:
            return 0.0
        if published.counters["stages"] <= self.ended[unit.name]:
            return 0.0  # it describes a model the unit's restore replaced
        assert context is not None
        value = context.read(unit.select)
        best = next(outcome["best"] for outcome in self.outcomes if outcome["unit"] == unit.name)
        if value is None or best is None:
            return 0.0
        drop: float = best - value
        return max(0.0, drop)

    def _retest_due(self) -> Unit | None:
        """The first unit, in the order trained, mastered and due a retest."""
        for unit in self.units:
            if unit.name not in self.mastered:
                continue
            at, taken = self.mastered[unit.name]
            retests = self.settings.retests
            if taken < len(retests) and self.total - at >= retests[taken]:
                self.mastered[unit.name] = [at, taken + 1]
                return unit
        return None

    def _retest(self, unit: Unit) -> dict[str, Any]:
        """An assessment of the unit's `select` assessment, alone."""
        self.retesting = unit.name
        return _assess(unit.select.partition(".")[0])

    def _retested(self, context: RunContext) -> None:
        """After a retest: step its unit back, or end the step back it was part of."""
        name, self.retesting = self.retesting, None
        assert name is not None
        unit = self.units[self._index(name)]
        value = context.read(unit.select)
        mastered = value is not None and unit.mastery is not None and value >= unit.mastery
        if self.back is None:
            if not mastered and unit.step_back is not None:
                self.back = {"unit": name, "trained": 0, "monitored": 0}
            return
        assert unit.cap is not None  # a step back needs a cap (Unit.validate)
        if mastered or self.back["trained"] >= unit.cap:
            self.stepped_back.append(
                {"unit": name, "trained": self.back["trained"], "recovered": mastered}
            )
            if mastered:
                self.mastered[name] = [self.total, 0]  # its retests start again
            else:
                del self.mastered[name]  # no longer mastered: never retested again
            self.back = None

    def _step_back(self, context: RunContext) -> dict[str, Any]:
        """Rules 6 and 7 for the stepped-back unit: a retest every `interval` of its training,
        and once more when its cap is spent; otherwise a chunk of its `step_back` training."""
        assert self.back is not None
        index = self._index(self.back["unit"])
        unit = self.units[index]
        unmonitored = self.back["trained"] - self.back["monitored"]
        assert unit.cap is not None  # a step back needs a cap (Unit.validate)
        spent = self.back["trained"] >= unit.cap
        if unmonitored >= self.settings.interval or (spent and unmonitored > 0):
            self.back["monitored"] = self.back["trained"]
            return self._retest(unit)
        phase = next(phase for phase in unit.train if phase.training == unit.step_back)
        self.asked = context.counters["episodes"]  # counted toward the step back
        return self._chunk(index, phase, context, self.settings.chunk)

    def _index(self, name: str) -> int:
        return next(index for index, unit in enumerate(self.units) if unit.name == name)


def restored(outcome: Mapping[str, Any]) -> bool:
    """Whether a unit's end, recorded as `outcome`, restored its best: always, but for a unit that
    ended without progress, or diverged with its best not above zero, which keep their latest
    state. The launcher's ending reads it too."""
    if outcome["reason"] == "without_progress":
        return False
    return outcome["reason"] != "diverged" or _above_zero(outcome["best"])


def _above_zero(best: float | None) -> bool:
    return best is not None and best > 0


def _best(unit: Unit, *, confirmed: bool = False) -> str:
    return f"best-{unit.name}-confirmed" if confirmed else f"best-{unit.name}"


def _assess(role: str) -> dict[str, Any]:
    return {"stage": "assess", "settings": {"assessment": role}}


def _restore(unit: Unit, *, confirmed: bool = False) -> dict[str, Any]:
    return {"stage": "restore_best", "settings": {"name": _best(unit, confirmed=confirmed)}}


def _checkpoint() -> dict[str, Any]:
    return {"stage": "checkpoint", "settings": {}}


def _night() -> dict[str, Any]:
    return {"stage": "learn_operation", "settings": {"operation": "night_cycle"}}
