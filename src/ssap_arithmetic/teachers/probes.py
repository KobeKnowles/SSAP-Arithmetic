"""The settings of probes and prompts: the teacher's speech to the student in interactive
training, the teacher settings' `probes` and `prompts`. Only the settings are here: what asked the
probes and said the prompts (the responder, inside the teacher wrapper) isn't in this repository,
since no run of the paper's uses them. What follows is what the settings mean.

**Probes** are its questions in let go.

A probe asks the student about a fact the procedure declares (`p.fact`), such as "what's the
carry?", and expects the fact's value at that moment: the facts holding at the teacher's progress
in the world the probe is asked in (`ProceduralTeacher.facts`). It is the teacher's speech to the
student, which the responder gives as its answer to `speak` and the wrapper puts on the utterance
channel under `teacher_speech` (environments/wrapper.py).

- **When:** after each let-go step with no probe open, one draw from a generator seeded by `seed`
  and the problem's inputs: a probe at `rate`. It asks the next question in turn, in the settings'
  order, whose fact holds; if none holds, none is asked.
- **Heard:** a wording may be up to `length` characters, its own bound apart from L_u; one longer
  than L_u is heard in chunks of at most L_u, split between words, one per step.
- **Judged:** each of the `window` steps after the question is heard in full, the step's utterance:
  the expected answer is `correct`, +1 (`recovered` after an "I don't know"); the `unknown` phrase
  is `unknown`, 0, and the probe stays open; anything else said is `wrong`, -1; saying nothing
  judges nothing, except at the window's last step, `unanswered`, 0. A verdict other than unknown
  closes the probe, and so does the window's end. The score is added to the step's reward.

**Prompts** are its help in guide: a staged ladder, monitoring, then knowledge, then control (such
as "Do you have the carry in memory?", "Last time this went wrong at the carry.", "If not, look
back at the last column, then continue."), each a task's wording. While an error stands (the
world needs repair) and the student controls the next step, the first stage is said once the
error has stood `delay` steps after the step that made it, so the student can catch it first, and
each next stage `delay` steps after the last was heard in full; each once per error. They stop
when the error clears or the teacher takes control, and a new error starts at monitoring.

Prompts **fade** by stage: a stage not given is skipped, and the next given one takes its turn.
Each stage is given while the student's monitoring accuracy, as the caller last measured it, is
below the stage's threshold (`fade`).
"""

from dataclasses import dataclass

from ssapling.core import setting


@dataclass(frozen=True)
class ProbeSettings:
    """Which questions the teacher asks in let go, how often, and how it judges the answers."""

    questions: dict[str, str] = setting(
        min_length=1,
        description=(
            "Each fact a probe may ask about, by the name the procedure declares it with, and its "
            "question's wording; asked in this order, in turn."
        ),
    )
    rate: float = setting(
        gt=0, le=1, description="The chance of a probe after a let-go step with none open."
    )
    seed: int = setting(description="With the problem's inputs, seeds the draws.")
    unknown: str = setting(min_length=1, description="What the student says for I don't know.")
    window: int = setting(
        ge=1, description="The steps the student has to answer, once it has heard the question."
    )
    length: int = setting(
        ge=1,
        description=(
            "The most characters a question's wording may have, its own bound apart from L_u: a "
            "longer one than L_u is heard over several steps."
        ),
    )

    def validate(self) -> None:
        for question in self.questions.values():
            if len(question) > self.length:
                raise ValueError(
                    f"questions: {question!r} is {len(question)} characters, longer than length "
                    f"{self.length}"
                )


@dataclass(frozen=True)
class PromptSettings:
    """The prompt ladder's wordings, its delay, and the thresholds its stages fade at."""

    monitoring: str = setting(
        min_length=1, description="The first stage: asks the student to check its work."
    )
    knowledge: str = setting(
        min_length=1, description="The second stage: says what the student should know."
    )
    control: str = setting(
        min_length=1, description="The third stage: says what to do, then to continue."
    )
    delay: int = setting(
        ge=1,
        description=(
            "The steps an error stands before the first stage is said, and between each stage "
            "heard in full and the next."
        ),
    )
    fade: tuple[float, float, float] = setting(
        description=(
            "For each stage, in order, the monitoring accuracy at and above which the stage "
            "isn't given."
        )
    )
