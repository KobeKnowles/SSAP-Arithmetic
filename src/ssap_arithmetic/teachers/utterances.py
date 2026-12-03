"""Utterances: templates, the step level's phrases, and the split rule.

Each bundle has a template file, plain YAML, naming the sub-goal utterances the teacher builds
(`goto`, `need`, `found`, `undo`, `restore`) and the step level's phrases (`step`, one per action
type). Where each utterance goes is the teacher's business (teachers/teacher.py).

An utterance longer than L_u is split at sentence boundaries (". ") and packed into chunks of at
most L_u; a single sentence longer than L_u is an error.
"""

import os
import re
from collections.abc import Mapping
from typing import Any

from ssapling.core import load_config

# The step level's direction words for MoveBody, by (dx, dy): compass points, up being north, so
# a narrated move costs two letters at most.
DIRECTIONS = {
    (0, 1): "N",
    (1, 1): "NE",
    (1, 0): "E",
    (1, -1): "SE",
    (0, -1): "S",
    (-1, -1): "SW",
    (-1, 0): "W",
    (-1, 1): "NW",
}


class Templates:
    """A bundle's templates, from its YAML file or a mapping."""

    def __init__(self, source: str | os.PathLike[str] | Mapping[str, Any]) -> None:
        self._templates = dict(source) if isinstance(source, Mapping) else load_config(source)

    def names(self) -> list[str]:
        """Every template the file holds: the sub-goal templates by key, and the step level's
        phrases as `step.<action type>`."""
        names = [key for key, value in self._templates.items() if isinstance(value, str)]
        phrases = self._templates.get("step")
        if isinstance(phrases, Mapping):
            names += [f"step.{kind}" for kind in phrases]
        return names

    def say(self, key: str, **values: Any) -> str:
        """The template `key`, filled with `values`.

        Raises:
            ValueError: The file has no template `key`.
        """
        template = self._templates.get(key)
        if not isinstance(template, str):
            raise ValueError(f"the template file has no {key!r} template, which the teacher needs")
        return template.format(**values)

    def step(self, action: Mapping[str, Any]) -> str:
        """The step level's phrase for `action`.

        Raises:
            ValueError: The file has no `step` phrase for the action's type.
        """
        kind = action["type"]
        phrases = self._templates.get("step")
        phrase = phrases.get(kind) if isinstance(phrases, Mapping) else None
        if not isinstance(phrase, str):
            raise ValueError(
                f"the template file has no 'step.{kind}' phrase, which the step level needs"
            )
        values: dict[str, Any] = {}
        if kind == "move_body":
            values["direction"] = DIRECTIONS[action["dx"], action["dy"]]
        elif kind == "move_arm":
            values |= {"dx": action["dx"], "dy": action["dy"]}
        elif kind == "write":
            values["symbol"] = chr(action["symbol"])
        return phrase.format(**values)


def split(text: str, limit: int) -> list[str]:
    """`text` in chunks of at most `limit` characters, split only between sentences.

    Raises:
        ValueError: A single sentence is longer than `limit`.
    """
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    for sentence in re.split(r"(?<=\.) ", text):
        if len(sentence) > limit:
            raise ValueError(
                f"the sentence {sentence!r} is {len(sentence)} characters, longer than "
                f"L_u = {limit}: lengthen L_u or shorten the template"
            )
        joined = f"{chunks[-1]} {sentence}" if chunks else sentence
        if chunks and len(joined) <= limit:
            chunks[-1] = joined
        else:
            chunks.append(sentence)
    return chunks
