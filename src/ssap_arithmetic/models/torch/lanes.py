"""Lane batching: the `act` calls that lanes make at the same time, served by one forward pass.

SSAPling runs several episodes at once as separate `run_episode` calls in one event loop, each
with its lane as the model's key (its "lanes"). A model's `async act` submits its request here and
waits. The first request of a pass schedules it for the event loop's next turn; by then every
lane that was ready has run up to its own `act` (stepping the workspace and teacher never yields
to the loop when they run in it, SSAPling's default), so one pass serves them all. A lane that
arrives later is served by the next pass. Each lane's answer is computed on its own row, so how
requests are grouped changes the speed, never an answer (under greedy decoding).
"""

import asyncio
from collections.abc import Callable, Hashable, Sequence

__all__ = ["LaneBatcher"]


class LaneBatcher[R, O]:
    """Serves requests, one per waiting lane, with one call of `serve` per pass.

    `serve` takes the pass's (lane, request) pairs, in the order they arrived, and returns the
    answers in the same order.
    """

    def __init__(self, serve: Callable[[Sequence[tuple[Hashable, R]]], Sequence[O]]) -> None:
        self._serve = serve
        self._waiting: list[tuple[Hashable, R, asyncio.Future[O]]] = []

    async def submit(self, lane: Hashable, request: R) -> O:
        """Lane `lane`'s answer to `request`, from the next pass.

        Raises:
            Exception: Whatever the pass raised, which every lane waiting on it gets.
        """
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[O] = loop.create_future()
        self._waiting.append((lane, request, answer))
        if len(self._waiting) == 1:
            loop.call_soon(self._pass)
        return await answer

    def _pass(self) -> None:
        waiting, self._waiting = self._waiting, []
        try:
            answers = self._serve([(lane, request) for lane, request, _ in waiting])
        except Exception as error:
            for _, _, answer in waiting:
                answer.set_exception(error)
            return
        for (_, _, answer), given in zip(waiting, answers, strict=True):
            answer.set_result(given)
