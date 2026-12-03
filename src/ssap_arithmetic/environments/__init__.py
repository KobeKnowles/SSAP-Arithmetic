"""The workspace environment, the conventions every environment here shares (control, render
frames, records that rebuild the world), and what a teacher wrapper's episode adds to it.

Not its responsibility: what a problem means, its layout or its score; what a teacher does.

May import: no other area.
"""

from .contracts import WorkspaceTask
from .observation import Observer
from .records import frames, keep, replay, worlds
from .settings import WorkspaceSettings, WrapperSettings
from .store import CellStore
from .symbols import EMPTY, PAD
from .types import Frame, Layout, State
from .workspace import AGENT, WorkspaceEnvironment

__all__ = [
    "AGENT",
    "EMPTY",
    "PAD",
    "CellStore",
    "Frame",
    "Layout",
    "Observer",
    "State",
    "WorkspaceEnvironment",
    "WorkspaceSettings",
    "WorkspaceTask",
    "WrapperSettings",
    "frames",
    "keep",
    "replay",
    "worlds",
]
